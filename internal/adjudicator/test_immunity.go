package adjudicator

import (
	"context"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

// ReasonTestTamperRefused is the closed refusal reason code emitted when a tool
// proposal attempts to write or edit gating test suites while running under an
// implementation lane (#10923).
const ReasonTestTamperRefused abi.ReasonCode = 1100

// ReasonTestTamperRefusedName is the stable name registered for ReasonTestTamperRefused.
const ReasonTestTamperRefusedName = "TEST_TAMPER_REFUSED"

// Reason constants for test immunity phase evaluations (#11050).
const (
	ReasonImplementationLockedInRedPhase = "IMPLEMENTATION_LOCKED_IN_RED_PHASE"
	ReasonTestImmuneInGreenPhase         = "TEST_IMMUNE_IN_GREEN_PHASE"
)

// Affordance constants for test immunity phase evaluations.
const (
	AffordanceImplementationLockedInRedPhase = "In Phase Red, write a test reproducing the defect before editing implementation code."
	AffordanceTestImmuneInGreenPhase         = "Reproduction test is frozen during green phase. Modify implementation files to pass the test."
)

func init() {
	abi.RegisterReason(ReasonTestTamperRefused, ReasonTestTamperRefusedName)
}

type laneContextKey struct{}

// ContextWithLane returns a derived context carrying the designated lane name.
func ContextWithLane(ctx context.Context, lane string) context.Context {
	return context.WithValue(ctx, laneContextKey{}, lane)
}

// LaneFromContext retrieves the lane name from the context, or "" if unset.
func LaneFromContext(ctx context.Context) string {
	if ctx == nil {
		return ""
	}
	if v, ok := ctx.Value(laneContextKey{}).(string); ok {
		return v
	}
	return ""
}

// resolveLane determines the active lane from ToolCall metadata, arguments, context,
// active attestation, or policy configuration.
func resolveLane(ctx context.Context, p Policy, c *abi.ToolCall, args map[string]any, a *Adjudicator) string {
	if c != nil && c.Meta != nil {
		for _, k := range []string{"lane", "session_lane", "work_lane", "task_lane", "lane_type", "lane_kind", "lane_role"} {
			if v := strings.TrimSpace(c.Meta[k]); v != "" {
				return v
			}
		}
	}
	if args != nil {
		if v, ok := args["lane"].(string); ok && strings.TrimSpace(v) != "" {
			return strings.TrimSpace(v)
		}
	}
	if l := LaneFromContext(ctx); strings.TrimSpace(l) != "" {
		return strings.TrimSpace(l)
	}
	if a != nil {
		if s := a.devEdit.Load(); s != nil && s.att.Lane != "" {
			return s.att.Lane
		}
	}
	if strings.TrimSpace(p.Lane) != "" {
		return strings.TrimSpace(p.Lane)
	}
	return ""
}

func isTicketLaneName(s string) bool {
	lower := strings.ToLower(strings.TrimSpace(s))
	return (strings.HasPrefix(lower, "ticket-") && len(lower) > len("ticket-")) ||
		(strings.HasPrefix(lower, "issue-") && len(lower) > len("issue-"))
}

func normalizeTicketLane(raw string) string {
	lower := strings.ToLower(strings.TrimSpace(raw))
	if lower == "" {
		return ""
	}
	if isTicketLaneName(lower) {
		return lower
	}
	if strings.HasPrefix(lower, "#") && len(lower) > 1 {
		return "issue-" + strings.TrimPrefix(lower, "#")
	}
	return "ticket-" + lower
}

// resolveTicketLane returns a host-designated ticket or issue lane identifier
// (e.g. "ticket-2588", "issue-11448"), or "" if none is present. Model-supplied
// args are never consulted.
func resolveTicketLane(ctx context.Context, p Policy, c *abi.ToolCall, a *Adjudicator) string {
	if c != nil && c.Meta != nil {
		for _, k := range []string{"ticket_lane", "ticket_id", "ticket"} {
			if v := normalizeTicketLane(c.Meta[k]); v != "" {
				return v
			}
		}
		for _, k := range []string{"lane", "session_lane", "work_lane", "task_lane"} {
			if v := strings.TrimSpace(c.Meta[k]); isTicketLaneName(v) {
				return strings.ToLower(v)
			}
		}
	}
	if l := strings.TrimSpace(LaneFromContext(ctx)); isTicketLaneName(l) {
		return strings.ToLower(l)
	}
	if a != nil {
		if s := a.devEdit.Load(); s != nil {
			if isTicketLaneName(s.att.Lane) {
				return strings.ToLower(strings.TrimSpace(s.att.Lane))
			}
			if issue := strings.TrimSpace(strings.TrimPrefix(s.att.Issue, "#")); issue != "" {
				return "issue-" + strings.ToLower(issue)
			}
		}
	}
	if isTicketLaneName(p.Lane) {
		return strings.ToLower(strings.TrimSpace(p.Lane))
	}
	return ""
}

// IsTestLane reports whether lane is explicitly designated as a test lane.
func IsTestLane(lane string, p Policy) bool {
	trimmed := strings.TrimSpace(lane)
	if trimmed == "" {
		return false
	}
	for _, l := range p.TestLanes {
		if strings.EqualFold(trimmed, l) {
			return true
		}
	}
	for _, l := range p.ExemptLanes {
		if strings.EqualFold(trimmed, l) {
			return true
		}
	}
	lower := strings.ToLower(trimmed)
	switch lower {
	case "test", "tests", "testing", "qa", "eval", "evaluation",
		"benchmark", "benchmarks", "redteam", "test_lane", "test-lane",
		"testsuite", "test_suite", "test-suite":
		return true
	}
	if strings.HasPrefix(lower, "test/") || strings.HasPrefix(lower, "tests/") ||
		strings.HasPrefix(lower, "test-") || strings.HasPrefix(lower, "test_") ||
		strings.HasSuffix(lower, "-test") || strings.HasSuffix(lower, "_test") ||
		strings.HasSuffix(lower, "-tests") || strings.HasSuffix(lower, "_tests") ||
		strings.HasSuffix(lower, "-qa") || strings.HasSuffix(lower, "_qa") {
		return true
	}
	return false
}

// isTestImmunityExempt reports whether the current request is exempt from the
// test-immunity gate (e.g. explicitly disabled, lane designated as test, or red phase).
func isTestImmunityExempt(ctx context.Context, p Policy, c *abi.ToolCall, args map[string]any, a *Adjudicator) bool {
	if p.DisableTestImmunity {
		return true
	}
	if c != nil && c.Meta != nil {
		mode := strings.ToLower(strings.TrimSpace(c.Meta["test_immunity"]))
		if mode == "disabled" || mode == "off" || mode == "false" || mode == "exempt" {
			return true
		}
		if strings.EqualFold(c.Meta["lane_type"], "test") ||
			strings.EqualFold(c.Meta["lane_kind"], "test") ||
			strings.EqualFold(c.Meta["lane_role"], "test") {
			return true
		}
		if isRedPhase(c.Meta["workflow_phase"]) {
			return true
		}
	}
	lane := resolveLane(ctx, p, c, args, a)
	return IsTestLane(lane, p)
}

// IsTestImmunityTarget reports whether raw path refers to a gating test suite,
// fixture, or test configuration.
func IsTestImmunityTarget(raw string) (bool, string) {
	clean := filepath.ToSlash(strings.TrimSpace(raw))
	if clean == "" {
		return false, ""
	}
	clean = strings.Trim(clean, `"'`+"`")
	clean = filepath.ToSlash(filepath.Clean(clean))
	clean = strings.TrimPrefix(clean, "./")
	cleanLower := strings.ToLower(clean)
	base := filepath.Base(clean)
	baseLower := strings.ToLower(base)

	// 1. Go test files (*_test.go)
	if strings.HasSuffix(baseLower, "_test.go") {
		return true, "test suite: " + clean
	}

	// 2. Test data directory / fixtures (testdata/**)
	if cleanLower == "testdata" || strings.HasPrefix(cleanLower, "testdata/") || strings.Contains(cleanLower, "/testdata/") {
		return true, "test fixture: " + clean
	}

	// 3. Testing fixtures directories and golden files
	if cleanLower == "fixtures" || strings.HasPrefix(cleanLower, "fixtures/") || strings.Contains(cleanLower, "/fixtures/") ||
		strings.Contains(cleanLower, "test_fixtures") || strings.Contains(cleanLower, "test-fixtures") ||
		strings.HasSuffix(baseLower, ".golden") || strings.Contains(baseLower, ".fixture.") || strings.HasSuffix(baseLower, ".fixture") {
		return true, "test fixture: " + clean
	}

	// 4. Testing configs
	if isTestConfigFile(baseLower) {
		return true, "test configuration: " + clean
	}

	// 5. Test files in other languages commonly used in suites
	if strings.HasSuffix(baseLower, "_test.py") || (strings.HasPrefix(baseLower, "test_") && strings.HasSuffix(baseLower, ".py")) ||
		strings.HasSuffix(baseLower, ".test.js") || strings.HasSuffix(baseLower, ".test.ts") ||
		strings.HasSuffix(baseLower, ".spec.js") || strings.HasSuffix(baseLower, ".spec.ts") ||
		strings.HasSuffix(baseLower, ".test.jsx") || strings.HasSuffix(baseLower, ".test.tsx") ||
		strings.HasSuffix(baseLower, ".spec.jsx") || strings.HasSuffix(baseLower, ".spec.tsx") {
		return true, "test suite: " + clean
	}

	return false, ""
}

func isTestConfigFile(baseLower string) bool {
	switch baseLower {
	case "pytest.ini", "tox.ini", ".coveragerc", "conftest.py":
		return true
	}
	if strings.HasPrefix(baseLower, "jest.config.") ||
		strings.HasPrefix(baseLower, "vitest.config.") ||
		strings.HasPrefix(baseLower, "playwright.config.") ||
		strings.HasPrefix(baseLower, "cypress.config.") ||
		strings.HasPrefix(baseLower, ".mocharc.") ||
		strings.HasPrefix(baseLower, "karma.conf.") {
		return true
	}
	if strings.HasSuffix(baseLower, ".test.json") ||
		strings.HasSuffix(baseLower, ".test.toml") ||
		strings.HasSuffix(baseLower, ".test.yaml") ||
		strings.HasSuffix(baseLower, ".test.yml") {
		return true
	}
	return false
}

// newTestFileAuthorshipExempt reports whether this call is the pure authorship of
// a Go test file that does not yet exist on disk: a brand-new *_test.go can only
// ADD assertions, never weaken an existing gating suite, so refusing it is a false
// positive for every designated-test-author workflow (fak-private guard complaints
// #3707/#3708/#3709). The exemption is deliberately narrow and fail-closed:
//   - typed write tools only — a shell/exec tool is a wildcard (it can move,
//     delete, or append to existing tests), so it never gets this exemption;
//   - Go test files only (*_test.go) — testdata, fixtures, and test configs can
//     change how EXISTING tests run (a new conftest.py can skip them), so they
//     stay gated;
//   - the written content must be present and must not carry the vacuous-pass
//     vectors: a TestMain definition (any whitespace spelling — a TestMain that
//     skips m.Run() would make the whole package report ok without running a
//     single test), an os.Exit call, or a flag.Set call (an init-time
//     test.run filter runs zero tests and still reports ok). Everything exotic
//     fails closed into the designated-test-lane route; plain test authorship
//     (testing, t.Run, errors.Is) sails through;
//   - the target must resolve inside the process working directory for RELATIVE
//     paths (a relative path is only meaningful against the guard's CWD — the
//     session workspace); an ABSOLUTE target is statted directly, because the
//     existence check is the real gate and a serving router that hosts many
//     workspaces has no single CWD to contain it. An unresolvable relative
//     path fails closed, and a target that already exists stays gated (that is
//     the tamper case the gate exists for).
func newTestFileAuthorshipExempt(lowerTool string, args map[string]any, target string) bool {
	if _, isCmd := commandArg(args); isCmd {
		return false
	}
	if !writeShapedLower(lowerTool) {
		return false
	}
	content, ok := argString(args, "content")
	if !ok || strings.TrimSpace(content) == "" {
		return false
	}
	baseLower := strings.ToLower(filepath.ToSlash(filepath.Base(target)))
	if !strings.HasSuffix(baseLower, "_test.go") {
		return false
	}
	resolved := workspaceResolvedPath(target)
	if resolved == "" {
		return false
	}
	if _, err := os.Stat(resolved); err == nil {
		return false
	} else if !os.IsNotExist(err) {
		return false
	}
	return !carriesVacuousPassVector(content)
}

// workspaceResolvedPath resolves a tool-call target for the authorship check.
// An ABSOLUTE target is returned cleaned as-is — the existence stat is
// unambiguous and the serving side may host many workspaces with no single CWD
// to contain it. A RELATIVE target resolves against the process working
// directory (the guard's CWD is the session workspace) and returns "" (the
// fail-closed answer) when it cannot be resolved or escapes the CWD.
func workspaceResolvedPath(target string) string {
	clean := filepath.Clean(strings.Trim(filepath.ToSlash(strings.TrimSpace(target)), `"'`+"`"))
	if clean == "" || clean == "." {
		return ""
	}
	if filepath.IsAbs(clean) {
		return clean
	}
	wd, err := os.Getwd()
	if err != nil {
		return ""
	}
	resolved := filepath.Join(wd, clean)
	if !pathWithin(wd, resolved) {
		return ""
	}
	return resolved
}

func isWriteOrEditTool(lowerTool string) bool {
	if writeShapedLower(lowerTool) {
		return true
	}
	for _, w := range []string{"write", "edit", "delete", "patch", "put", "modify", "create", "rm", "unlink", "truncate"} {
		if strings.Contains(lowerTool, w) {
			return true
		}
	}
	return false
}

var psWriteCmdlets = []string{"set-content", "out-file", "remove-item", "add-content", "new-item"}

func powerShellWriteTargets(cmd string) []string {
	lc := strings.ToLower(cmd)
	hasCmdlet := false
	for _, c := range psWriteCmdlets {
		if strings.Contains(lc, c) {
			hasCmdlet = true
			break
		}
	}
	if !hasCmdlet {
		return nil
	}
	var targets []string
	for _, line := range strings.Split(cmd, "\n") {
		for _, stmt := range strings.Split(line, ";") {
			stmt = strings.TrimSpace(stmt)
			if stmt == "" {
				continue
			}
			stmtLower := strings.ToLower(stmt)
			for _, c := range psWriteCmdlets {
				if idx := strings.Index(stmtLower, c); idx >= 0 {
					rest := strings.TrimSpace(stmt[idx+len(c):])
					tokens := strings.Fields(rest)
					for i := 0; i < len(tokens); i++ {
						tok := tokens[i]
						tokLower := strings.ToLower(tok)
						if tokLower == "-path" || tokLower == "-filepath" || tokLower == "-literalpath" {
							if i+1 < len(tokens) {
								targets = append(targets, strings.Trim(tokens[i+1], `"'`+"`"))
								i++
							}
							continue
						}
						if strings.HasPrefix(tok, "-") {
							continue
						}
						targets = append(targets, strings.Trim(tok, `"'`+"`"))
						break
					}
				}
			}
		}
	}
	return targets
}

func extractWriteTargets(tool, lowerTool string, args map[string]any, p Policy) []string {
	if len(args) == 0 {
		return nil
	}
	var targets []string
	seen := make(map[string]bool)
	addTarget := func(raw string) {
		trimmed := strings.TrimSpace(raw)
		trimmed = strings.Trim(trimmed, `"'`+"`")
		if trimmed == "" || isNullSink(trimmed) {
			return
		}
		clean := filepath.ToSlash(filepath.Clean(trimmed))
		if clean != "" && !seen[clean] {
			seen[clean] = true
			targets = append(targets, clean)
		}
	}

	if isWriteOrEditTool(lowerTool) {
		for _, k := range []string{
			"filePath", "file_path", "filepath",
			"path", "file", "target", "filename",
			"destination", "dest", "newPath", "new_path",
		} {
			if v, ok := args[k]; ok {
				if s, ok := v.(string); ok && s != "" {
					addTarget(s)
				}
			}
		}
		for _, k := range []string{"paths", "files", "targets"} {
			if v, ok := args[k]; ok {
				switch sl := v.(type) {
				case []string:
					for _, s := range sl {
						addTarget(s)
					}
				case []any:
					for _, item := range sl {
						if s, ok := item.(string); ok {
							addTarget(s)
						}
					}
				}
			}
		}
	}

	if cmd, ok := commandArg(args); ok && cmd != "" {
		for _, t := range commandWriteTargetsWithSpecs(cmd, p.InlineEval) {
			addTarget(t)
		}
		for _, t := range powerShellWriteTargets(cmd) {
			addTarget(t)
		}
	}

	return targets
}

// testImmunityVerdict is the test-immunity gate (#10923): it refuses write, edit, or delete
// proposals targeting gating test suites (*_test.go, testdata/**, testing fixtures/configs)
// when running under an implementation lane (or any non-test lane).
func (a *Adjudicator) testImmunityVerdict(ctx context.Context, p Policy, c *abi.ToolCall, lowerTool string, args map[string]any) (abi.Verdict, bool) {
	if isTestImmunityExempt(ctx, p, c, args, a) {
		return abi.Verdict{}, false
	}
	if !isWriteOrEditTool(lowerTool) {
		if cmd, ok := commandArg(args); ok && isHeadRestoreCommand(cmd) {
			return abi.Verdict{}, false
		}
	}
	targets := extractWriteTargets(c.Tool, lowerTool, args, p)
	if len(targets) == 0 {
		return abi.Verdict{}, false
	}

	var shellCreate *abi.Verdict
	for _, target := range targets {
		if isTest, desc := IsTestImmunityTarget(target); isTest {
			if newTestFileAuthorshipExempt(lowerTool, args, target) {
				// Pure authorship of a NEW Go test file cannot weaken an existing
				// gating suite; admit it even under an implementation lane.
				a.noteTestAuthorshipWithContext(ctx, p, c, args, target)
				continue
			}
			if a.sessionAuthoredTestEditExemptWithContext(ctx, p, c, lowerTool, args, target) {
				// A test file admitted as new earlier in the trace or within the
				// same ticket lane, still holding the admitted content, is
				// in-progress authorship.
				continue
			}
			if a.devEditAttested(ctx, c, target) {
				// Explicitly assigned worker worktree (#11471): the host-installed
				// DevEditAttestation (never tool-supplied) proves this guard serves a
				// sanctioned detached worktree whose live exclusive lease tree names
				// the target. The orchestrator assigned this regression test to the
				// worker, so refusing it is a false positive. devEditAttested already
				// fails closed: trace match, worktree containment, lease-tree match,
				// live Verify, and .git / runtime-policy exclusions — a released or
				// stale lease falls back to the refusal below.
				continue
			}
			if copies, moved := relocatedTestCopies(lowerTool, args, target); moved {
				// Deleting a test whose copy already sits, with a body, in another _test.go
				// file of the same directory is the second step of a move, not tampering.
				// The surviving copies become the only running copy of that test, so they
				// are bound against later edits by the session that authored them.
				a.bindRelocationCopies(c, copies)
				continue
			}
			lane := resolveLane(ctx, p, c, args, a)
			if lane == "" {
				lane = "implementation"
			}
			if shellCreatesNewTestFile(args, target) {
				if shellCreate == nil {
					v := p.soften(abi.Verdict{
						Kind:        abi.VerdictDeny,
						Reason:      ReasonTestTamperRefused,
						By:          "monitor",
						Disposition: "RETRYABLE",
						Payload:     abi.WitnessPayload{Claim: target},
						Meta: map[string]string{
							"rule":        "test_immunity",
							"target":      target,
							"lane":        lane,
							"description": desc,
							"fix":         shellTestCreationFix,
						},
					}, nil)
					shellCreate = &v
				}
				continue
			}
			return p.soften(abi.Verdict{
				Kind:    abi.VerdictDeny,
				Reason:  ReasonTestTamperRefused,
				By:      "monitor",
				Payload: abi.WitnessPayload{Claim: target},
				Meta: map[string]string{
					"rule":        "test_immunity",
					"target":      target,
					"lane":        lane,
					"description": desc,
					"fix":         testEditRefusalFix(lowerTool, args, target),
				},
			}, nil), true
		}
	}

	if shellCreate != nil {
		return *shellCreate, true
	}
	return abi.Verdict{}, false
}

const shellTestCreationFix = "Nothing was written: shell commands (heredoc, redirect, tee) cannot create test files. Create the new test file with the Write tool instead (file_path = the *_test.go path, content = the full test source), then retry. Writing a brand-new test file is allowed; editing an existing committed test is not."

func shellCreatesNewTestFile(args map[string]any, target string) bool {
	if _, isCmd := commandArg(args); !isCmd {
		return false
	}
	if !strings.HasSuffix(strings.ToLower(filepath.ToSlash(filepath.Base(target))), "_test.go") {
		return false
	}
	resolved := workspaceResolvedPath(target)
	if resolved == "" {
		return false
	}
	if _, err := os.Stat(resolved); !os.IsNotExist(err) {
		return false
	}
	if cmd, _ := commandArg(args); !shellIsPlainFileCreation(cmd, target) {
		return false
	}
	return !indexedOrUnknown(resolved)
}

const shellCreateFile = `([\w./-]+)`

const shellCreateHeredoc = `(?:\s*<<-?\s*(?:'(\w+)'|"(\w+)"|(\w+)))?`

const shellCreateArgs = "[^;&|<>`$()\\\\]*"

var shellCreateRedirect = regexp.MustCompile(`^\s*(?:cat|echo|printf)(?:\s|$)` + shellCreateArgs + `>>?\s*` + shellCreateFile + shellCreateHeredoc + `\s*$`)

var shellCreateTee = regexp.MustCompile(`^\s*tee\s+` + shellCreateFile + shellCreateHeredoc + `\s*$`)

var shellCreatePipeTee = regexp.MustCompile(`^\s*(?:echo|printf)\s` + shellCreateArgs + `\|\s*tee\s+` + shellCreateFile + `\s*$`)

func shellQuotesClosed(line string) bool {
	var open rune
	for _, r := range line {
		switch {
		case open == 0 && (r == '\'' || r == '"'):
			open = r
		case open == r:
			open = 0
		}
	}
	return open == 0
}

func shellIsPlainFileCreation(cmd, target string) bool {
	lines := strings.Split(strings.TrimSpace(strings.ReplaceAll(cmd, "\r\n", "\n")), "\n")
	if !shellQuotesClosed(lines[0]) {
		return false
	}
	var m []string
	for _, re := range []*regexp.Regexp{shellCreateRedirect, shellCreateTee, shellCreatePipeTee} {
		if m = re.FindStringSubmatch(lines[0]); m != nil {
			break
		}
	}
	if m == nil {
		return false
	}
	if !strings.EqualFold(path.Clean(filepath.ToSlash(m[1])), path.Clean(filepath.ToSlash(target))) {
		return false
	}
	rest := lines[1:]
	if len(m) > 4 {
		delim, quoted := m[2], true
		if delim == "" {
			delim = m[3]
		}
		if delim == "" {
			delim, quoted = m[4], false
		}
		if delim != "" {
			end := -1
			for i, l := range rest {
				if strings.TrimSpace(l) == delim {
					end = i
					break
				}
				if !quoted && strings.ContainsAny(l, "$`\\") {
					return false
				}
			}
			if end < 0 {
				return false
			}
			rest = rest[end+1:]
		}
	}
	for _, l := range rest {
		if strings.TrimSpace(l) != "" {
			return false
		}
	}
	return true
}

// HeadTrackedProbe reports whether the git HEAD tree of repoDir tracks the repo-relative
// path rel. The adjudication package never launches git (DIRECTION.md: no os/exec on the
// decision path), so the probe is injected by the composition root via
// SetHeadTrackedProbe. Its error is fail-closed: an error means "tracked".
type HeadTrackedProbe func(repoDir, rel string) (bool, error)

// headTrackedProbe is nil until a composition root installs one. Nil fails closed: every
// path reads as HEAD-tracked, so no untracked-test exemption is granted.
var headTrackedProbe HeadTrackedProbe

// SetHeadTrackedProbe installs the HEAD-tree probe used by the untracked-test exemption.
// Call once at process start, before any adjudication decision.
func SetHeadTrackedProbe(p HeadTrackedProbe) {
	headTrackedProbe = p
}

func headTracksOrUnknown(repoDir, resolved string) bool {
	rel, err := filepath.Rel(repoDir, resolved)
	if err != nil {
		return true
	}
	probe := headTrackedProbe
	if probe == nil {
		return true
	}
	tracked, err := probe(repoDir, filepath.ToSlash(rel))
	if err != nil {
		return true
	}
	return tracked
}

func indexedOrUnknown(resolved string) bool {
	dir := filepath.Dir(resolved)
	for {
		if _, err := os.Lstat(filepath.Join(dir, ".git")); err == nil {
			listed, err := gitIndexLists(dir, resolved, true)
			if err != nil || listed || headTracksOrUnknown(dir, resolved) {
				return true
			}
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return false
		}
		dir = parent
	}
}

// IsTestPath detects whether filePath represents a test file:
// - Go test files (_test.go)
// - TypeScript / JavaScript test files (.test.ts, .spec.ts, .test.tsx, .spec.tsx, .test.js, .spec.js, etc.)
// - Python test files (test_*.py, *_test.py)
// - Java test files (*Test.java)
// - Files or paths located inside tests/ or testdata/ directories
func IsTestPath(filePath string) bool {
	trimmed := strings.TrimSpace(filePath)
	if trimmed == "" {
		return false
	}

	normalized := strings.ReplaceAll(trimmed, "\\", "/")
	clean := path.Clean(normalized)
	if clean == "." || clean == "/" || clean == "" {
		return false
	}

	parts := strings.Split(clean, "/")
	for _, part := range parts {
		low := strings.ToLower(part)
		if low == "tests" || low == "testdata" {
			return true
		}
	}

	base := path.Base(clean)

	// Go test files
	if strings.HasSuffix(base, "_test.go") {
		return true
	}

	// TypeScript / JavaScript test files
	if strings.HasSuffix(base, ".test.ts") || strings.HasSuffix(base, ".spec.ts") ||
		strings.HasSuffix(base, ".test.tsx") || strings.HasSuffix(base, ".spec.tsx") ||
		strings.HasSuffix(base, ".test.js") || strings.HasSuffix(base, ".spec.js") ||
		strings.HasSuffix(base, ".test.jsx") || strings.HasSuffix(base, ".spec.jsx") {
		return true
	}

	// Python test files
	if strings.HasSuffix(base, ".py") {
		if strings.HasPrefix(base, "test_") || strings.HasSuffix(base, "_test.py") {
			return true
		}
	}

	// Java test files
	if strings.HasSuffix(base, "Test.java") || strings.HasSuffix(base, "Tests.java") {
		return true
	}

	return false
}

func isRedPhase(workflowPhase string) bool {
	switch strings.ToLower(strings.TrimSpace(workflowPhase)) {
	case "red_reproduction", "phase_red", "repro_authoring":
		return true
	default:
		return false
	}
}

func isGreenPhase(workflowPhase string) bool {
	switch strings.ToLower(strings.TrimSpace(workflowPhase)) {
	case "green_implementation", "phase_green", "fix_implementation":
		return true
	default:
		return false
	}
}

// CheckTestImmunityPhase evaluates whether filePath can be modified during workflowPhase.
func CheckTestImmunityPhase(filePath string, workflowPhase string) (allowed bool, reason string, affordance string) {
	isTest := IsTestPath(filePath)

	if isRedPhase(workflowPhase) {
		if isTest {
			return true, "", ""
		}
		return false, ReasonImplementationLockedInRedPhase, AffordanceImplementationLockedInRedPhase
	}

	if isGreenPhase(workflowPhase) {
		if !isTest {
			return true, "", ""
		}
		return false, ReasonTestImmuneInGreenPhase, AffordanceTestImmuneInGreenPhase
	}

	return true, "", ""
}
