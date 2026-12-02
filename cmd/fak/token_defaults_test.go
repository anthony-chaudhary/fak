package main

// token_defaults_test.go — the regression sentinel for fak's OUT-OF-THE-BOX token-saving
// default stack. The token-defaults scorecard (`fak token-defaults-scorecard`) scores
// which stacking savers are on by default; this test is the lock its `default_on_locked`
// KPI requires, so a peer who silently flips a saver back to off — unwires the tool floor,
// drops the vDSO default, or zeroes the compaction budget — reds CI here, not in
// production. Each assertion reads the REAL entrypoint declaration (cmd/fak/serve.go,
// cmd/fak/guard.go) or the gateway Default* constant, so it pins the binary's actual
// default, never a copy that could drift from it.
//
// The ctxplan O(1) view (ctxview) was flipped ON by default once its GPU-free witness landed
// (selfcheck + the on-the-wire gateway test keeping the Anthropic cache prefix byte-identical
// with exact recall — docs/notes/CTXVIEW-DEFAULT-ON-WITNESS-2026-06-28.md) and the fleet
// dogfooded the realized reuse (75.1%, #1114); the lock below now pins its conservative 8000
// default, the same way elision was flipped on once adversarial verification + a synthetic
// dogfood + a real-corpus prevalence scan supported it.
// The byte-faithful provider-cache passthrough is locked separately by
// internal/gateway's TestAnthropicMessagesPassthroughStreamsLiveAndAdjudicates (upstream
// body byte-identical to the inbound → the client's prompt-cache prefix survives).

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/gateway"
	"github.com/anthony-chaudhary/fak/internal/headroom"
)

// readEntrypoint reads a cmd/fak source file from the package directory (go test runs with
// CWD = the package dir), so the assertions bind the real flag declarations.
func readEntrypoint(t *testing.T, name string) string {
	t.Helper()
	b, err := os.ReadFile(name)
	if err != nil {
		t.Fatalf("read %s: %v", name, err)
	}
	return string(b)
}

// readGuardSourceFiles returns the guard entrypoint source: guard.go plus manage_flags.go,
// guard_manage_stages.go, and launch_run.go (the launchRun stage methods cmdManageCommand calls). A wiring assertion on
// a guard flag or gateway literal must bind both files.
func readGuardSourceFiles() ([]byte, error) {
	a, err := os.ReadFile("guard.go")
	if err != nil {
		return nil, err
	}
	b, err := os.ReadFile("manage_flags.go")
	if err != nil {
		return nil, err
	}
	c, err := os.ReadFile("guard_manage_stages.go")
	if err != nil {
		return nil, err
	}
	d, err := os.ReadFile("launch_run.go")
	if err != nil {
		return nil, err
	}
	return append(append(append(a, b...), c...), d...), nil
}

// readServeSources returns the serve entrypoint's non-test sources, concatenated in name
// order. The serve wiring is split across serve*.go siblings (serve.go holds the flags and
// the runtime, serve_gateway.go the gateway.Config literal), so a wiring assertion must bind
// the whole serve surface rather than one file.
func readServeSources(t *testing.T) string {
	t.Helper()
	src, err := serveSourceText()
	if err != nil {
		t.Fatalf("read serve sources: %v", err)
	}
	return src
}

// serveEntrypointFiles returns each non-test serve*.go source separately, in name order.
// Callers that must parse Go (go/parser rejects several package clauses in one string) take
// one file at a time.
func serveEntrypointFiles(t *testing.T) []string {
	t.Helper()
	files, err := serveSourceFiles()
	if err != nil {
		t.Fatalf("read serve sources: %v", err)
	}
	return files
}

// serveSourceText joins serveSourceFiles with newlines for substring wiring assertions.
func serveSourceText() (string, error) {
	files, err := serveSourceFiles()
	return strings.Join(files, "\n"), err
}

// serveSourceFiles reads each non-test serve*.go source in name order.
func serveSourceFiles() ([]string, error) {
	names, err := filepath.Glob("serve*.go")
	if err != nil {
		return nil, err
	}
	var out []string
	for _, name := range names {
		if strings.HasSuffix(name, "_test.go") {
			continue
		}
		b, err := os.ReadFile(name)
		if err != nil {
			return nil, err
		}
		out = append(out, string(b))
	}
	return out, nil
}

// parseServeMerged merges the declarations of every serve*.go source into one ast.File, so
// an AST wiring assertion sees the whole serve surface regardless of which sibling holds a
// function.
func parseServeMerged() (*ast.File, error) {
	names, err := filepath.Glob("serve*.go")
	if err != nil {
		return nil, err
	}
	merged := &ast.File{}
	fset := token.NewFileSet()
	for _, name := range names {
		if strings.HasSuffix(name, "_test.go") {
			continue
		}
		file, err := parser.ParseFile(fset, name, nil, 0)
		if err != nil {
			return nil, err
		}
		merged.Decls = append(merged.Decls, file.Decls...)
	}
	return merged, nil
}

// TestTokenDefault_CompactHistoryDefaultsOn pins the 2026-11-10 hosting-simplification split
// posture for history compaction: the GUARD door keeps the armed library default
// (gateway.DefaultCompactHistoryBudget, a non-zero resident-token budget), while the SERVE door
// resolves its own raw serving-router posture (gateway.DefaultServeCompactHistoryBudget, 0 — the
// body is forwarded byte-for-byte). Each door must wire ITS OWN posture const; a door silently
// inheriting the other's posture is the drift this lock exists for.
func TestTokenDefault_CompactHistoryDefaultsOn(t *testing.T) {
	if gateway.DefaultCompactHistoryBudget <= 0 {
		t.Fatalf("DefaultCompactHistoryBudget must be default-on (>0) for the guard door, got %d", gateway.DefaultCompactHistoryBudget)
	}
	if !strings.Contains(readEntrypoint(t, "guard.go")+readEntrypoint(t, "manage_flags.go")+readEntrypoint(t, "launch_run.go")+readEntrypoint(t, "guard_manage_stages.go"), `fs.Int("compact-history-budget", gateway.DefaultCompactHistoryBudget`) {
		t.Errorf("guard.go must wire --compact-history-budget to gateway.DefaultCompactHistoryBudget (the armed harness posture)")
	}
	if !strings.Contains(readEntrypoint(t, "serve.go"), `fs.Int("compact-history-budget", gateway.DefaultServeCompactHistoryBudget`) {
		t.Errorf("serve.go must wire --compact-history-budget to gateway.DefaultServeCompactHistoryBudget (the raw serving-router posture, 2026-11-10 hosting-simplification flip)")
	}
}

// TestTokenDefault_VdsoDefaultsOn pins the vDSO dedup fast path ON by default: serve.go's
// flag defaults true and guard.go enables it structurally in the gateway Config.
func TestTokenDefault_VdsoDefaultsOn(t *testing.T) {
	if !strings.Contains(readEntrypoint(t, "serve.go"), `fs.Bool("vdso", true`) {
		t.Errorf("serve.go must default --vdso to true (lossless dedup on by default)")
	}
	if !regexp.MustCompile(`VDSO:\s+true`).MatchString(readEntrypoint(t, "guard.go") + readEntrypoint(t, "manage_flags.go") + readEntrypoint(t, "launch_run.go") + readEntrypoint(t, "guard_manage_stages.go")) {
		t.Errorf("guard.go must set gateway Config VDSO: true (dedup on by default)")
	}
}

// TestTokenDefault_ToolFloorDefaultsOn pins tool-floor pruning ON by default: both front
// doors set the gateway Config ToolFloorDenies predicate, which prunes provably-unreachable
// tool definitions from the Anthropic passthrough (fewer tool-definition tokens, fail-safe).
func TestTokenDefault_ToolFloorDefaultsOn(t *testing.T) {
	for _, f := range []string{"serve.go", "guard.go"} {
		source := readEntrypoint(t, f)
		if f == "guard.go" {
			source += readEntrypoint(t, "manage_flags.go") + readEntrypoint(t, "launch_run.go") + readEntrypoint(t, "guard_manage_stages.go")
		}
		if f == "serve.go" {
			source = readServeSources(t)
		}
		if !strings.Contains(source, "ToolFloorDenies:") {
			t.Errorf("%s must set gateway Config ToolFloorDenies (tool-floor pruning on by default)", f)
		}
	}
}

// TestTokenDefault_ElideDefaultsOn pins the 2026-11-10 hosting-simplification split posture for
// oversized-result elision: the GUARD door keeps the armed library default
// (gateway.DefaultElideResultBytes, a non-zero byte threshold), while the SERVE door resolves its
// own raw serving-router posture (gateway.DefaultServeElideResultBytes, 0 — elision off). Each
// door must wire ITS OWN posture const; a door silently inheriting the other's posture is the
// drift this lock exists for.
func TestTokenDefault_ElideDefaultsOn(t *testing.T) {
	if gateway.DefaultElideResultBytes <= 0 {
		t.Fatalf("DefaultElideResultBytes must be default-on (>0) for the guard door, got %d", gateway.DefaultElideResultBytes)
	}
	if !strings.Contains(readEntrypoint(t, "guard.go")+readEntrypoint(t, "manage_flags.go")+readEntrypoint(t, "launch_run.go")+readEntrypoint(t, "guard_manage_stages.go"), `fs.Int("elide-result-bytes", gateway.DefaultElideResultBytes`) {
		t.Errorf("guard.go must wire --elide-result-bytes to gateway.DefaultElideResultBytes (the armed harness posture)")
	}
	if !strings.Contains(readEntrypoint(t, "serve.go"), `fs.Int("elide-result-bytes", gateway.DefaultServeElideResultBytes`) {
		t.Errorf("serve.go must wire --elide-result-bytes to gateway.DefaultServeElideResultBytes (the raw serving-router posture, 2026-11-10 hosting-simplification flip)")
	}
}

// TestTokenDefault_CtxViewDefaultsOn pins the 2026-11-10 hosting-simplification split posture for
// the ctxplan O(1) view lever: the GUARD door keeps the witnessed default-on budget
// (agent.DefaultCtxViewBudget, 8000 — docs/notes/CTXVIEW-DEFAULT-ON-WITNESS-2026-06-28.md), while
// the SERVE door resolves its own raw serving-router posture (gateway.DefaultServeCtxViewBudget,
// 0 — the forwarded history is byte-for-byte). The planner is fail-open (only ever shortens;
// falls open to the full history on any doubt). Each door must wire ITS OWN posture const.
func TestTokenDefault_CtxViewDefaultsOn(t *testing.T) {
	if agent.DefaultCtxViewBudget <= 0 {
		t.Fatalf("agent.DefaultCtxViewBudget must be default-on (>0) for the guard door, got %d", agent.DefaultCtxViewBudget)
	}
	if !strings.Contains(readEntrypoint(t, "guard.go")+readEntrypoint(t, "manage_flags.go")+readEntrypoint(t, "launch_run.go")+readEntrypoint(t, "guard_manage_stages.go"), `fs.Int("ctx-view-budget", agent.DefaultCtxViewBudget`) {
		t.Errorf("guard.go must wire --ctx-view-budget to agent.DefaultCtxViewBudget (the witnessed 8000-resident-token budget)")
	}
	if !strings.Contains(readEntrypoint(t, "serve.go"), `fs.Int("ctx-view-budget", gateway.DefaultServeCtxViewBudget`) {
		t.Errorf("serve.go must wire --ctx-view-budget to gateway.DefaultServeCtxViewBudget (the raw serving-router posture, 2026-11-10 hosting-simplification flip)")
	}
}

// TestTokenDefaultsSnapshotFresh pins the committed scorecard doc to the binary's REAL
// source-derived defaults: it regenerates the markdown the same way `--markdown` does and asserts
// it byte-equals docs/serving/token-defaults-scorecard.md. This closes the regression hole that
// let the doc drift unnoticed — when oversized-result elision was flipped on by default, the
// committed snapshot kept advertising it OFF (4/6) to cost-conscious operators, because nothing
// bound the doc to the source. A future flip the doc would misreport now reds here, with the exact
// regenerate command. EOL is normalized so a CRLF checkout (autocrlf=true) is not a false failure.
func TestTokenDefaultsSnapshotFresh(t *testing.T) {
	const root = "../.."
	payload := collectTokenDefaultsScorecard(root)
	if payload["schema"] != "fak-token-defaults-scorecard/3" {
		t.Fatalf("detector schema = %v, want fak-token-defaults-scorecard/3", payload["schema"])
	}
	raw, err := os.ReadFile(root + "/docs/serving/token-defaults-scorecard.md")
	if err != nil {
		t.Fatalf("read committed snapshot: %v", err)
	}
	want := strings.ReplaceAll(string(raw), "\r\n", "\n")
	// JSON and Markdown receive this exact corpus object; freshness therefore
	// proves identical detector inputs rather than two independently authored views.
	got := renderTokenDefaultsMarkdown(payload["corpus"].(map[string]any))
	if want != got {
		t.Errorf("docs/serving/token-defaults-scorecard.md is STALE vs the source-derived defaults — regenerate it:\n"+
			"  go run ./cmd/fak token-defaults-scorecard --markdown > docs/serving/token-defaults-scorecard.md\n"+
			"committed snapshot len=%d, regenerated len=%d", len(want), len(got))
	}
}

// TestTokenDefaultsLeversDerivedFromSource guards the anti-gaming rule for THIS scorecard: each
// lever's on/off must be DERIVED from the entrypoint source, never a hardcoded roster claim. It
// asserts the elision, stale-elision, and ctxview flips are reflected (all ON), ctxview is no
// longer gated, and the headline counters match (all 7 stacked), so the scorecard cannot report a
// default that contradicts the binary.
func TestTokenDefaultsLeversDerivedFromSource(t *testing.T) {
	c := collectTokenDefaultsScorecardWithInputs("../..", loadTokenDefaultSources("../.."), headroom.Names(), "noop")["corpus"].(map[string]any)
	if got := c["stacked_on"].(int); got != 9 {
		t.Errorf("stacked_on derived = %d, want 9 (9/9 safe savers on by default)", got)
	}
	if got := c["levers_total"].(int); got != 10 {
		t.Errorf("levers_total = %d, want 10 including the registered headroom family", got)
	}
	defects := c["defects"].([]string)
	if len(defects) != 1 || !strings.Contains(defects[0], "#3536 OPEN") {
		t.Fatalf("detector debt = %v, want only the committed #3536 OPEN gate", defects)
	}
	on := map[string]bool{}
	gated := map[string]bool{}
	for _, raw := range c["lever_status"].([]map[string]any) {
		on[raw["key"].(string)] = raw["on"].(bool)
		gated[raw["key"].(string)] = raw["gated"].(bool)
	}
	if !on["elideresult"] {
		t.Errorf("elideresult must derive ON from source (the default-on flip), got OFF")
	}
	if !on["elidestale"] {
		t.Errorf("elidestale must derive ON from source (the default-on flip of read-lifecycle STALE elision), got OFF")
	}
	if gated["elidestale"] {
		t.Errorf("elidestale must no longer be gated once it is on by default")
	}
	if !on["ctxview"] {
		t.Errorf("ctxview must derive ON from source (the default-on flip at 8000), got OFF")
	}
	if gated["ctxview"] {
		t.Errorf("ctxview must no longer be gated once it is on by default")
	}
	if on["headroomcompressor"] || !gated["headroomcompressor"] {
		t.Errorf("headroom family must report selected noop/default-off behind an explicit gate")
	}
}

func TestTokenDefaultsRegisteredCompressorCoverageIsExhaustive(t *testing.T) {
	root := "../.."
	registered := append(headroom.Names(), "fixture-unbound-compressor")
	c := collectTokenDefaultsScorecardWithInputs(root, loadTokenDefaultSources(root), registered, "noop")["corpus"].(map[string]any)
	if got := strings.Join(c["defects"].([]string), "\n"); !strings.Contains(got, `registered headroom compressor "fixture-unbound-compressor"`) {
		t.Fatalf("unbound registered compressor escaped HARD debt:\n%s", got)
	}
}

func TestTokenDefaultsMissingExecutableLockCreatesDebt(t *testing.T) {
	root := "../.."
	sources := loadTokenDefaultSources(root)
	path := "cmd/fak/token_defaults_test.go"
	// The expected words survive in a comment, but the executable assertion is
	// removed. Parsed syntax must reject this decoy.
	mutated := strings.Replace(sources.read(path), `if !strings.Contains(readEntrypoint(t, "serve.go"), `+"`"+`fs.Bool("vdso", true`+"`"+`) {`, `// if !strings.Contains(readEntrypoint(t, "serve.go"), `+"`"+`fs.Bool("vdso", true`+"`"+`) {
	if false {`, 1)
	c := collectTokenDefaultsScorecardWithInputs(root, sources.withOverride(path, mutated), headroom.Names(), "noop")["corpus"].(map[string]any)
	if got := strings.Join(c["defects"].([]string), "\n"); !strings.Contains(got, "vdso: default-on state has no executable regression sentinel") {
		t.Fatalf("dead/comment-only lock escaped HARD debt:\n%s", got)
	}
}
