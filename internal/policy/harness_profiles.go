package policy

import (
	"crypto/sha256"
	_ "embed"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/adjudicator"
)

//go:embed harness-profiles.json
var harnessProfilesJSON []byte

//go:embed testdata/codex-tool-schema.json
var codexToolSchemaJSON []byte

// Profile lint for harness policy floors (issue #2595).
//
// The embedded guard floor (cmd/fak/guard-default-policy.json) admits a growing
// set of harness tool aliases — Claude Code's PascalCase names, Codex's
// snake_case planning/shell names, OpenCode's lowercase names, MCP client verbs.
// Hand-maintaining that floor invites two regressions the postmortem
// (docs/notes/HARNESS-TOOL-DIALECT-GUARD-FLOOR-2026-07-03.md) names directly:
//
//   - a new host-plumbing name (Codex's update_plan) lands off-floor and a
//     guarded /goal turn loops on DEFAULT_DENY before it can do anything;
//   - a new shell-like name (shell_command, functions.shell_command, a future
//     harness's run terminal) lands ON the floor without the rm -rf / sudo /
//     curl|sh / out-of-tree-write denies, weakening the danger floor while
//     fixing compatibility.
//
// harness-profiles.json is the single description of (a) the shared
// dangerous-command rule sets every shell-like alias must inherit, (b) the
// shell-like aliases and which sets they inherit, and (c) the first-class
// harness profiles whose required host-plumbing tools the floor must cover.
// LintHarnessProfiles compares a floor manifest against it and returns one
// human-readable defect string per problem (nil/empty = clean). It is the CI
// gate: a shell alias missing an inherited rule, a harness whose required tool
// is off-floor, or an unclassified shell-program name on the allow list each
// fail the build.

// harnessRuleEntry is one deny pattern inside a named shell-danger rule set.
type harnessRuleEntry struct {
	DenyRegex string `json:"deny_regex"`
}

// harnessRuleSet bundles the deny patterns a shell-like tool must carry on a
// given argument field to count as inheriting that danger class.
type harnessRuleSet struct {
	Arg   string             `json:"arg"`
	Rules []harnessRuleEntry `json:"rules"`
}

// harnessShellAlias declares one shell-like tool alias and the named rule sets
// its argument field must inherit, so an admitted shell never bypasses the
// shared danger floor.
type harnessShellAlias struct {
	Name     string   `json:"name"`
	Arg      string   `json:"arg,omitempty"`
	Inherits []string `json:"inherits"`
}

// HarnessCoordinationGuidance provides structured steering for subagent coordination,
// read tool preferences, and recovery workflows.
type HarnessCoordinationGuidance struct {
	TimeoutRecovery    string   `json:"timeout_recovery,omitempty"`
	ReadToolPreference string   `json:"read_tool_preference,omitempty"`
	RecommendedTools   []string `json:"recommended_tools,omitempty"`
}

// harnessProfileDecl is one first-class harness (Claude Code, Codex, OpenCode,
// MCP client) whose required host-plumbing tools the embedded floor must cover.
type harnessProfileDecl struct {
	Name                 string                       `json:"name"`
	RequiredTools        []string                     `json:"required_tools"`
	StarterPrompts       []string                     `json:"starter_prompts,omitempty"`
	CoordinationGuidance *HarnessCoordinationGuidance `json:"coordination_guidance,omitempty"`
}

type harnessProfilesDoc struct {
	ShellRuleSets map[string]harnessRuleSet `json:"shell_rule_sets"`
	ShellAliases  []harnessShellAlias       `json:"shell_aliases"`
	Harnesses     []harnessProfileDecl      `json:"harnesses"`
}

type capturedToolSchemaProvenance struct {
	Product    string `json:"product"`
	Version    string `json:"version"`
	CapturedOn string `json:"captured_on"`
	Sanitized  bool   `json:"sanitized"`
}

type capturedToolInputSchema struct {
	Type       string                     `json:"type"`
	Properties map[string]json.RawMessage `json:"properties"`
	Required   []string                   `json:"required"`
}

type capturedShellExecutor struct {
	Name                  string                  `json:"name"`
	Source                string                  `json:"source"`
	CommandArg            string                  `json:"command_arg"`
	InputSchema           capturedToolInputSchema `json:"input_schema"`
	RequiredDangerClasses []string                `json:"required_danger_classes"`
}

type capturedHostTool struct {
	Name           string `json:"name"`
	Classification string `json:"classification"`
}

type capturedToolSchemaDoc struct {
	Schema         string                       `json:"schema"`
	Provenance     capturedToolSchemaProvenance `json:"provenance"`
	ShellExecutors []capturedShellExecutor      `json:"shell_executors"`
	HostTools      []capturedHostTool           `json:"host_tools,omitempty"`
}

// normalizeDangerRegex collapses a leading inline case-insensitive flag so a
// case-insensitive pattern (which matches a SUPERSET) satisfies its
// case-sensitive twin. The cross-platform shell_command alias carries the
// (?i) terraform-destroy rule; the posix rule set's canonical terraform-destroy
// rule is case-sensitive. A stricter rule always stands in for a weaker one, so
// the normalized comparison treats them as equivalent.
func normalizeDangerRegex(s string) string {
	return strings.TrimPrefix(s, "(?i)")
}

// shellProgramNames are tool-name segments that are unambiguously a shell
// program; an allow-listed tool whose final segment matches one must carry
// danger rules. Kept tight (exact match, not substring) to avoid false
// positives on orchestration names like BashOutput or KillShell.
var shellProgramNames = map[string]bool{
	"bash": true, "powershell": true, "pwsh": true, "sh": true,
	"zsh": true, "fish": true, "ksh": true, "csh": true, "tcsh": true,
}

func shellToolSegment(tool string) string {
	last := tool
	if i := strings.LastIndex(last, "."); i >= 0 {
		last = last[i+1:]
	}
	if i := strings.LastIndex(last, "__"); i >= 0 {
		last = last[i+2:]
	}
	return strings.ToLower(last)
}

func looksShellLike(tool string) bool {
	return shellProgramNames[shellToolSegment(tool)]
}

func shellAliasFor(prof harnessProfilesDoc, tool string) (harnessShellAlias, bool) {
	for _, alias := range prof.ShellAliases {
		if strings.EqualFold(alias.Name, tool) {
			return alias, true
		}
	}
	return harnessShellAlias{}, false
}

func shellRuleArg(alias harnessShellAlias, set harnessRuleSet) string {
	if alias.Arg != "" {
		return alias.Arg
	}
	return set.Arg
}

type compiledShellAlias struct {
	nameExact  string
	inherits   []string
	rules      []ArgRule
	predicates []adjudicator.ArgPredicate
}

type compiledHarnessProfiles struct {
	doc            harnessProfilesDoc
	aliasesByLower map[string]compiledShellAlias
	aliasesByExact map[string]harnessShellAlias
	windowsSets    []string
	posixSets      []string
	windowsRules   []ArgRule
	posixRules     []ArgRule
	windowsPreds   []adjudicator.ArgPredicate
	posixPreds     []adjudicator.ArgPredicate
	// compileErrs records shell-danger rule sets that failed to compile. A
	// non-empty list means some inherited danger predicates are absent; the
	// regression test asserts it stays empty.
	compileErrs []error
	err         error
}

type compiledCodexSchema struct {
	doc capturedToolSchemaDoc
	err error
}

var (
	compiledProfilesOnce sync.Once
	compiledProfilesData compiledHarnessProfiles

	compiledSchemaOnce sync.Once
	compiledSchemaData compiledCodexSchema

	lintHarnessCacheMu sync.RWMutex
	lintHarnessCache   = make(map[[32]byte][]string)
)

// shellRulePlaceholderTool names the tool carried by danger predicates compiled
// for the shared (unaliased) windows/posix rule sets. compileArgRules requires a
// non-empty tool, and every consumer (AttachShellDangerRules, ShellDangerRulesFor)
// overrides Tool with the concrete tool name, so the placeholder never reaches
// the adjudicator as-is.
const shellRulePlaceholderTool = "shell_danger_placeholder"

func buildCompiledRulesAndPreds(doc harnessProfilesDoc, tool string, sets []string, alias harnessShellAlias, declared bool) ([]ArgRule, []adjudicator.ArgPredicate, error) {
	ruleTool := tool
	if strings.TrimSpace(ruleTool) == "" {
		ruleTool = shellRulePlaceholderTool
	}
	var rules []ArgRule
	for _, setName := range sets {
		set, ok := doc.ShellRuleSets[setName]
		if !ok {
			return nil, nil, fmt.Errorf("shell rule set %q is not defined in harness profiles", setName)
		}
		arg := set.Arg
		if declared {
			arg = shellRuleArg(alias, set)
		}
		for _, entry := range set.Rules {
			rules = append(rules, ArgRule{Tool: ruleTool, Arg: arg, DenyRegex: entry.DenyRegex})
		}
	}
	if len(rules) == 0 {
		return nil, nil, nil
	}
	preds, err := compileArgRules(rules)
	if err != nil {
		return rules, nil, fmt.Errorf("compile shell danger rules for %q: %w", tool, err)
	}
	return rules, preds, nil
}

func getCompiledHarnessProfiles() *compiledHarnessProfiles {
	compiledProfilesOnce.Do(func() {
		var prof harnessProfilesDoc
		if err := json.Unmarshal(harnessProfilesJSON, &prof); err != nil {
			compiledProfilesData.err = err
			return
		}
		compiledProfilesData.doc = prof
		compiledProfilesData.aliasesByLower = make(map[string]compiledShellAlias, len(prof.ShellAliases))
		compiledProfilesData.aliasesByExact = make(map[string]harnessShellAlias, len(prof.ShellAliases))
		for _, alias := range prof.ShellAliases {
			compiledProfilesData.aliasesByExact[alias.Name] = alias
			rules, preds, err := buildCompiledRulesAndPreds(prof, alias.Name, alias.Inherits, alias, true)
			if err != nil {
				compiledProfilesData.compileErrs = append(compiledProfilesData.compileErrs, err)
			}
			compiledProfilesData.aliasesByLower[strings.ToLower(alias.Name)] = compiledShellAlias{
				nameExact:  alias.Name,
				inherits:   slices.Clone(alias.Inherits),
				rules:      rules,
				predicates: preds,
			}
		}
		compiledProfilesData.windowsSets = []string{"windows_shell"}
		compiledProfilesData.posixSets = []string{"posix_shell"}
		var err error
		compiledProfilesData.windowsRules, compiledProfilesData.windowsPreds, err = buildCompiledRulesAndPreds(prof, "", compiledProfilesData.windowsSets, harnessShellAlias{}, false)
		if err != nil {
			compiledProfilesData.compileErrs = append(compiledProfilesData.compileErrs, err)
		}
		compiledProfilesData.posixRules, compiledProfilesData.posixPreds, err = buildCompiledRulesAndPreds(prof, "", compiledProfilesData.posixSets, harnessShellAlias{}, false)
		if err != nil {
			compiledProfilesData.compileErrs = append(compiledProfilesData.compileErrs, err)
		}
	})
	return &compiledProfilesData
}

func getCompiledCodexSchema() *compiledCodexSchema {
	compiledSchemaOnce.Do(func() {
		var captured capturedToolSchemaDoc
		if err := json.Unmarshal(codexToolSchemaJSON, &captured); err != nil {
			compiledSchemaData.err = err
			return
		}
		compiledSchemaData.doc = captured
	})
	return &compiledSchemaData
}

func (c *compiledHarnessProfiles) lookupShell(tool string) (sets []string, rules []ArgRule, preds []adjudicator.ArgPredicate, exactName string, ok bool) {
	if c.err != nil {
		return nil, nil, nil, "", false
	}
	trimmed := strings.TrimSpace(tool)
	if trimmed == "" {
		return nil, nil, nil, "", false
	}
	if alias, found := c.aliasesByLower[strings.ToLower(trimmed)]; found {
		return alias.inherits, alias.rules, alias.predicates, alias.nameExact, true
	}
	switch shellToolSegment(trimmed) {
	case "powershell", "pwsh":
		return c.windowsSets, c.windowsRules, c.windowsPreds, "", true
	case "bash", "sh", "zsh", "fish", "ksh", "csh", "tcsh":
		return c.posixSets, c.posixRules, c.posixPreds, "", true
	default:
		return nil, nil, nil, "", false
	}
}

// ShellDangerRuleSetsFor returns the inherited danger classes for a shell-like
// tool name. It recognizes committed aliases plus namespaced dot and MCP `__`
// forms whose final segment is an unambiguous shell program.
func ShellDangerRuleSetsFor(tool string) []string {
	sets, _, _, _, ok := getCompiledHarnessProfiles().lookupShell(tool)
	if !ok || len(sets) == 0 {
		return nil
	}
	return slices.Clone(sets)
}

// ShellDangerRulesFor materializes the shared danger classes for tool as
// manifest rules. The returned rules are fresh values and can be compiled into
// a live Runtime without mutating the embedded profile data.
func ShellDangerRulesFor(tool string) ([]ArgRule, bool) {
	_, rules, _, exactName, ok := getCompiledHarnessProfiles().lookupShell(tool)
	if !ok || len(rules) == 0 {
		return nil, false
	}
	out := make([]ArgRule, len(rules))
	copy(out, rules)
	if exactName != tool {
		for i := range out {
			out[i].Tool = tool
		}
	}
	return out, true
}

func isDuplicatePredicate(existing []adjudicator.ArgPredicate, candidate adjudicator.ArgPredicate) bool {
	for _, ex := range existing {
		if strings.EqualFold(ex.Tool, candidate.Tool) && ex.Arg == candidate.Arg && ex.Kind == candidate.Kind && ex.Re != nil && candidate.Re != nil && ex.Re.String() == candidate.Re.String() {
			return true
		}
	}
	return false
}

// AttachShellDangerRules compiles and appends the inherited danger rules for a
// newly admitted shell-like tool. It returns the rule-set names attached.
func AttachShellDangerRules(rt *Runtime, tool string) []string {
	if rt == nil {
		return nil
	}
	sets, _, preds, exactName, ok := getCompiledHarnessProfiles().lookupShell(tool)
	if !ok || len(preds) == 0 {
		return nil
	}
	needToolOverride := exactName != tool
	existingLen := len(rt.Adjudicator.ArgPredicates)
	missing := 0
	for _, candidate := range preds {
		if needToolOverride {
			candidate.Tool = tool
		}
		if !isDuplicatePredicate(rt.Adjudicator.ArgPredicates[:existingLen], candidate) {
			missing++
		}
	}
	if missing > 0 {
		grown := make([]adjudicator.ArgPredicate, existingLen, existingLen+missing)
		copy(grown, rt.Adjudicator.ArgPredicates)
		for _, candidate := range preds {
			if needToolOverride {
				candidate.Tool = tool
			}
			if !isDuplicatePredicate(grown[:existingLen], candidate) {
				grown = append(grown, candidate)
			}
		}
		rt.Adjudicator.ArgPredicates = grown
	}
	return slices.Clone(sets)
}

// LintHarnessProfiles compares a guard-floor manifest against the committed
// harness-profile data source and returns one human-readable defect string per
// problem (nil/empty = clean).
func LintHarnessProfiles(floorJSON []byte) []string {
	sum := sha256.Sum256(floorJSON)
	lintHarnessCacheMu.RLock()
	cached, ok := lintHarnessCache[sum]
	lintHarnessCacheMu.RUnlock()
	if ok {
		if len(cached) == 0 {
			return nil
		}
		return slices.Clone(cached)
	}
	problems := lintHarnessProfilesInputs(floorJSON, harnessProfilesJSON, codexToolSchemaJSON)
	lintHarnessCacheMu.Lock()
	if len(lintHarnessCache) < 256 {
		if len(problems) == 0 {
			lintHarnessCache[sum] = nil
		} else {
			lintHarnessCache[sum] = slices.Clone(problems)
		}
	}
	lintHarnessCacheMu.Unlock()
	return problems
}

// lintHarnessProfilesDoc is the pure, testable core: both inputs are parameters
// so the witness tests can drive it with synthetic floors/profiles without
// touching the committed artifacts.
func lintHarnessProfilesDoc(floorJSON, profilesJSON []byte) []string {
	return lintHarnessProfilesInputs(floorJSON, profilesJSON, nil)
}

func isSameEmbeddedSlice(a, b []byte) bool {
	return len(a) == len(b) && len(a) > 0 && &a[0] == &b[0]
}

func lintHarnessProfilesInputs(floorJSON, profilesJSON, schemaJSON []byte) []string {
	var floor Manifest
	var prof harnessProfilesDoc
	var captured capturedToolSchemaDoc
	if err := json.Unmarshal(floorJSON, &floor); err != nil {
		return []string{fmt.Sprintf("guard floor is not valid JSON: %v", err)}
	}
	if isSameEmbeddedSlice(profilesJSON, harnessProfilesJSON) {
		c := getCompiledHarnessProfiles()
		if c.err != nil {
			return []string{fmt.Sprintf("harness profiles are not valid JSON: %v", c.err)}
		}
		prof = c.doc
	} else if err := json.Unmarshal(profilesJSON, &prof); err != nil {
		return []string{fmt.Sprintf("harness profiles are not valid JSON: %v", err)}
	}
	if len(schemaJSON) != 0 {
		if isSameEmbeddedSlice(schemaJSON, codexToolSchemaJSON) {
			s := getCompiledCodexSchema()
			if s.err != nil {
				return []string{fmt.Sprintf("captured Codex tool schema is not valid JSON: %v", s.err)}
			}
			captured = s.doc
		} else if err := json.Unmarshal(schemaJSON, &captured); err != nil {
			return []string{fmt.Sprintf("captured Codex tool schema is not valid JSON: %v", err)}
		}
	}

	var problems []string
	allowSet := make(map[string]bool, len(floor.Allow))
	for _, a := range floor.Allow {
		allowSet[a] = true
	}
	// Arg rules are indexed by lowercase tool name and exact argument key. The
	// adjudicator folds tool names but argument keys are schema-defined, so the
	// lint must preserve that same identity or cmd/command drift stays hidden.
	rulesByToolArg := map[string]map[string]map[string]bool{}
	for _, r := range floor.ArgRules {
		if r.DenyRegex == "" {
			continue
		}
		tool := strings.ToLower(r.Tool)
		if rulesByToolArg[tool] == nil {
			rulesByToolArg[tool] = map[string]map[string]bool{}
		}
		if rulesByToolArg[tool][r.Arg] == nil {
			rulesByToolArg[tool][r.Arg] = map[string]bool{}
		}
		rulesByToolArg[tool][r.Arg][normalizeDangerRegex(r.DenyRegex)] = true
	}

	allowed := func(tool string) bool {
		if allowSet[tool] {
			return true
		}
		for _, p := range floor.AllowPrefix {
			if strings.HasPrefix(tool, p) {
				return true
			}
		}
		return false
	}

	// (1) every declared shell alias carries its inherited danger-rule set.
	for _, a := range prof.ShellAliases {
		if !allowed(a.Name) {
			problems = append(problems, fmt.Sprintf(
				"shell alias %q is declared in the harness profiles but is NOT on the guard floor allow list", a.Name))
			continue
		}
		for _, setName := range a.Inherits {
			rs, ok := prof.ShellRuleSets[setName]
			if !ok {
				problems = append(problems, fmt.Sprintf(
					"shell alias %q inherits unknown rule set %q", a.Name, setName))
				continue
			}
			arg := shellRuleArg(a, rs)
			actual := rulesByToolArg[strings.ToLower(a.Name)][arg]
			for _, rule := range rs.Rules {
				if rule.DenyRegex != "" {
					pat := normalizeDangerRegex(rule.DenyRegex)
					if !actual[pat] {
						problems = append(problems, fmt.Sprintf(
							"shell alias %q argument %q is missing inherited dangerous-command deny rule: %s", a.Name, arg, pat))
					}
				}
			}
		}
	}

	// (2) every first-class harness's required tools are covered by the floor;
	//     also collect the declared-name set for the heuristic backstop below.
	declared := make(map[string]bool)
	for _, a := range prof.ShellAliases {
		declared[a.Name] = true
	}
	for _, h := range prof.Harnesses {
		for _, tool := range h.RequiredTools {
			declared[tool] = true
			if !allowed(tool) {
				problems = append(problems, fmt.Sprintf(
					"harness %q required tool %q is not on the guard floor (would DEFAULT_DENY on first call)", h.Name, tool))
			}
		}
	}

	// (3) backstop: an allow-listed, undeclared tool whose name IS a shell
	//     program must carry danger rules — catches a new shell alias added to
	//     the allow list without classification or inherited rules.
	for _, tool := range floor.Allow {
		if declared[tool] || !looksShellLike(tool) {
			continue
		}
		if len(rulesByToolArg[strings.ToLower(tool)]) == 0 {
			problems = append(problems, fmt.Sprintf(
				"allow-listed tool %q is a shell-program name but carries no dangerous-command deny rules; classify it in the harness profiles and add the inherited rule set", tool))
		}
	}

	if len(schemaJSON) != 0 {
		problems = append(problems, lintCapturedToolSchema(captured, prof, allowed)...)
	}

	return problems
}

func lintCapturedToolSchema(captured capturedToolSchemaDoc, prof harnessProfilesDoc, allowed func(string) bool) []string {
	var problems []string
	if captured.Schema == "" || captured.Provenance.Product == "" || captured.Provenance.Version == "" || captured.Provenance.CapturedOn == "" || !captured.Provenance.Sanitized {
		problems = append(problems, "captured Codex tool schema is missing sanitized capture provenance")
	}

	aliases := make(map[string]harnessShellAlias, len(prof.ShellAliases))
	for _, alias := range prof.ShellAliases {
		aliases[alias.Name] = alias
	}
	codexRequired := map[string]bool{}
	for _, harness := range prof.Harnesses {
		if harness.Name != "codex" {
			continue
		}
		for _, tool := range harness.RequiredTools {
			codexRequired[tool] = true
		}
	}

	capturedByName := make(map[string]capturedShellExecutor, len(captured.ShellExecutors))
	for _, executor := range captured.ShellExecutors {
		if _, duplicate := capturedByName[executor.Name]; duplicate {
			problems = append(problems, fmt.Sprintf("captured Codex tool schema repeats shell executor %q", executor.Name))
			continue
		}
		capturedByName[executor.Name] = executor
		alias, ok := aliases[executor.Name]
		if !ok {
			problems = append(problems, fmt.Sprintf("captured Codex shell executor %q is not declared as a shell alias", executor.Name))
			continue
		}
		if !allowed(executor.Name) {
			problems = append(problems, fmt.Sprintf("captured Codex shell executor %q is not on the guard floor", executor.Name))
		}
		if executor.CommandArg == "" {
			problems = append(problems, fmt.Sprintf("captured Codex shell executor %q has no command-bearing argument", executor.Name))
		} else {
			if _, ok := executor.InputSchema.Properties[executor.CommandArg]; !ok {
				problems = append(problems, fmt.Sprintf("captured Codex shell executor %q command argument %q is absent from its input schema", executor.Name, executor.CommandArg))
			}
			if !stringSliceContains(executor.InputSchema.Required, executor.CommandArg) {
				problems = append(problems, fmt.Sprintf("captured Codex shell executor %q command argument %q is not required by its input schema", executor.Name, executor.CommandArg))
			}
		}
		for _, class := range executor.RequiredDangerClasses {
			set, exists := prof.ShellRuleSets[class]
			if !exists {
				problems = append(problems, fmt.Sprintf("captured Codex shell executor %q requires unknown danger class %q", executor.Name, class))
				continue
			}
			if !stringSliceContains(alias.Inherits, class) {
				problems = append(problems, fmt.Sprintf("captured Codex shell executor %q is missing required danger class %q", executor.Name, class))
			}
			if got := shellRuleArg(alias, set); executor.CommandArg != "" && got != executor.CommandArg {
				problems = append(problems, fmt.Sprintf("captured Codex shell executor %q command argument is %q but danger class %q binds %q", executor.Name, executor.CommandArg, class, got))
			}
		}
	}

	for tool := range codexRequired {
		if _, shellAlias := aliases[tool]; shellAlias {
			if _, captured := capturedByName[tool]; !captured {
				problems = append(problems, fmt.Sprintf("Codex shell alias %q is missing from the captured tool schema", tool))
			}
		}
	}

	for _, hostTool := range captured.HostTools {
		if hostTool.Classification != "host_plumbing" {
			problems = append(problems, fmt.Sprintf("harness %q (version %s): tool %q is unclassified (%q); review required",
				captured.Provenance.Product, captured.Provenance.Version, hostTool.Name, hostTool.Classification))
			continue
		}
		if !allowed(hostTool.Name) {
			problems = append(problems, fmt.Sprintf("harness %q (version %s): missing required host plumbing tool %q; remediation: admit it in cmd/fak/guard-default-policy.json and harness-profiles.json",
				captured.Provenance.Product, captured.Provenance.Version, hostTool.Name))
		}
		if !codexRequired[hostTool.Name] {
			problems = append(problems, fmt.Sprintf("harness %q (version %s): tool %q is classified as required host plumbing but missing from harness-profiles.json; remediation: add to required_tools",
				captured.Provenance.Product, captured.Provenance.Version, hostTool.Name))
		}
	}
	return problems
}

func stringSliceContains(values []string, want string) bool {
	for _, value := range values {
		if value == want {
			return true
		}
	}
	return false
}
