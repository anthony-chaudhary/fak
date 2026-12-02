package claudeprofile

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func hasFinding(pl Plan, sev Severity, code string) bool {
	for _, f := range pl.Findings {
		if f.Severity == sev && f.Code == code {
			return true
		}
	}
	return false
}

func operatorLayer() Layer {
	return Layer{
		Source:      SourceUser,
		Allow:       []string{"Bash(*)", "WebFetch"},
		Deny:        []string{"NotebookEdit", "AskUserQuestion"},
		DefaultMode: ModeBypass,
	}
}

// fak-test:runtime fast est=10ms
func TestExcludedUserLayerCarriesDenyAndAskButNeverAllowOrMode(t *testing.T) {
	t.Parallel()
	user := operatorLayer()
	user.Ask = []string{"WebSearch"}
	user.Excluded = true
	pl := ResolveLayers(EvalAgent(), []Layer{user})
	if err := pl.Err(); err != nil {
		t.Fatalf("eval-agent preflight = %v", err)
	}
	if got := strings.Join(pl.Args(), " "); got != "--permission-mode dontAsk --setting-sources " {
		t.Fatalf("args = %q", got)
	}
	if pl.Mode != ModeDontAsk {
		t.Fatalf("mode = %s; the operator's bypass default must not reach an excluded-layer profile", pl.Mode)
	}
	perms := pl.Permissions()
	if deny, _ := perms["deny"].([]string); !slices.Equal(deny, []string{"NotebookEdit", "AskUserQuestion"}) {
		t.Fatalf("carried deny = %v", deny)
	}
	if ask, _ := perms["ask"].([]string); !slices.Equal(ask, []string{"WebSearch"}) {
		t.Fatalf("carried ask = %v", ask)
	}
	if allow, _ := perms["allow"].([]string); slices.Contains(allow, "Bash(*)") || slices.Contains(allow, "WebFetch") {
		t.Fatalf("excluded allow rules were carried (widening): %v", allow)
	}
	if pl.Allowed("WebFetch") || pl.Allowed("NotebookEdit") || !pl.Allowed("Workflow") {
		t.Fatalf("Allowed: WebFetch=%v NotebookEdit=%v Workflow=%v", pl.Allowed("WebFetch"), pl.Allowed("NotebookEdit"), pl.Allowed("Workflow"))
	}
	if !hasFinding(pl, Info, "carried") {
		t.Fatalf("carried rules not reported: %+v", pl.Findings)
	}
	if b := pl.Banner(); !strings.Contains(b, "profile=eval-agent mode=dontAsk sources=none") || !strings.Contains(b, "carried=2/1") || !strings.Contains(b, "preflight=ok") {
		t.Fatalf("banner = %q", b)
	}
}

// fak-test:runtime fast est=5ms
func TestCLIArgsCarriesInlineSettingsJSON(t *testing.T) {
	t.Parallel()
	user := operatorLayer()
	user.Excluded = true
	args := ResolveLayers(EvalAgent(), []Layer{user}).CLIArgs()
	idx := slices.Index(args, "--settings")
	if idx < 0 || idx+1 >= len(args) {
		t.Fatalf("no --settings flag in %v", args)
	}
	var doc struct {
		Permissions map[string][]string `json:"permissions"`
	}
	if err := json.Unmarshal([]byte(args[idx+1]), &doc); err != nil {
		t.Fatalf("settings JSON: %v", err)
	}
	if !slices.Contains(doc.Permissions["deny"], "NotebookEdit") || slices.Contains(doc.Permissions["allow"], "WebFetch") {
		t.Fatalf("settings permissions = %v", doc.Permissions)
	}
	if got := ResolveLayers(Interactive(), nil).CLIArgs(); len(got) != 0 {
		t.Fatalf("interactive with no rules rendered args %v", got)
	}
}

// fak-test:runtime fast est=5ms
func TestPreflightFlagsDontAskWithoutWorkflowAllow(t *testing.T) {
	t.Parallel()
	p := EvalAgent()
	p.Allow = slices.DeleteFunc(p.Allow, func(r string) bool { return r == "Workflow" })
	pl := ResolveLayers(p, nil)
	if !hasFinding(pl, Error, "required_auto_denied") || pl.Err() == nil {
		t.Fatalf("dontAsk without Workflow allow passed preflight: %+v", pl.Findings)
	}
	if pl.Allowed("Workflow") {
		t.Fatal("Workflow reported allowed under dontAsk without an allow rule")
	}
	if !strings.Contains(pl.Err().Error(), "Workflow") {
		t.Fatalf("error does not name the tool: %v", pl.Err())
	}
}

// fak-test:runtime fast est=5ms
func TestPreflightReportsRequiredToolDeniedOrAskedUnderDontAsk(t *testing.T) {
	t.Parallel()
	denied := ResolveLayers(EvalAgent(), []Layer{{Source: SourceManaged, Deny: []string{"Workflow"}}})
	if !hasFinding(denied, Error, "required_denied") || denied.Allowed("Workflow") {
		t.Fatalf("managed Workflow deny not reported: %+v", denied.Findings)
	}
	asked := ResolveLayers(EvalAgent(), []Layer{{Source: SourceProject, Ask: []string{"Agent"}}})
	if !hasFinding(asked, Error, "required_auto_denied") || asked.Allowed("Agent") {
		t.Fatalf("ask under dontAsk not reported: %+v", asked.Findings)
	}
	worker := ResolveLayers(Worker(), []Layer{{Source: SourceUser, Ask: []string{"Agent"}}})
	if hasFinding(worker, Error, "required_auto_denied") {
		t.Fatalf("ask outside dontAsk flagged as auto-denied: %+v", worker.Findings)
	}
}

// fak-test:runtime fast est=5ms
func TestBypassNeedsOptInAndHonorsPolicyDisable(t *testing.T) {
	t.Parallel()
	raw := Worker()
	raw.Mode = ModeBypass
	if pl := ResolveLayers(raw, nil); !hasFinding(pl, Error, "bypass_without_opt_in") {
		t.Fatalf("bypass without opt-in passed: %+v", pl.Findings)
	}
	opted := ResolveLayers(Worker().WithBypass("operator --bypass for headless fleet"), nil)
	if opted.Err() != nil || !hasFinding(opted, Warn, "bypass_opt_in") || !opted.Allowed("WebFetch") || !opted.Bypass() {
		t.Fatalf("opted bypass findings = %+v", opted.Findings)
	}
	if !strings.Contains(opted.Report(), "operator --bypass for headless fleet") {
		t.Fatalf("opt-in reason not printed: %s", opted.Report())
	}
	// A layer dropped by --setting-sources still bans bypass.
	banned := ResolveLayers(EvalAgent().WithBypass("probe"), []Layer{{Source: SourceUser, DisableBypass: true, Excluded: true}})
	if !hasFinding(banned, Error, "bypass_disabled_by_policy") || banned.Err() == nil {
		t.Fatalf("excluded layer's bypass ban dropped: %+v", banned.Findings)
	}
	// Bypass inherited from the operator's own settings is not a widening here.
	inherited := ResolveLayers(Interactive(), []Layer{operatorLayer()})
	if inherited.Mode != ModeBypass || inherited.Err() != nil {
		t.Fatalf("inherited user bypass refused: mode %s err %v", inherited.Mode, inherited.Err())
	}
}

// fak-test:runtime fast est=5ms
func TestAllowedIsFalseForPromptingAndDeniedTools(t *testing.T) {
	t.Parallel()
	w := ResolveLayers(Worker(), []Layer{{Source: SourceUser, Ask: []string{"Workflow"}}})
	if w.Allowed("Workflow") || w.Allowed("WebFetch") || !w.Allowed("Agent") {
		t.Fatalf("worker Allowed: Workflow(ask)=%v WebFetch(unlisted)=%v Agent=%v", w.Allowed("Workflow"), w.Allowed("WebFetch"), w.Allowed("Agent"))
	}
	// Deny beats the profile's own bare allow.
	d := ResolveLayers(Worker(), []Layer{{Source: SourceProject, Deny: []string{"Glob"}}})
	if d.Allowed("Glob") || !d.Allowed("Agent") {
		t.Fatalf("deny did not beat profile allow: Glob=%v Agent=%v", d.Allowed("Glob"), d.Allowed("Agent"))
	}
	if perms := ResolveLayers(Interactive(), nil).Permissions(); len(perms) != 0 {
		t.Fatalf("interactive renders permissions %v, want none", perms)
	}
}

// fak-test:runtime fast est=5ms
func TestInteractiveInheritsModeAndWorkerSeesNarrowing(t *testing.T) {
	t.Parallel()
	in := ResolveLayers(Interactive(), []Layer{operatorLayer(), {Source: SourceLocal, DefaultMode: ModePlan}})
	if in.Mode != ModePlan || in.ModeFrom != SourceLocal || len(in.Args()) != 0 {
		t.Fatalf("interactive mode = %s from %s args %v", in.Mode, in.ModeFrom, in.Args())
	}
	if !hasFinding(in, Info, "mode_inherited") || !strings.Contains(in.Banner(), "mode=plan(local)") {
		t.Fatalf("inherited mode not visible: %s", in.Report())
	}
	w := ResolveLayers(Worker(), []Layer{{Source: SourceProject, Deny: []string{"Glob", "mcp__fak-mcp"}}})
	if w.Allowed("mcp__fak-mcp__fak_kit") {
		t.Fatal("server-wide mcp deny did not cover its tool")
	}
	if !hasFinding(w, Info, "narrowed") {
		t.Fatalf("project deny over profile allow not reported: %+v", w.Findings)
	}
	if len(w.Permissions()) != 1 {
		t.Fatalf("worker keeps file layers, nothing to carry: %v", w.Permissions())
	}
}

// fak-test:runtime fast est=20ms
func TestResolveLoadsLayersAndFailsClosedOnMalformedSettings(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	user := filepath.Join(root, "user")
	project := filepath.Join(root, "proj")
	if err := os.MkdirAll(user, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(project, ".claude"), 0o755); err != nil {
		t.Fatal(err)
	}
	raw, _ := json.Marshal(map[string]any{"permissions": map[string]any{"deny": []string{"WebSearch"}, "defaultMode": "bypassPermissions"}})
	if err := os.WriteFile(filepath.Join(user, "settings.json"), raw, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(project, ".claude", "settings.local.json"), []byte("{not json"), 0o644); err != nil {
		t.Fatal(err)
	}
	pl := Resolve(EvalAgent(), Env{UserDir: user, ProjectDir: project, ManagedPaths: []string{filepath.Join(root, "absent.json")}})
	if !hasFinding(pl, Error, "policy_unreadable") || pl.Err() == nil {
		t.Fatalf("malformed local settings did not fail closed: %+v", pl.Findings)
	}
	if deny, _ := pl.Permissions()["deny"].([]string); !slices.Equal(deny, []string{"WebSearch"}) {
		t.Fatalf("user deny not carried from disk: %v", pl.Permissions())
	}
	if len(pl.Layers) != 1 || pl.Layers[0].Source != SourceUser {
		t.Fatalf("layers = %+v", pl.Layers)
	}
}

// fak-test:runtime fast est=1ms
func TestDefaultUserDirAndLookupReturnCopies(t *testing.T) {
	t.Parallel()
	if got := defaultUserDir("/cfg", "/home/u"); got != "/cfg" {
		t.Fatalf("CLAUDE_CONFIG_DIR ignored: %q", got)
	}
	if got := defaultUserDir("", "/home/u"); got != filepath.Join("/home/u", ".claude") {
		t.Fatalf("home fallback = %q", got)
	}
	if got := defaultUserDir("", ""); got != "" {
		t.Fatalf("no home and no config dir = %q, want empty", got)
	}
	a, ok := Lookup("eval-agent")
	if !ok {
		t.Fatal("eval-agent not found")
	}
	a.Allow[0] = "mutated"
	if b, _ := Lookup("eval-agent"); b.Allow[0] != "Workflow" {
		t.Fatal("profiles share backing arrays")
	}
	if _, ok := Lookup("bypass"); ok {
		t.Fatal("bypass resolved as a named profile")
	}
}

// fak-test:runtime fast est=1ms
func TestEvalAgentAllowsMonitorWait(t *testing.T) {
	t.Parallel()
	if !slices.Contains(EvalAgent().Allow, "Monitor") {
		t.Fatal("eval-agent must allow Monitor: under dontAsk a parent with a background Workflow has no other permitted wait")
	}
}
