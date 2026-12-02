package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/claudeprofile"
)

// permFixture is a hermetic operator environment: a temp CLAUDE_CONFIG_DIR for the operator, a
// temp seat dir for the isolated child, no managed settings. Nothing here reads ~/.claude or
// starts claude.
type permFixture struct {
	operatorDir string
	childDir    string
	projectDir  string
	env         map[string]string
	stderr      *bytes.Buffer
}

func newPermFixture(t *testing.T) *permFixture {
	t.Helper()
	root := t.TempDir()
	f := &permFixture{
		operatorDir: filepath.Join(root, "operator"),
		childDir:    filepath.Join(root, "seat"),
		projectDir:  filepath.Join(root, "project"),
		env:         map[string]string{},
		stderr:      &bytes.Buffer{},
	}
	for _, d := range []string{f.operatorDir, f.childDir, f.projectDir} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	f.env["CLAUDE_CONFIG_DIR"] = f.operatorDir
	f.env["HOME"] = root
	f.env["USERPROFILE"] = root
	return f
}

func (f *permFixture) writeOperator(t *testing.T, body string) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(f.operatorDir, "settings.json"), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
}

func (f *permFixture) getenv(k string) string { return f.env[k] }

func (f *permFixture) opts(childDir string) accountsPermOptions {
	return accountsPermOptions{
		projectDir: f.projectDir,
		childDir:   childDir,
		getenv:     f.getenv,
		managed:    []string{},
		stderr:     f.stderr,
	}
}

// claudeArgv builds the argv a launch with this plan would start, through the same builder the
// real launch uses, so the assertions read the exact flags Claude receives.
func claudeArgv(t *testing.T, plan *claudeprofile.Plan, ultracode bool, passthrough []string) []string {
	t.Helper()
	return buildLaunchArgv("/usr/local/bin/fak", launchOpts{
		command:         "claude",
		useGuard:        true,
		skipPermissions: false,
		ultracode:       ultracode,
		permission:      plan,
		passthrough:     passthrough,
	})
}

func permHasArg(argv []string, want string) bool { return slices.Contains(argv, want) }

// settingsArgJSON returns the JSON value that follows the single --settings flag, or "" when
// the argv carries none.
func settingsArgJSON(t *testing.T, argv []string) string {
	t.Helper()
	n := 0
	var val string
	for i, a := range argv {
		if a == "--settings" && i+1 < len(argv) {
			n++
			val = argv[i+1]
		}
	}
	if n > 1 {
		t.Fatalf("argv carries %d --settings flags; Claude Code reads only one: %v", n, argv)
	}
	return val
}

// TestAccountsLaunchDefaultGuardedClaudeDoesNotBypass is the headline regression: a plain
// `fak accounts launch` (no flag, no env, no operator default) must not hand Claude
// --dangerously-skip-permissions. The default is the worker profile, acceptEdits.
func TestAccountsLaunchDefaultGuardedClaudeDoesNotBypass(t *testing.T) {
	f := newPermFixture(t)
	p := launchParams{command: "claude", useGuard: true, skipPerms: true}
	plan, rest, err := resolveAccountsLaunchPermissions("claude", p, f.opts(f.childDir))
	if err != nil {
		t.Fatalf("default launch refused: %v\nstderr:\n%s", err, f.stderr)
	}
	if plan == nil || plan.Bypass() {
		t.Fatalf("default guarded claude resolved to bypass: plan=%v", plan)
	}
	if len(rest) != 0 {
		t.Fatalf("passthrough changed with no passthrough: %v", rest)
	}
	argv := claudeArgv(t, plan, false, rest)
	if permHasArg(argv, "--dangerously-skip-permissions") {
		t.Fatalf("default launch still passes the bypass flag: %v", argv)
	}
	if !permHasArg(argv, "--permission-mode") || !permHasArg(argv, "acceptEdits") {
		t.Fatalf("default launch lacks the worker permission mode: %v", argv)
	}
	if !strings.Contains(f.stderr.String(), "fak accounts launch:") {
		t.Fatalf("report not written to the launcher stderr:\n%s", f.stderr)
	}
}

// TestAccountsLaunchExplicitSkipPermissionsIsLoggedBypass: an operator who passes
// --skip-permissions explicitly gets bypass, and the report names the flag that opted in.
func TestAccountsLaunchExplicitSkipPermissionsIsLoggedBypass(t *testing.T) {
	f := newPermFixture(t)
	p := launchParams{command: "claude", useGuard: true, skipPerms: true, skipPermsExplicit: true}
	plan, rest, err := resolveAccountsLaunchPermissions("claude", p, f.opts(f.childDir))
	if err != nil {
		t.Fatalf("explicit bypass refused: %v", err)
	}
	if !plan.Bypass() {
		t.Fatalf("explicit --skip-permissions did not select bypass: %s", plan.Report())
	}
	argv := claudeArgv(t, plan, false, rest)
	if !permHasArg(argv, "--permission-mode") || !permHasArg(argv, "bypassPermissions") {
		t.Fatalf("bypass not expressed as the permission mode: %v", argv)
	}
	if !strings.Contains(f.stderr.String(), "flag --dangerously-skip-permissions") {
		t.Fatalf("bypass opt-in not logged with its reason:\n%s", f.stderr)
	}
}

// TestAccountsLaunchExplicitSkipPermissionsFalseKeepsNativePrompts: =false keeps Claude's own
// prompts (inherit), never a worker or bypass mode.
func TestAccountsLaunchExplicitSkipPermissionsFalseKeepsNativePrompts(t *testing.T) {
	f := newPermFixture(t)
	p := launchParams{command: "claude", useGuard: true, skipPerms: false, skipPermsExplicit: true}
	plan, rest, err := resolveAccountsLaunchPermissions("claude", p, f.opts(f.childDir))
	if err != nil {
		t.Fatalf("=false refused: %v", err)
	}
	if plan.Bypass() {
		t.Fatalf("=false resolved to bypass")
	}
	if argv := claudeArgv(t, plan, false, rest); permHasArg(argv, "--permission-mode") {
		t.Fatalf("=false emitted a permission mode; native prompts need none: %v", argv)
	}
}

// TestAccountsLaunchDirectLaunchKeepsNativePrompts: --guard=false with no explicit flag keeps the
// historical direct-launch posture (native prompts), not the worker profile.
func TestAccountsLaunchDirectLaunchKeepsNativePrompts(t *testing.T) {
	f := newPermFixture(t)
	p := launchParams{command: "claude", useGuard: false, skipPerms: false}
	plan, rest, err := resolveAccountsLaunchPermissions("claude", p, f.opts(f.childDir))
	if err != nil {
		t.Fatalf("direct launch refused: %v", err)
	}
	if plan.Bypass() {
		t.Fatalf("direct launch resolved to bypass")
	}
	if argv := claudeArgv(t, plan, false, rest); permHasArg(argv, "--permission-mode") {
		t.Fatalf("direct launch emitted a permission mode: %v", argv)
	}
}

// TestAccountsLaunchEnvBypassNeedsReason: FAK_CLAUDE_PERMISSION_PROFILE=bypass without a reason
// fails closed before any child starts; with a reason it is the logged opt-in.
func TestAccountsLaunchEnvBypassNeedsReason(t *testing.T) {
	f := newPermFixture(t)
	f.env[claudeprofile.EnvProfile] = claudeprofile.ProfileBypass
	p := launchParams{command: "claude", useGuard: true, skipPerms: true}
	if _, _, err := resolveAccountsLaunchPermissions("claude", p, f.opts(f.childDir)); err == nil {
		t.Fatalf("bypass without FAK_CLAUDE_BYPASS_REASON was accepted")
	}

	f.stderr.Reset()
	f.env[claudeprofile.EnvBypassReason] = "nightly eval seat"
	plan, _, err := resolveAccountsLaunchPermissions("claude", p, f.opts(f.childDir))
	if err != nil || !plan.Bypass() {
		t.Fatalf("bypass with reason: err=%v bypass=%v", err, plan != nil && plan.Bypass())
	}
	if !strings.Contains(f.stderr.String(), "nightly eval seat") {
		t.Fatalf("bypass reason not logged:\n%s", f.stderr)
	}
}

// TestAccountsLaunchUnknownProfileFailsClosed: a typo in the profile name is an error, not a
// silent fall back to a looser default.
func TestAccountsLaunchUnknownProfileFailsClosed(t *testing.T) {
	f := newPermFixture(t)
	f.env[claudeprofile.EnvProfile] = "wroker"
	p := launchParams{command: "claude", useGuard: true}
	if _, _, err := resolveAccountsLaunchPermissions("claude", p, f.opts(f.childDir)); err == nil {
		t.Fatalf("unknown profile name was accepted")
	}
}

// TestAccountsLaunchOperatorDefaultBypassAppliesToIsolatedSeatAsLoggedOptIn: the operator's own
// defaultMode=bypassPermissions is the logged opt-in and applies to an isolated seat too, since the
// seat is the operator's own account. Only the operator's deny rules are carried into the seat;
// the operator's allow list and defaultMode are never written into the child's settings.
func TestAccountsLaunchOperatorDefaultBypassAppliesToIsolatedSeatAsLoggedOptIn(t *testing.T) {
	f := newPermFixture(t)
	f.writeOperator(t, `{"permissions":{"defaultMode":"bypassPermissions","allow":["Bash(git status)"],"deny":["Bash(rm -rf:*)"]}}`)
	p := launchParams{command: "claude", useGuard: true, skipPerms: true}
	plan, rest, err := resolveAccountsLaunchPermissions("claude", p, f.opts(f.childDir))
	if err != nil {
		t.Fatalf("isolated seat refused: %v", err)
	}
	if !plan.Bypass() || plan.Mode != claudeprofile.ModeBypass {
		t.Fatalf("operator defaultMode=bypassPermissions not applied as the logged opt-in: %s", plan.Report())
	}
	logged := f.stderr.String()
	if !strings.Contains(logged, "operator user settings defaultMode=bypassPermissions") ||
		!strings.Contains(logged, filepath.Join(f.operatorDir, "settings.json")) {
		t.Fatalf("operator bypass opt-in not logged with its path:\n%s", logged)
	}
	argv := claudeArgv(t, plan, false, rest)
	if !strings.Contains(strings.Join(argv, " "), "--permission-mode bypassPermissions") {
		t.Fatalf("isolated seat argv lacks the logged bypass mode: %v", argv)
	}
	raw := settingsArgJSON(t, argv)
	if raw == "" {
		t.Fatalf("operator deny not carried into an isolated child: %v", argv)
	}
	var got struct {
		Permissions map[string]any `json:"permissions"`
	}
	if err := json.Unmarshal([]byte(raw), &got); err != nil {
		t.Fatalf("--settings is not JSON: %v", err)
	}
	deny, _ := got.Permissions["deny"].([]any)
	if !slices.Contains(anyStrings(deny), "Bash(rm -rf:*)") {
		t.Fatalf("operator deny missing from --settings: %s", raw)
	}
	// The allow list must be exactly the profile's own built-in allow, never the operator's.
	allow := anyStrings(permAnySlice(got.Permissions["allow"]))
	if !slices.Equal(allow, claudeprofile.Worker().Allow) || slices.Contains(allow, "Bash(git status)") {
		t.Fatalf("allow list is not the profile's own: got %v (settings %s)", allow, raw)
	}
}

// TestAccountsLaunchMalformedOperatorSettingsFailsClosed: an isolated launch must not proceed
// when the operator's file that carries its deny rules cannot be read.
func TestAccountsLaunchMalformedOperatorSettingsFailsClosed(t *testing.T) {
	f := newPermFixture(t)
	f.writeOperator(t, `{"permissions": `)
	p := launchParams{command: "claude", useGuard: true}
	if _, _, err := resolveAccountsLaunchPermissions("claude", p, f.opts(f.childDir)); err == nil {
		t.Fatalf("malformed operator settings did not fail the isolated launch")
	}
}

// TestAccountsLaunchPassthroughPermissionModeIsExplicitAndConflictChecked: a passthrough
// --permission-mode is stripped from the forwarded args and must agree with the resolved mode.
func TestAccountsLaunchPassthroughPermissionModeIsExplicitAndConflictChecked(t *testing.T) {
	f := newPermFixture(t)
	p := launchParams{command: "claude", useGuard: true, passthrough: []string{"--permission-mode", "acceptEdits", "--resume", "abc"}}
	plan, rest, err := resolveAccountsLaunchPermissions("claude", p, f.opts(f.childDir))
	if err != nil {
		t.Fatalf("matching passthrough mode refused: %v", err)
	}
	if plan.Bypass() {
		t.Fatalf("passthrough acceptEdits resolved to bypass")
	}
	if !slices.Equal(rest, []string{"--resume", "abc"}) {
		t.Fatalf("passthrough not stripped of the permission flag: %v", rest)
	}

	p.passthrough = []string{"--permission-mode", "plan"}
	if _, _, err := resolveAccountsLaunchPermissions("claude", p, f.opts(f.childDir)); err == nil {
		t.Fatalf("conflicting passthrough --permission-mode plan was accepted")
	}
}

// TestAccountsLaunchPassthroughBypassFlagIsExplicitOptIn: a passthrough --dangerously-skip-permissions
// is itself the operator's opt-in, logged with the flag name.
func TestAccountsLaunchPassthroughBypassFlagIsExplicitOptIn(t *testing.T) {
	f := newPermFixture(t)
	p := launchParams{command: "claude", useGuard: true, passthrough: []string{"--dangerously-skip-permissions"}}
	plan, rest, err := resolveAccountsLaunchPermissions("claude", p, f.opts(f.childDir))
	if err != nil || !plan.Bypass() {
		t.Fatalf("passthrough bypass flag: err=%v bypass=%v", err, plan != nil && plan.Bypass())
	}
	if len(rest) != 0 {
		t.Fatalf("bypass flag was forwarded twice: %v", rest)
	}
	if !strings.Contains(f.stderr.String(), "flag --dangerously-skip-permissions") {
		t.Fatalf("passthrough opt-in not logged:\n%s", f.stderr)
	}
}

// TestAccountsLaunchCodexIsUntouched: Codex keeps its own argv path; no Claude permission plan is
// built and the passthrough is forwarded as given.
func TestAccountsLaunchCodexIsUntouched(t *testing.T) {
	f := newPermFixture(t)
	p := launchParams{command: "codex", useGuard: true, passthrough: []string{"--permission-mode", "x"}}
	plan, rest, err := resolveAccountsLaunchPermissions("codex", p, f.opts(f.childDir))
	if err != nil || plan != nil {
		t.Fatalf("codex produced a claude plan: plan=%v err=%v", plan, err)
	}
	if !slices.Equal(rest, p.passthrough) {
		t.Fatalf("codex passthrough changed: %v", rest)
	}
}

// TestBuildLaunchArgvMergesUltracodeIntoPermissionSettings: Claude reads one --settings flag, so
// ultracode and the carried permissions must merge into a single JSON object.
func TestBuildLaunchArgvMergesUltracodeIntoPermissionSettings(t *testing.T) {
	f := newPermFixture(t)
	f.writeOperator(t, `{"permissions":{"deny":["Bash(rm -rf:*)"]}}`)
	p := launchParams{command: "claude", useGuard: true}
	plan, rest, err := resolveAccountsLaunchPermissions("claude", p, f.opts(f.childDir))
	if err != nil {
		t.Fatal(err)
	}
	argv := claudeArgv(t, plan, true, rest)
	raw := settingsArgJSON(t, argv)
	var got map[string]any
	if err := json.Unmarshal([]byte(raw), &got); err != nil {
		t.Fatalf("merged --settings is not JSON: %v (%q)", err, raw)
	}
	if got["ultracode"] != true {
		t.Fatalf("ultracode lost when merging --settings: %s", raw)
	}
	if _, ok := got["permissions"].(map[string]any); !ok {
		t.Fatalf("permissions lost when merging --settings: %s", raw)
	}
}

func permAnySlice(v any) []any {
	s, _ := v.([]any)
	return s
}

func anyStrings(in []any) []string {
	out := make([]string, 0, len(in))
	for _, v := range in {
		if s, ok := v.(string); ok {
			out = append(out, s)
		}
	}
	return out
}
