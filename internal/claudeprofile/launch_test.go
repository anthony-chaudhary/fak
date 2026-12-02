package claudeprofile

import (
	"bytes"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// launchFixture is a hermetic operator environment: a fake home with an
// optional settings.json, and a Getenv that sees only what the test sets.
type launchFixture struct {
	home    string
	project string
	userCfg string
	env     map[string]string
	managed []string
}

func newFixture(t *testing.T) *launchFixture {
	t.Helper()
	root := t.TempDir()
	home := filepath.Join(root, "home")
	project := filepath.Join(root, "project")
	if err := os.MkdirAll(filepath.Join(home, ".claude"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(project, ".claude"), 0o755); err != nil {
		t.Fatal(err)
	}
	return &launchFixture{
		home:    home,
		project: project,
		userCfg: filepath.Join(home, ".claude"),
		env:     map[string]string{"HOME": home, "USERPROFILE": home},
		// An absent managed path, so the host's real managed settings never leak in.
		managed: []string{filepath.Join(root, "managed-settings.json")},
	}
}

func (f *launchFixture) writeUser(t *testing.T, body string) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(f.userCfg, "settings.json"), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
}

func (f *launchFixture) getenv(k string) string { return f.env[k] }

func (f *launchFixture) opts(stderr io.Writer) LaunchOptions {
	return LaunchOptions{
		Launcher:     "fak-test",
		ProjectDir:   f.project,
		Getenv:       f.getenv,
		ManagedPaths: f.managed,
		Stderr:       stderr,
	}
}

// fak-test:runtime fast est=10ms
func TestForLaunchDefaultsToWorkerAndLogsReport(t *testing.T) {
	t.Parallel()
	f := newFixture(t)
	var log bytes.Buffer
	pl, err := ForLaunch(f.opts(&log))
	if err != nil {
		t.Fatalf("default launch refused: %v", err)
	}
	if pl.Profile.Name != "worker" || pl.Mode != ModeAcceptEdits || pl.Bypass() {
		t.Fatalf("default = %s mode %s", pl.Profile.Name, pl.Mode)
	}
	out := log.String()
	if !strings.Contains(out, "fak-test: claude permissions: profile=worker") || !strings.Contains(out, "profile_selected") {
		t.Fatalf("report not written to stderr: %q", out)
	}
}

// fak-test:runtime fast est=10ms
func TestForLaunchEnvSelectsProfileAndBypassNeedsReason(t *testing.T) {
	t.Parallel()
	f := newFixture(t)

	f.env[EnvProfile] = "eval-agent"
	pl, err := ForLaunch(f.opts(nil))
	if err != nil || pl.Mode != ModeDontAsk {
		t.Fatalf("eval-agent via env: mode %s err %v", pl.Mode, err)
	}

	f.env[EnvProfile] = ProfileBypass
	if _, err := ForLaunch(f.opts(nil)); err == nil || !strings.Contains(err.Error(), "bypass_without_opt_in") {
		t.Fatalf("bypass without reason: err %v", err)
	}

	f.env[EnvBypassReason] = "headless fleet, reviewed"
	var log bytes.Buffer
	pl, err = ForLaunch(f.opts(&log))
	if err != nil || !pl.Bypass() {
		t.Fatalf("bypass with reason: mode %s err %v", pl.Mode, err)
	}
	if !strings.Contains(log.String(), "headless fleet, reviewed") || !strings.Contains(log.String(), "bypass_opt_in") {
		t.Fatalf("bypass reason not logged: %q", log.String())
	}
}

// fak-test:runtime fast est=5ms
func TestForLaunchUnknownProfileFailsClosed(t *testing.T) {
	t.Parallel()
	f := newFixture(t)
	f.env[EnvProfile] = "yolo"
	pl, err := ForLaunch(f.opts(nil))
	if err == nil || !strings.Contains(err.Error(), "unknown_profile") {
		t.Fatalf("unknown profile: err %v", err)
	}
	if pl.Bypass() {
		t.Fatal("unknown profile fell through to bypass")
	}
}

// fak-test:runtime fast est=5ms
func TestForLaunchExplicitFlagIsBypassOptIn(t *testing.T) {
	t.Parallel()
	f := newFixture(t)
	var log bytes.Buffer
	o := f.opts(&log)
	o.ExplicitBypassFlag = "--dangerously-skip-permissions"
	pl, err := ForLaunch(o)
	if err != nil || !pl.Bypass() {
		t.Fatalf("explicit flag: mode %s err %v", pl.Mode, err)
	}
	if !strings.Contains(log.String(), "flag --dangerously-skip-permissions") {
		t.Fatalf("flag reason not logged: %q", log.String())
	}

	f.env[EnvProfile] = "eval-agent"
	o = f.opts(nil)
	o.ExplicitBypassFlag = "--dangerously-skip-permissions"
	if _, err := ForLaunch(o); err == nil || !strings.Contains(err.Error(), "explicit_flag_conflict") {
		t.Fatalf("explicit bypass against a named non-bypass profile: err %v", err)
	}
}

// fak-test:runtime fast est=5ms
func TestForLaunchExplicitModeMustMatchResolvedMode(t *testing.T) {
	t.Parallel()
	f := newFixture(t)
	o := f.opts(nil)
	o.ExplicitMode = ModeAcceptEdits
	if _, err := ForLaunch(o); err != nil {
		t.Fatalf("explicit mode matching worker refused: %v", err)
	}
	o.ExplicitMode = ModePlan
	if _, err := ForLaunch(o); err == nil || !strings.Contains(err.Error(), "explicit_mode_conflict") {
		t.Fatalf("explicit plan over worker: err %v", err)
	}
	o.ExplicitMode = ModeBypass
	pl, err := ForLaunch(o)
	if err != nil || !pl.Bypass() {
		t.Fatalf("explicit bypass mode: mode %s err %v", pl.Mode, err)
	}
}

// fak-test:runtime fast est=10ms
func TestForLaunchOperatorBypassDefaultIsLoggedOptIn(t *testing.T) {
	t.Parallel()
	f := newFixture(t)
	f.writeUser(t, `{"permissions":{"defaultMode":"bypassPermissions"}}`)
	var log bytes.Buffer
	pl, err := ForLaunch(f.opts(&log))
	if err != nil || !pl.Bypass() {
		t.Fatalf("operator bypass default: mode %s err %v", pl.Mode, err)
	}
	if !strings.Contains(log.String(), "settings.json") || !strings.Contains(log.String(), "bypass_opt_in") {
		t.Fatalf("operator bypass not logged with its path: %q", log.String())
	}

	// A launcher default outranks the operator's file.
	o := f.opts(nil)
	o.Default = EvalAgent()
	if pl, err := ForLaunch(o); err != nil || pl.Mode != ModeDontAsk {
		t.Fatalf("launcher default over operator bypass: mode %s err %v", pl.Mode, err)
	}
}

// fak-test:runtime fast est=10ms
func TestForLaunchIsolatedChildCarriesOperatorDenyNeverAllowOrDefault(t *testing.T) {
	t.Parallel()
	f := newFixture(t)
	f.writeUser(t, `{"permissions":{"allow":["Bash(*)"],"deny":["WebSearch"],"ask":["Agent"],"defaultMode":"bypassPermissions"}}`)
	f.env[EnvProfile] = "worker"
	o := f.opts(nil)
	o.ChildUserDir = filepath.Join(f.home, "isolated")
	pl, err := ForLaunch(o)
	if err != nil {
		t.Fatalf("isolated worker refused: %v", err)
	}
	if pl.Mode != ModeAcceptEdits || pl.Bypass() {
		t.Fatalf("operator defaultMode leaked into an isolated child: mode %s", pl.Mode)
	}
	if pl.Allowed("Bash") {
		t.Fatal("operator's Bash(*) allow widened an isolated child")
	}
	perms := pl.Permissions()
	if deny, _ := perms["deny"].([]string); len(deny) != 1 || deny[0] != "WebSearch" {
		t.Fatalf("operator deny not carried: %v", perms)
	}
	if ask, _ := perms["ask"].([]string); len(ask) != 1 || ask[0] != "Agent" {
		t.Fatalf("operator ask not carried: %v", perms)
	}
}

// fak-test:runtime fast est=5ms
func TestForLaunchIsolatedOperatorBypassDefaultIsLoggedOptIn(t *testing.T) {
	t.Parallel()
	f := newFixture(t)
	f.writeUser(t, `{"permissions":{"defaultMode":"bypassPermissions","deny":["WebSearch"]}}`)
	var log bytes.Buffer
	o := f.opts(&log)
	o.ChildUserDir = filepath.Join(f.home, "isolated")
	pl, err := ForLaunch(o)
	if err != nil {
		t.Fatalf("isolated operator bypass refused: %v", err)
	}
	if !pl.Bypass() || pl.Mode != ModeBypass {
		t.Fatalf("operator bypass default not applied to isolated child: mode %s", pl.Mode)
	}
	userPath := filepath.Join(f.userCfg, "settings.json")
	if !strings.Contains(log.String(), "operator user settings defaultMode=bypassPermissions ("+userPath+")") ||
		!strings.Contains(log.String(), "bypass_opt_in") {
		t.Fatalf("operator bypass opt-in not logged with its path: %q", log.String())
	}
	if strings.Contains(log.String(), "isolated_default_mode_ignored") {
		t.Fatalf("stale isolated_default_mode_ignored finding reported: %q", log.String())
	}
	args := strings.Join(pl.CLIArgs(), " ")
	if !strings.Contains(args, "--permission-mode bypassPermissions") || !strings.Contains(args, `"deny":["WebSearch"]`) {
		t.Fatalf("CLIArgs lack bypass mode or carried operator deny: %q", args)
	}
}

// fak-test:runtime fast est=5ms
func TestForLaunchProjectDefaultModeBypassCannotWiden(t *testing.T) {
	t.Parallel()
	f := newFixture(t)
	if err := os.WriteFile(filepath.Join(f.project, ".claude", "settings.json"),
		[]byte(`{"permissions":{"defaultMode":"bypassPermissions"}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	f.env[EnvProfile] = "interactive"
	var log bytes.Buffer
	pl, err := ForLaunch(f.opts(&log))
	if err == nil || !strings.Contains(err.Error(), "bypass_from_repo_layer") {
		t.Fatalf("repo-controlled bypass accepted: mode %s err %v", pl.Mode, err)
	}
}

// fak-test:runtime fast est=10ms
func TestForLaunchIsolatedEvalAgentKeepsOperatorDenyOnly(t *testing.T) {
	t.Parallel()
	f := newFixture(t)
	f.writeUser(t, `{"permissions":{"allow":["WebFetch"],"deny":["NotebookEdit"]}}`)
	f.env[EnvProfile] = "eval-agent"
	o := f.opts(nil)
	o.ChildUserDir = filepath.Join(f.home, "isolated")
	pl, err := ForLaunch(o)
	if err != nil || pl.Mode != ModeDontAsk {
		t.Fatalf("eval-agent isolated: mode %s err %v", pl.Mode, err)
	}
	if pl.Allowed("WebFetch") || pl.Allowed("NotebookEdit") {
		t.Fatalf("WebFetch allowed=%v NotebookEdit allowed=%v", pl.Allowed("WebFetch"), pl.Allowed("NotebookEdit"))
	}
}

// fak-test:runtime fast est=5ms
func TestForLaunchSameUserDirIsNotIsolated(t *testing.T) {
	t.Parallel()
	f := newFixture(t)
	f.writeUser(t, `{"permissions":{"allow":["Bash(*)"]}}`)
	o := f.opts(nil)
	o.ChildUserDir = f.userCfg
	pl, err := ForLaunch(o)
	if err != nil {
		t.Fatalf("same-dir launch refused: %v", err)
	}
	if !pl.Allowed("Bash") {
		t.Fatal("non-isolated child lost the operator's own allow rule")
	}
	if hasFinding(pl, Info, "carried") {
		t.Fatalf("non-isolated launch carried operator rules as if excluded: %+v", pl.Findings)
	}
}

// fak-test:runtime fast est=10ms
func TestForLaunchIsolatedDisableBypassBansOperatorFlagSwitch(t *testing.T) {
	t.Parallel()
	f := newFixture(t)
	f.writeUser(t, `{"permissions":{"disableBypassPermissionsMode":"disable"}}`)
	f.env[EnvProfile] = ProfileBypass
	f.env[EnvBypassReason] = "probe"
	o := f.opts(nil)
	o.ChildUserDir = filepath.Join(f.home, "isolated")
	if _, err := ForLaunch(o); err == nil || !strings.Contains(err.Error(), "bypass_disabled_by_policy") {
		t.Fatalf("operator bypass ban dropped by isolation: err %v", err)
	}
}

// fak-test:runtime fast est=5ms
func TestForLaunchMalformedSettingsFailClosed(t *testing.T) {
	t.Parallel()
	f := newFixture(t)
	f.writeUser(t, `{not json`)
	if _, err := ForLaunch(f.opts(nil)); err == nil || !strings.Contains(err.Error(), "policy_unreadable") {
		t.Fatalf("malformed user settings did not fail closed: %v", err)
	}
	o := f.opts(nil)
	o.ChildUserDir = filepath.Join(f.home, "isolated")
	if _, err := ForLaunch(o); err == nil || !strings.Contains(err.Error(), "policy_unreadable") {
		t.Fatalf("malformed operator settings under isolation did not fail closed: %v", err)
	}
}

// fak-test:runtime fast est=5ms
func TestForLaunchNilStderrDoesNotPanic(t *testing.T) {
	t.Parallel()
	f := newFixture(t)
	if _, err := ForLaunch(f.opts(nil)); err != nil {
		t.Fatalf("launch with nil stderr: %v", err)
	}
}
