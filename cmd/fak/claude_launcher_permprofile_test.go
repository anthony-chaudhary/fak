package main

import (
	"bytes"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// permProfileFixture makes every permission decision hermetic: the operator's
// environment is a map, the operator config dir is a temp dir, the managed
// settings list is empty, and the working directory is a fresh temp dir so no
// project .claude layer is read. The real ~/.claude is never touched.
type permProfileFixture struct {
	t        *testing.T
	env      map[string]string
	opDir    string
	launched bool
	argv     []string
}

func newPermProfileFixture(t *testing.T) *permProfileFixture {
	t.Helper()
	root := t.TempDir()
	f := &permProfileFixture{t: t, opDir: filepath.Join(root, "operator-claude"), env: map[string]string{}}
	if err := os.MkdirAll(f.opDir, 0o755); err != nil {
		t.Fatal(err)
	}
	f.env["CLAUDE_CONFIG_DIR"] = f.opDir
	f.env["HOME"] = root
	f.env["USERPROFILE"] = root
	t.Chdir(t.TempDir())

	origGetenv, origManaged, origRun := claudePermissionGetenv, claudePermissionManagedPaths, claudeLaunchRun
	claudePermissionGetenv = func(k string) string { return f.env[k] }
	claudePermissionManagedPaths = []string{}
	claudeLaunchRun = func(_, _ io.Writer, argv, _ []string) int {
		f.launched = true
		f.argv = append([]string(nil), argv...)
		return 0
	}
	t.Cleanup(func() {
		claudePermissionGetenv, claudePermissionManagedPaths, claudeLaunchRun = origGetenv, origManaged, origRun
	})
	return f
}

func (f *permProfileFixture) writeOperatorSettings(body string) {
	f.t.Helper()
	if err := os.WriteFile(filepath.Join(f.opDir, "settings.json"), []byte(body), 0o644); err != nil {
		f.t.Fatal(err)
	}
}

// run drives runClaude against a stub backend so nothing probes the network.
func (f *permProfileFixture) run(extra ...string) (int, string, string) {
	f.t.Helper()
	// Launcher flags come before the first "--"; everything after it is the child's.
	var launcher, child []string
	if i := slices.Index(extra, "--"); i >= 0 {
		launcher, child = extra[:i], extra[i+1:]
	} else {
		launcher = extra
	}
	args := append([]string{}, launcher...)
	args = append(args, "--no-probe", "--quiet", "--no-router", "--gateway-url", "http://127.0.0.1:65531", "--model", "fixture", "--")
	args = append(args, child...)
	var stdout, stderr bytes.Buffer
	code := runClaude(&stdout, &stderr, args)
	return code, stdout.String(), stderr.String()
}

func TestClaudePermProfileDefaultIsWorkerNotBypass(t *testing.T) {
	f := newPermProfileFixture(t)
	code, _, stderr := f.run("--", "--version")
	if code != 0 || !f.launched {
		t.Fatalf("default launch: code=%d launched=%v stderr=%s", code, f.launched, stderr)
	}
	if slices.Contains(f.argv, "--dangerously-skip-permissions") {
		t.Fatalf("default launch must not bypass permissions: argv=%q", f.argv)
	}
	if !slices.Contains(f.argv, "acceptEdits") {
		t.Fatalf("default launch must use the worker profile (acceptEdits): argv=%q", f.argv)
	}
	if !strings.Contains(stderr, "fak claude: ") || !strings.Contains(stderr, "worker") {
		t.Fatalf("report must be logged to stderr: %s", stderr)
	}
}

func TestClaudePermProfileOperatorDefaultModeBypassIsLoggedOptIn(t *testing.T) {
	f := newPermProfileFixture(t)
	f.writeOperatorSettings(`{"permissions":{"defaultMode":"bypassPermissions"}}`)
	code, _, stderr := f.run("--", "--version")
	if code != 0 || !f.launched {
		t.Fatalf("operator bypass launch: code=%d stderr=%s", code, stderr)
	}
	if !slices.Contains(f.argv, "--dangerously-skip-permissions") && !slices.Contains(f.argv, "bypassPermissions") {
		t.Fatalf("operator defaultMode=bypassPermissions should bypass: argv=%q", f.argv)
	}
	if !strings.Contains(stderr, filepath.Join(f.opDir, "settings.json")) {
		t.Fatalf("bypass reason must name the operator settings path: %s", stderr)
	}
}

func TestClaudePermProfileBypassEnvWithoutReasonRefusesLaunch(t *testing.T) {
	f := newPermProfileFixture(t)
	f.env["FAK_CLAUDE_PERMISSION_PROFILE"] = "bypass"
	code, _, stderr := f.run("--", "--version")
	if code == 0 || f.launched {
		t.Fatalf("bypass without reason must refuse before launch: code=%d launched=%v", code, f.launched)
	}
	if !strings.Contains(stderr, "bypass_without_opt_in") {
		t.Fatalf("refusal must name bypass_without_opt_in: %s", stderr)
	}
}

func TestClaudePermProfileBypassEnvWithReasonLogsIt(t *testing.T) {
	f := newPermProfileFixture(t)
	f.env["FAK_CLAUDE_PERMISSION_PROFILE"] = "bypass"
	f.env["FAK_CLAUDE_BYPASS_REASON"] = "hermetic eval"
	code, _, stderr := f.run("--", "--version")
	if code != 0 || !f.launched {
		t.Fatalf("bypass with reason launch: code=%d stderr=%s", code, stderr)
	}
	if !slices.Contains(f.argv, "--dangerously-skip-permissions") {
		t.Fatalf("bypass profile must pass the bypass flag: argv=%q", f.argv)
	}
	if !strings.Contains(stderr, "hermetic eval") {
		t.Fatalf("bypass reason must be logged: %s", stderr)
	}
}

func TestClaudePermProfileUnknownProfileRefusesLaunch(t *testing.T) {
	f := newPermProfileFixture(t)
	f.env["FAK_CLAUDE_PERMISSION_PROFILE"] = "yolo"
	code, _, stderr := f.run("--", "--version")
	if code == 0 || f.launched {
		t.Fatalf("unknown profile must refuse: code=%d launched=%v", code, f.launched)
	}
	if !strings.Contains(stderr, "unknown_profile") {
		t.Fatalf("refusal must name unknown_profile: %s", stderr)
	}
}

func TestClaudePermProfileExplicitSkipPermissionsFlagIsLoggedOptIn(t *testing.T) {
	f := newPermProfileFixture(t)
	code, _, stderr := f.run("--skip-permissions", "--", "--version")
	if code != 0 || !f.launched {
		t.Fatalf("explicit flag launch: code=%d stderr=%s", code, stderr)
	}
	if !slices.Contains(f.argv, "--dangerously-skip-permissions") {
		t.Fatalf("explicit --skip-permissions must bypass: argv=%q", f.argv)
	}
	if !strings.Contains(stderr, "flag --skip-permissions") {
		t.Fatalf("explicit bypass must log its reason: %s", stderr)
	}
}

func TestClaudePermProfileGuardAloneDoesNotBypass(t *testing.T) {
	newPermProfileFixture(t)
	var stdout bytes.Buffer
	var stderr bytes.Buffer
	args := []string{"--guard", "--dry-run", "--no-probe", "--quiet", "--no-router", "--gateway-url", "http://127.0.0.1:65531", "--model", "fixture", "--", "--version"}
	if code := runClaude(&stdout, &stderr, args); code != 0 {
		t.Fatalf("guard dry-run code=%d stderr=%s", code, stderr.String())
	}
	if strings.Contains(stdout.String(), "--dangerously-skip-permissions") {
		t.Fatalf("--guard alone must not bypass permissions: %s", stdout.String())
	}
}

func TestClaudePermProfilePassthroughBypassIsLoggedAndNotDuplicated(t *testing.T) {
	f := newPermProfileFixture(t)
	code, _, stderr := f.run("--", "--dangerously-skip-permissions", "--verbose")
	if code != 0 || !f.launched {
		t.Fatalf("passthrough bypass launch: code=%d stderr=%s", code, stderr)
	}
	if n := countArg(f.argv, "--dangerously-skip-permissions"); n != 1 {
		t.Fatalf("bypass flag must appear exactly once, got %d: argv=%q", n, f.argv)
	}
	if !strings.Contains(stderr, "flag --dangerously-skip-permissions") {
		t.Fatalf("passthrough bypass must log its reason: %s", stderr)
	}
}

func TestClaudePermProfileExplicitModeMismatchRefusesLaunch(t *testing.T) {
	f := newPermProfileFixture(t)
	code, _, stderr := f.run("--", "--permission-mode", "plan")
	if code == 0 || f.launched {
		t.Fatalf("mismatched explicit mode must refuse: code=%d launched=%v", code, f.launched)
	}
	if !strings.Contains(stderr, "explicit_mode_conflict") {
		t.Fatalf("refusal must name explicit_mode_conflict: %s", stderr)
	}
}

func TestClaudePermProfileExplicitMatchingModeIsSingle(t *testing.T) {
	f := newPermProfileFixture(t)
	code, _, stderr := f.run("--", "--permission-mode", "acceptEdits")
	if code != 0 || !f.launched {
		t.Fatalf("matching explicit mode: code=%d stderr=%s", code, stderr)
	}
	if n := countArg(f.argv, "--permission-mode"); n != 1 {
		t.Fatalf("--permission-mode must appear exactly once, got %d: argv=%q", n, f.argv)
	}
}

func TestClaudePermProfileIsolatedConfigCarriesDenyNotAllow(t *testing.T) {
	f := newPermProfileFixture(t)
	f.writeOperatorSettings(`{"permissions":{"allow":["Bash(ls)"],"deny":["Bash(curl *)"]}}`)
	isolated := filepath.Join(t.TempDir(), "isolated-claude")
	code, _, stderr := f.run("--claude-config-dir", isolated, "--", "--version")
	if code != 0 || !f.launched {
		t.Fatalf("isolated launch: code=%d stderr=%s", code, stderr)
	}
	raw := settingsJSONArg(t, f.argv)
	if !strings.Contains(raw, "Bash(curl *)") {
		t.Fatalf("isolated child must carry operator deny: %s", raw)
	}
	if strings.Contains(raw, "Bash(ls)") {
		t.Fatalf("isolated child must never carry operator allow: %s", raw)
	}
}

// settingsJSONArg returns the inline --settings JSON, or fails the test.
func settingsJSONArg(t *testing.T, argv []string) string {
	t.Helper()
	for i, a := range argv {
		if a == "--settings" && i+1 < len(argv) {
			var v map[string]any
			if err := json.Unmarshal([]byte(argv[i+1]), &v); err != nil {
				t.Fatalf("--settings is not JSON: %v", err)
			}
			return argv[i+1]
		}
	}
	t.Fatalf("argv has no --settings: %q", argv)
	return ""
}

func countArg(argv []string, want string) int {
	n := 0
	for _, a := range argv {
		if a == want {
			n++
		}
	}
	return n
}
