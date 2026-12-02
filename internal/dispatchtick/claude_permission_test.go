package dispatchtick

import (
	"bytes"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// hermeticClaudePermission points the launch seams at a temp operator config dir
// and a buffer, so the test never reads the real ~/.claude or prints to stderr.
func hermeticClaudePermission(t *testing.T, env map[string]string) (*bytes.Buffer, string) {
	t.Helper()
	dir := t.TempDir()
	vals := map[string]string{"CLAUDE_CONFIG_DIR": dir}
	for k, v := range env {
		vals[k] = v
	}
	buf := &bytes.Buffer{}
	prevGet, prevErr := claudePermissionGetenv, claudePermissionStderr
	claudePermissionGetenv = func(k string) string { return vals[k] }
	claudePermissionStderr = buf
	t.Cleanup(func() { claudePermissionGetenv, claudePermissionStderr = prevGet, prevErr })
	return buf, dir
}

func hasPair(args []string, flag, value string) bool {
	for i := 0; i+1 < len(args); i++ {
		if args[i] == flag && args[i+1] == value {
			return true
		}
	}
	return false
}

func TestClaudeLaunchDefaultsToWorkerNotBypass(t *testing.T) {
	buf, _ := hermeticClaudePermission(t, nil)
	got, err := BuildWorkerCommand("claude", "task", WorkerLaunch{})
	if err != nil {
		t.Fatal(err)
	}
	if slices.Contains(got, "bypassPermissions") {
		t.Fatalf("default claude launch bypasses permissions: %#v", got)
	}
	if !hasPair(got, "--permission-mode", "acceptEdits") {
		t.Fatalf("default claude launch lacks worker posture: %#v", got)
	}
	if !strings.Contains(buf.String(), "dispatchtick:") {
		t.Fatalf("launch report not written to stderr: %q", buf.String())
	}
}

func TestClaudeLaunchBypassProfileNeedsReason(t *testing.T) {
	hermeticClaudePermission(t, map[string]string{"FAK_CLAUDE_PERMISSION_PROFILE": "bypass"})
	if _, err := BuildWorkerCommand("claude", "task", WorkerLaunch{}); err == nil {
		t.Fatal("bypass profile without FAK_CLAUDE_BYPASS_REASON launched")
	}
}

func TestClaudeLaunchBypassProfileWithReasonIsLogged(t *testing.T) {
	buf, _ := hermeticClaudePermission(t, map[string]string{
		"FAK_CLAUDE_PERMISSION_PROFILE": "bypass",
		"FAK_CLAUDE_BYPASS_REASON":      "unit test reason",
	})
	got, err := BuildWorkerCommand("claude", "task", WorkerLaunch{})
	if err != nil {
		t.Fatal(err)
	}
	if !hasPair(got, "--permission-mode", "bypassPermissions") {
		t.Fatalf("explicit bypass profile not applied: %#v", got)
	}
	if !strings.Contains(buf.String(), "unit test reason") {
		t.Fatalf("bypass reason not logged: %q", buf.String())
	}
}

func TestClaudeLaunchOperatorBypassDefaultIsLoggedWithPath(t *testing.T) {
	buf, dir := hermeticClaudePermission(t, nil)
	if err := os.WriteFile(filepath.Join(dir, "settings.json"), []byte(`{"permissions":{"defaultMode":"bypassPermissions"}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := BuildWorkerCommand("claude", "task", WorkerLaunch{})
	if err != nil {
		t.Fatal(err)
	}
	if !hasPair(got, "--permission-mode", "bypassPermissions") {
		t.Fatalf("operator defaultMode bypass not honored: %#v", got)
	}
	if !strings.Contains(buf.String(), "settings.json") {
		t.Fatalf("operator bypass not logged with its path: %q", buf.String())
	}
}

func TestClaudeLaunchDisableBypassPolicyRefuses(t *testing.T) {
	_, dir := hermeticClaudePermission(t, nil)
	raw := `{"permissions":{"defaultMode":"bypassPermissions","disableBypassPermissionsMode":"disable"}}`
	if err := os.WriteFile(filepath.Join(dir, "settings.json"), []byte(raw), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := BuildWorkerCommand("claude", "task", WorkerLaunch{}); err == nil {
		t.Fatal("disableBypassPermissionsMode did not refuse a bypass launch")
	}
}

func TestClaudeLaunchMalformedSettingsFailsClosed(t *testing.T) {
	_, dir := hermeticClaudePermission(t, nil)
	if err := os.WriteFile(filepath.Join(dir, "settings.json"), []byte(`{not json`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := BuildWorkerCommand("claude", "task", WorkerLaunch{}); err == nil {
		t.Fatal("malformed operator settings launched")
	}
}
