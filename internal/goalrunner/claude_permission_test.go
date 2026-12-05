package goalrunner

import (
	"bytes"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/claudeprofile"
	"github.com/anthony-chaudhary/fak/internal/testgit"
)

func TestMain(m *testing.M) {
	cfg := testgit.MustProcessTempDir("goalrunner-claude-config-")
	claudePermissionGetenv = func(k string) string {
		switch k {
		case "CLAUDE_CONFIG_DIR":
			return cfg
		case claudeprofile.EnvProfile:
			return claudeprofile.Interactive().Name
		}
		return ""
	}
	claudePermissionStderr = io.Discard
	code := m.Run()
	testgit.ExitProcessTemp(code)
}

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

func TestGoalClaudeLaunchDefaultsToWorkerNotBypass(t *testing.T) {
	buf, _ := hermeticClaudePermission(t, nil)
	args, err := claudeLaunchArgs("", "")
	if err != nil {
		t.Fatal(err)
	}
	if slices.Contains(args, "bypassPermissions") {
		t.Fatalf("default goal launch bypasses permissions: %v", args)
	}
	if !slices.Contains(args, "acceptEdits") {
		t.Fatalf("default goal launch lacks worker posture: %v", args)
	}
	if !strings.Contains(buf.String(), "goalrunner:") {
		t.Fatalf("launch report not written to stderr: %q", buf.String())
	}
}

func TestGoalClaudeBypassProfileNeedsReason(t *testing.T) {
	hermeticClaudePermission(t, map[string]string{claudeprofile.EnvProfile: claudeprofile.ProfileBypass})
	if _, err := claudeLaunchArgs("", ""); err == nil {
		t.Fatal("bypass profile without FAK_CLAUDE_BYPASS_REASON launched")
	}
}

func TestGoalClaudeBypassWithReasonIsLogged(t *testing.T) {
	buf, _ := hermeticClaudePermission(t, map[string]string{
		claudeprofile.EnvProfile:      claudeprofile.ProfileBypass,
		claudeprofile.EnvBypassReason: "unit test reason",
	})
	args, err := claudeLaunchArgs("", "")
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Contains(args, "bypassPermissions") {
		t.Fatalf("explicit bypass profile not applied: %v", args)
	}
	if !strings.Contains(buf.String(), "unit test reason") {
		t.Fatalf("bypass reason not logged: %q", buf.String())
	}
}

func TestGoalClaudeOperatorBypassDefaultIsLoggedWithPath(t *testing.T) {
	buf, dir := hermeticClaudePermission(t, nil)
	if err := os.WriteFile(filepath.Join(dir, "settings.json"), []byte(`{"permissions":{"defaultMode":"bypassPermissions"}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	args, err := claudeLaunchArgs("", "")
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Contains(args, "bypassPermissions") {
		t.Fatalf("operator defaultMode bypass not honored: %v", args)
	}
	if !strings.Contains(buf.String(), "settings.json") {
		t.Fatalf("operator bypass not logged with its path: %q", buf.String())
	}
}

func TestGoalClaudeDisableBypassPolicyRefuses(t *testing.T) {
	_, dir := hermeticClaudePermission(t, nil)
	raw := `{"permissions":{"defaultMode":"bypassPermissions","disableBypassPermissionsMode":"disable"}}`
	if err := os.WriteFile(filepath.Join(dir, "settings.json"), []byte(raw), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := claudeLaunchArgs("", ""); err == nil {
		t.Fatal("disableBypassPermissionsMode did not refuse a bypass launch")
	}
}

func TestGoalClaudeIsolatedConfigCarriesOperatorDenyNotAllow(t *testing.T) {
	_, dir := hermeticClaudePermission(t, nil)
	raw := `{"permissions":{"allow":["Bash(*)"],"deny":["WebSearch"],"defaultMode":"default"}}`
	if err := os.WriteFile(filepath.Join(dir, "settings.json"), []byte(raw), 0o644); err != nil {
		t.Fatal(err)
	}
	args, err := claudeLaunchArgs("", t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	joined := strings.Join(args, " ")
	if !strings.Contains(joined, "WebSearch") {
		t.Fatalf("isolated child dropped operator deny rule: %v", args)
	}
	if strings.Contains(joined, `"Bash(*)"`) {
		t.Fatalf("isolated child inherited operator allow rule: %v", args)
	}
}
