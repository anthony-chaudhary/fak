package main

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
	cfg := testgit.MustProcessTempDir("dispatchworker-claude-config-")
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

func TestWorkerClaudeLaunchDefaultsToWorkerNotBypass(t *testing.T) {
	buf, _ := hermeticClaudePermission(t, nil)
	cmd, err := buildCommand("adjudicator", "claude")
	if err != nil {
		t.Fatal(err)
	}
	if slices.Contains(cmd, "bypassPermissions") {
		t.Fatalf("default worker launch bypasses permissions: %v", cmd)
	}
	if !slices.Contains(cmd, "acceptEdits") {
		t.Fatalf("default worker launch lacks worker posture: %v", cmd)
	}
	if !strings.Contains(buf.String(), "dispatchworker:") {
		t.Fatalf("launch report not written to stderr: %q", buf.String())
	}
}

func TestWorkerClaudeBypassProfileNeedsReason(t *testing.T) {
	hermeticClaudePermission(t, map[string]string{claudeprofile.EnvProfile: claudeprofile.ProfileBypass})
	if _, err := buildCommand("adjudicator", "claude"); err == nil {
		t.Fatal("bypass profile without FAK_CLAUDE_BYPASS_REASON launched")
	}
}

func TestWorkerClaudeBypassWithReasonIsLogged(t *testing.T) {
	buf, _ := hermeticClaudePermission(t, map[string]string{
		claudeprofile.EnvProfile:      claudeprofile.ProfileBypass,
		claudeprofile.EnvBypassReason: "unit test reason",
	})
	cmd, err := buildCommand("adjudicator", "claude")
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Contains(cmd, "bypassPermissions") {
		t.Fatalf("explicit bypass profile not applied: %v", cmd)
	}
	if !strings.Contains(buf.String(), "unit test reason") {
		t.Fatalf("bypass reason not logged: %q", buf.String())
	}
}

func TestWorkerClaudeOperatorBypassDefaultIsLoggedWithPath(t *testing.T) {
	buf, dir := hermeticClaudePermission(t, nil)
	if err := os.WriteFile(filepath.Join(dir, "settings.json"), []byte(`{"permissions":{"defaultMode":"bypassPermissions"}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	cmd, err := buildCommand("adjudicator", "claude")
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Contains(cmd, "bypassPermissions") {
		t.Fatalf("operator defaultMode bypass not honored: %v", cmd)
	}
	if !strings.Contains(buf.String(), "settings.json") {
		t.Fatalf("operator bypass not logged with its path: %q", buf.String())
	}
}

func TestWorkerClaudeDisableBypassPolicyRefuses(t *testing.T) {
	_, dir := hermeticClaudePermission(t, nil)
	raw := `{"permissions":{"defaultMode":"bypassPermissions","disableBypassPermissionsMode":"disable"}}`
	if err := os.WriteFile(filepath.Join(dir, "settings.json"), []byte(raw), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := buildCommand("adjudicator", "claude"); err == nil {
		t.Fatal("disableBypassPermissionsMode did not refuse a bypass launch")
	}
}

func TestWorkerClaudeMalformedSettingsFailsClosed(t *testing.T) {
	_, dir := hermeticClaudePermission(t, nil)
	if err := os.WriteFile(filepath.Join(dir, "settings.json"), []byte(`{not json`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := buildCommand("adjudicator", "claude"); err == nil {
		t.Fatal("malformed operator settings launched")
	}
}
