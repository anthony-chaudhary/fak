package sessionreg

import (
	"strings"
	"testing"
)

func hermeticResumeEnv(t *testing.T, profile string) string {
	t.Helper()
	dir := t.TempDir()
	t.Setenv("CLAUDE_CONFIG_DIR", "")
	t.Setenv("HOME", dir)
	t.Setenv("USERPROFILE", dir)
	t.Setenv("FAK_CLAUDE_PERMISSION_PROFILE", profile)
	t.Setenv("FAK_CLAUDE_BYPASS_REASON", "")
	return dir
}

func TestResumeCmdNeverBypassesByDefault(t *testing.T) {
	dir := hermeticResumeEnv(t, "")
	cmd := Options{}.resumeCmd(&Row{Session: "sid-1", ResumeConfigDir: dir + "/acct"})
	if strings.Contains(cmd, "--dangerously-skip-permissions") || strings.Contains(cmd, "bypassPermissions") {
		t.Fatalf("operator resume command must not bypass permissions: %s", cmd)
	}
	if !strings.Contains(cmd, "--permission-mode") {
		t.Fatalf("operator resume command must name its permission posture: %s", cmd)
	}
}

func TestResumeCmdBypassWithoutReasonRefuses(t *testing.T) {
	dir := hermeticResumeEnv(t, "bypass")
	cmd := Options{}.resumeCmd(&Row{Session: "sid-1", ResumeConfigDir: dir + "/acct"})
	if cmd != "" {
		t.Fatalf("bypass without a reason must not render a resume command: %s", cmd)
	}
}
