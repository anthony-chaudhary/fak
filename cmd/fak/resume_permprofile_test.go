package main

import (
	"slices"
	"strings"
	"testing"
)

func hermeticLaunchEnv(t *testing.T, profile, reason string) {
	t.Helper()
	dir := t.TempDir()
	t.Setenv("CLAUDE_CONFIG_DIR", dir+"/cfg")
	t.Setenv("HOME", dir)
	t.Setenv("USERPROFILE", dir)
	t.Setenv("FAK_CLAUDE_PERMISSION_PROFILE", profile)
	t.Setenv("FAK_CLAUDE_BYPASS_REASON", reason)
}

func TestRwResumeArgvNeverBypassesByDefault(t *testing.T) {
	hermeticLaunchEnv(t, "", "")
	got := rwResumeArgv("", "/bin/claude", "SID", nil)
	if slices.Contains(got, "--dangerously-skip-permissions") || slices.Contains(got, "bypassPermissions") {
		t.Fatalf("watchdog resume must not bypass permissions by default: %q", got)
	}
	if !slices.Contains(got, "--permission-mode") {
		t.Fatalf("watchdog resume must carry a named permission posture: %q", got)
	}
}

func TestRwResumeArgvBypassWithoutReasonRefuses(t *testing.T) {
	hermeticLaunchEnv(t, "bypass", "")
	if got := rwResumeArgv("", "/bin/claude", "SID", nil); got != nil {
		t.Fatalf("bypass without FAK_CLAUDE_BYPASS_REASON must refuse the watchdog launch, got %q", got)
	}
}

func TestRwResumeArgvBypassWithReasonIsExplicit(t *testing.T) {
	hermeticLaunchEnv(t, "bypass", "watchdog drill")
	got := strings.Join(rwResumeArgv("", "/bin/claude", "SID", nil), " ")
	if !strings.Contains(got, "bypassPermissions") {
		t.Fatalf("explicit bypass opt-in should render bypassPermissions: %s", got)
	}
}
