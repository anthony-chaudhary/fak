package resumeactuator

import (
	"slices"
	"strings"
	"testing"
)

// hermeticClaudeEnv points the operator's user dir and home at an empty temp
// dir and clears the profile selectors, so no test reads the real ~/.claude.
func hermeticClaudeEnv(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	t.Setenv("CLAUDE_CONFIG_DIR", dir+"/cfg")
	t.Setenv("HOME", dir)
	t.Setenv("USERPROFILE", dir)
	t.Setenv("FAK_CLAUDE_PERMISSION_PROFILE", "")
	t.Setenv("FAK_CLAUDE_BYPASS_REASON", "")
	return dir
}

func TestClaudeContinuationNeverBypassesByDefault(t *testing.T) {
	hermeticClaudeEnv(t)
	got, err := Request{Session: "s1", Prompt: "continue", ClaudeExe: "claude-bin", CWD: t.TempDir()}.ContinuationArgv("fak")
	if err != nil {
		t.Fatalf("ContinuationArgv: %v", err)
	}
	if slices.Contains(got, "--dangerously-skip-permissions") || slices.Contains(got, "bypassPermissions") {
		t.Fatalf("default claude resume must not bypass permissions: %q", got)
	}
	if !slices.Contains(got, "--permission-mode") || !slices.Contains(got, "acceptEdits") {
		t.Fatalf("default claude resume must carry the worker posture: %q", got)
	}
}

func TestClaudeContinuationBypassNeedsReason(t *testing.T) {
	hermeticClaudeEnv(t)
	t.Setenv("FAK_CLAUDE_PERMISSION_PROFILE", "bypass")
	if _, err := (Request{Session: "s1", Prompt: "continue", CWD: t.TempDir()}).ContinuationArgv("fak"); err == nil {
		t.Fatal("bypass profile without FAK_CLAUDE_BYPASS_REASON must refuse the launch")
	}
}

func TestClaudeContinuationBypassWithReasonIsLogged(t *testing.T) {
	hermeticClaudeEnv(t)
	t.Setenv("FAK_CLAUDE_PERMISSION_PROFILE", "bypass")
	t.Setenv("FAK_CLAUDE_BYPASS_REASON", "operator drill 2026-12-01")
	got, err := Request{Session: "s1", Prompt: "continue", ClaudeExe: "claude-bin", CWD: t.TempDir()}.ContinuationArgv("fak")
	if err != nil {
		t.Fatalf("ContinuationArgv: %v", err)
	}
	if !strings.Contains(strings.Join(got, " "), "bypassPermissions") {
		t.Fatalf("explicit bypass opt-in should render bypassPermissions: %q", got)
	}
}

func TestClaudeManagedArgvCarriesWorkerPosture(t *testing.T) {
	hermeticClaudeEnv(t)
	got, err := (Request{Session: "claude-session", Prompt: "continue", ClaudeExe: "claude-bin", CWD: t.TempDir()}).ManagedArgv("fak-bin", nil, nil)
	if err != nil {
		t.Fatalf("ManagedArgv: %v", err)
	}
	joined := strings.Join(got, " ")
	if strings.Contains(joined, "--dangerously-skip-permissions") {
		t.Fatalf("managed claude resume must not carry the legacy bypass flag: %q", got)
	}
	if !strings.Contains(joined, "--resume claude-session -p continue --permission-mode acceptEdits") {
		t.Fatalf("managed claude resume must render the worker posture after the prompt: %q", got)
	}
}
