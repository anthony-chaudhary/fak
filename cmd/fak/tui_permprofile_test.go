package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/tuiplugin"
)

// permProfileHome points every env var the agent pane reads at a temp dir so
// the tests never see the operator's real ~/.claude, accounts or targets.
func permProfileHome(t *testing.T) string {
	t.Helper()
	home := t.TempDir()
	for _, kv := range [][2]string{
		{"HOME", home},
		{"USERPROFILE", home},
		{"CLAUDE_CONFIG_DIR", ""},
		{"FAK_TARGETS_FILE", filepath.Join(home, "targets.json")},
		{"FAK_ACCOUNTS_REGISTRY", filepath.Join(home, "registry.json")},
		{"FAK_CLAUDE_PERMISSION_PROFILE", ""},
		{"FAK_CLAUDE_BYPASS_REASON", ""},
	} {
		t.Setenv(kv[0], kv[1])
	}
	return home
}

func writeOperatorSettings(t *testing.T, home, body string) {
	t.Helper()
	dir := filepath.Join(home, ".claude")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "settings.json"), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
}

// runPermProfileDryRun drives the real pane entrypoint with --json, which renders
// the launch model without starting claude. It returns the exit code, the parsed
// report and the stderr log.
func runPermProfileDryRun(t *testing.T, args ...string) (int, map[string]any, string) {
	t.Helper()
	var stdout, stderr bytes.Buffer
	code := runTUIAgent(&stdout, &stderr, append([]string{"--json"}, args...))
	var rep map[string]any
	if code == 0 {
		if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
			t.Fatalf("report is not JSON: %v\n%s", err, stdout.String())
		}
	}
	return code, rep, stderr.String()
}

func permProfileCommandText(t *testing.T, rep map[string]any) string {
	t.Helper()
	raw, err := json.Marshal(rep["command"])
	if err != nil {
		t.Fatal(err)
	}
	return string(raw)
}

func TestTUIAgentPermissionDefaultIsWorkerNotBypass(t *testing.T) {
	permProfileHome(t)
	code, rep, stderr := runPermProfileDryRun(t)
	if code != 0 {
		t.Fatalf("exit %d, stderr:\n%s", code, stderr)
	}
	if got := rep["permission_mode"]; got != "acceptEdits" {
		t.Fatalf("permission_mode = %v, want acceptEdits (worker, not bypass)", got)
	}
	if strings.Contains(permProfileCommandText(t, rep), "bypassPermissions") {
		t.Fatalf("default launch passes bypassPermissions: %s", permProfileCommandText(t, rep))
	}
	if !strings.Contains(stderr, "acceptEdits") {
		t.Fatalf("launch did not log its effective posture to stderr:\n%s", stderr)
	}
}

func TestTUIAgentPermissionEnvBypassWithoutReasonRefuses(t *testing.T) {
	home := permProfileHome(t)
	t.Setenv("FAK_CLAUDE_PERMISSION_PROFILE", "bypass")
	_ = home
	code, _, stderr := runPermProfileDryRun(t)
	if code == 0 {
		t.Fatalf("bypass without FAK_CLAUDE_BYPASS_REASON launched; stderr:\n%s", stderr)
	}
	if !strings.Contains(stderr, "bypass_without_opt_in") {
		t.Fatalf("refusal missing bypass_without_opt_in:\n%s", stderr)
	}
}

func TestTUIAgentPermissionEnvBypassWithReasonIsLoggedOptIn(t *testing.T) {
	permProfileHome(t)
	t.Setenv("FAK_CLAUDE_PERMISSION_PROFILE", "bypass")
	t.Setenv("FAK_CLAUDE_BYPASS_REASON", "ticket-review-only")
	code, rep, stderr := runPermProfileDryRun(t)
	if code != 0 {
		t.Fatalf("exit %d, stderr:\n%s", code, stderr)
	}
	if got := rep["permission_mode"]; got != "bypassPermissions" {
		t.Fatalf("permission_mode = %v, want bypassPermissions", got)
	}
	if !strings.Contains(stderr, "ticket-review-only") {
		t.Fatalf("bypass reason not logged:\n%s", stderr)
	}
}

func TestTUIAgentPermissionExplicitFlagIsLoggedOptIn(t *testing.T) {
	permProfileHome(t)
	code, rep, stderr := runPermProfileDryRun(t, "--permission-mode", "bypassPermissions")
	if code != 0 {
		t.Fatalf("exit %d, stderr:\n%s", code, stderr)
	}
	if got := rep["permission_mode"]; got != "bypassPermissions" {
		t.Fatalf("permission_mode = %v, want bypassPermissions", got)
	}
	if !strings.Contains(stderr, "explicit flag --permission-mode bypassPermissions") {
		t.Fatalf("explicit bypass flag not logged as the opt-in:\n%s", stderr)
	}
}

func TestTUIAgentPermissionPassthroughSkipIsLoggedOptInAndStripped(t *testing.T) {
	permProfileHome(t)
	code, rep, stderr := runPermProfileDryRun(t, "--", "--dangerously-skip-permissions")
	if code != 0 {
		t.Fatalf("exit %d, stderr:\n%s", code, stderr)
	}
	if got := rep["permission_mode"]; got != "bypassPermissions" {
		t.Fatalf("permission_mode = %v, want bypassPermissions", got)
	}
	if !strings.Contains(stderr, "flag --dangerously-skip-permissions") {
		t.Fatalf("passthrough skip flag not logged as the opt-in:\n%s", stderr)
	}
	if strings.Contains(permProfileCommandText(t, rep), "--dangerously-skip-permissions") {
		t.Fatalf("raw skip flag was forwarded instead of resolved through the profile: %s", permProfileCommandText(t, rep))
	}
}

func TestTUIAgentPermissionUnknownProfileRefuses(t *testing.T) {
	permProfileHome(t)
	t.Setenv("FAK_CLAUDE_PERMISSION_PROFILE", "nope")
	code, _, stderr := runPermProfileDryRun(t)
	if code == 0 {
		t.Fatalf("unknown profile launched; stderr:\n%s", stderr)
	}
	if !strings.Contains(stderr, "unknown_profile") {
		t.Fatalf("refusal missing unknown_profile:\n%s", stderr)
	}
}

func TestTUIAgentPermissionExplicitModeConflictRefuses(t *testing.T) {
	permProfileHome(t)
	// The resolved worker mode is acceptEdits; an explicit plan must not silently win.
	code, _, stderr := runPermProfileDryRun(t, "--permission-mode", "plan")
	if code == 0 {
		t.Fatalf("conflicting explicit mode launched; stderr:\n%s", stderr)
	}
	if !strings.Contains(stderr, "explicit_mode_conflict") {
		t.Fatalf("refusal missing explicit_mode_conflict:\n%s", stderr)
	}
}

func TestTUIAgentPermissionDisableBypassRefusesExplicitFlag(t *testing.T) {
	home := permProfileHome(t)
	writeOperatorSettings(t, home, `{"permissions":{"disableBypassPermissionsMode":"disable"}}`)
	code, _, stderr := runPermProfileDryRun(t, "--permission-mode", "bypassPermissions")
	if code == 0 {
		t.Fatalf("bypass launched despite disableBypassPermissionsMode; stderr:\n%s", stderr)
	}
}

func TestTUIAgentPermissionMalformedOperatorSettingsFailClosed(t *testing.T) {
	home := permProfileHome(t)
	writeOperatorSettings(t, home, `{not json`)
	code, _, stderr := runPermProfileDryRun(t)
	if code == 0 {
		t.Fatalf("launched over malformed operator settings; stderr:\n%s", stderr)
	}
}

func TestTUIAgentPermissionIsolatedChildCarriesDenyNotAllow(t *testing.T) {
	home := permProfileHome(t)
	writeOperatorSettings(t, home, `{"permissions":{"deny":["Bash(rm -rf /)"],"allow":["Zzz-operator-only"]}}`)
	child := filepath.Join(home, "isolated-child")
	code, rep, stderr := runPermProfileDryRun(t, "--claude-config-dir", child)
	if code != 0 {
		t.Fatalf("exit %d, stderr:\n%s", code, stderr)
	}
	cmd := permProfileCommandText(t, rep)
	if !strings.Contains(cmd, "--settings") || !strings.Contains(cmd, "Bash(rm -rf /)") {
		t.Fatalf("isolated child lost the operator deny rule: %s", cmd)
	}
	if strings.Contains(cmd, "Zzz-operator-only") {
		t.Fatalf("isolated child widened by the operator allow rule: %s", cmd)
	}
}

func TestTUIAgentPermissionUsageNoBypassDefault(t *testing.T) {
	var buf bytes.Buffer
	tuiUsage(&buf)
	if strings.Contains(buf.String(), "defaults to `--permission-mode bypassPermissions`") {
		t.Fatalf("usage still advertises a bypassPermissions default")
	}
}

func TestTUIAgentPermissionRegistryDefaultNotBypass(t *testing.T) {
	pane, ok := tuiplugin.Lookup("agent")
	if !ok {
		t.Skip("agent pane not registered in this test binary")
	}
	for _, c := range pane.Controls {
		if c.ID == "permission-mode" {
			if c.Default == "bypassPermissions" {
				t.Fatalf("registry default is bypassPermissions; want no default (profile decides)")
			}
			return
		}
	}
	t.Fatal("agent pane has no permission-mode control")
}
