package main

import (
	"slices"
	"strings"
	"testing"
)

func TestAcceptancePermissionArgsNeverBypassByDefault(t *testing.T) {
	hermeticLaunchEnv(t, "", "")
	got, err := acceptancePermissionArgs("", []string{"mcp__acceptance__lookup"})
	if err != nil {
		t.Fatalf("acceptancePermissionArgs: %v", err)
	}
	joined := strings.Join(got, " ")
	if strings.Contains(joined, "bypassPermissions") || strings.Contains(joined, "--dangerously-skip-permissions") {
		t.Fatalf("acceptance run must not bypass permissions: %q", got)
	}
	if !slices.Contains(got, "dontAsk") || !slices.Contains(got, "user") {
		t.Fatalf("acceptance run must deny-by-default and read only user settings: %q", got)
	}
}

func TestAcceptancePermissionArgsBypassNeedsReason(t *testing.T) {
	hermeticLaunchEnv(t, "bypass", "")
	if _, err := acceptancePermissionArgs("", nil); err == nil {
		t.Fatal("bypass without FAK_CLAUDE_BYPASS_REASON must refuse the acceptance launch")
	}
}
