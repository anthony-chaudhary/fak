package vdso

import "testing"

func TestFiveHarnessCanonicalToolParity(t *testing.T) {
	if drift := ValidateFiveHarnessToolParity(); len(drift) != 0 {
		t.Fatalf("ValidateFiveHarnessToolParity() reported drift: %v", drift)
	}

	harnesses := []string{"claude", "codex", "opencode", "antigravity", "pi"}
	for _, h := range harnesses {
		for _, role := range CanonicalToolRoles {
			tool, ok := HarnessToolForRole(h, role)
			if !ok || tool == "" {
				t.Fatalf("HarnessToolForRole(%q, %q) = (%q, %v), want non-empty", h, role, tool, ok)
			}
			gotRole, ok := CanonicalRoleForHarnessTool(h, tool)
			if !ok || gotRole != role {
				t.Fatalf("CanonicalRoleForHarnessTool(%q, %q) = (%q, %v), want %q", h, tool, gotRole, ok, role)
			}
		}
	}

	// Alias normalization: claude-code -> claude, agy -> antigravity.
	if tool, ok := HarnessToolForRole("agy", "bash"); !ok || tool != "run_command" {
		t.Fatalf("HarnessToolForRole(agy, bash) = (%q, %v), want run_command", tool, ok)
	}
	if tool, ok := HarnessToolForRole("claude-code", "read"); !ok || tool != "Read" {
		t.Fatalf("HarnessToolForRole(claude-code, read) = (%q, %v), want Read", tool, ok)
	}
}
