package agentsindex

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestAgentGuidanceProjectsFromCanonicalOwner(t *testing.T) {
	root := guidanceRoot(t)

	// Canonical owner must exist and define core delegation and ticket-first invariants.
	agentsRaw, err := os.ReadFile(filepath.Join(root, "AGENTS.md"))
	if err != nil {
		t.Fatalf("read AGENTS.md: %v", err)
	}
	canonicalContent := strings.ReplaceAll(string(agentsRaw), "\r\n", "\n")

	canonicalInvariants := []string{
		"Delegate real work; keep the coordinator context clean",
		"Use guarded headless agents or an equivalent isolated worker for every substantive",
		"independently witness worker results",
		"Use a GitHub issue as the durable tracker for every substantive unit of work",
	}
	for _, inv := range canonicalInvariants {
		if !strings.Contains(canonicalContent, inv) {
			t.Errorf("canonical owner AGENTS.md missing invariant %q", inv)
		}
	}

	// Adapter definitions: each must cite AGENTS.md as canonical owner and retain parity for delegation.
	adapters := map[string]struct {
		canonicalRef  string
		delegationRef string
	}{
		"CLAUDE.md": {
			canonicalRef:  "[`AGENTS.md`](AGENTS.md)",
			delegationRef: "Delegate substantive work and keep this coordinator context clean",
		},
		"GEMINI.md": {
			canonicalRef:  "[`AGENTS.md`](AGENTS.md)",
			delegationRef: "Delegate substantive work and keep the coordinator context clean",
		},
		filepath.Join(".github", "copilot-instructions.md"): {
			canonicalRef:  "[`AGENTS.md`](../AGENTS.md)",
			delegationRef: "Delegate substantive work and keep the coordinator context clean",
		},
	}

	for rel, expected := range adapters {
		body, err := os.ReadFile(filepath.Join(root, rel))
		if err != nil {
			t.Fatalf("read adapter %s: %v", rel, err)
		}
		content := strings.ReplaceAll(string(body), "\r\n", "\n")

		if !strings.Contains(content, expected.canonicalRef) {
			t.Errorf("adapter %s must reference canonical owner %q", rel, expected.canonicalRef)
		}
		if !strings.Contains(content, expected.delegationRef) {
			t.Errorf("adapter %s must retain delegation parity %q", rel, expected.delegationRef)
		}
	}
}
