package agentsindex

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/testenv/repotest"
)

// guidanceRoot resolves the repository root that holds AGENTS.md.
func guidanceRoot(t *testing.T) string {
	t.Helper()
	root := repotest.Root(t)
	if !fileExists(filepath.Join(root, "AGENTS.md")) {
		t.Fatalf("AGENTS.md not found at repository root %s", root)
	}
	return root
}

func fileExists(path string) bool {
	info, err := os.Stat(path)
	return err == nil && !info.IsDir()
}

func TestAgentGuidanceTracksWorkInGitHubBeforeImplementation(t *testing.T) {
	root := guidanceRoot(t)
	raw, err := os.ReadFile(filepath.Join(root, "AGENTS.md"))
	if err != nil {
		t.Fatalf("read AGENTS.md: %v", err)
	}
	guidance := strings.ReplaceAll(string(raw), "\r\n", "\n")

	for _, want := range []string{
		"Use a GitHub issue as the durable tracker for every substantive unit of work whenever\nreasonably possible.",
		"Before editing code or docs, changing configuration, or launching an\nimplementation worker, search open and closed issues for duplicates",
		"claim the matching\nissue or create one",
		"Scoping, reproduction, and read-only triage may precede the issue",
		"Skip advance ticketing only when it would be unreasonable",
		"create or reconcile the issue as soon as the constraint clears",
		"Do not use plans, TODOs, commit messages, or chat as substitutes",
	} {
		if !strings.Contains(guidance, want) {
			t.Errorf("AGENTS.md lost ticket-first guidance %q", want)
		}
	}
}
