package agentsindex

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

func TestOperatorResponseGuidance(t *testing.T) {
	root := guidanceRoot(t)
	read := func(name string) string {
		t.Helper()
		raw, err := os.ReadFile(filepath.Join(root, name))
		if err != nil {
			t.Fatal(err)
		}
		return strings.ReplaceAll(string(raw), "\r\n", "\n")
	}

	agents := read("AGENTS.md")
	gemini := read("GEMINI.md")
	limit := regexp.MustCompile(`(?i)(?:\b(?:at most|under|within|up to|fewer than|no more than)\s+|[<≤]\s*)(?:[0-9]+|one|two|three|four|five|six|seven|eight|nine|ten)\s+lines\b`)
	limits := limit.FindAllString(agents, -1)
	if len(limits) != 1 || limits[0] != "at most three lines" {
		t.Fatalf("AGENTS.md should own exactly one three-line operator response limit, got %q", limits)
	}

	const guidance = "Ordinary operator replies use at most three lines."
	if !strings.Contains(agents, "\n"+guidance) ||
		!strings.Contains(agents, "Link requested artifacts, transcripts, or correctness-critical detail.") {
		t.Error("AGENTS.md should state the universal limit and routes for requested detail")
	}
	if !strings.Contains(gemini, "follow the operator response guidance in [`AGENTS.md`](AGENTS.md)") {
		t.Error("GEMINI.md should reference the canonical operator response guidance")
	}
	if limits := limit.FindAllString(gemini, -1); len(limits) != 0 {
		t.Errorf("GEMINI.md should not declare a response limit, got %q", limits)
	}
}
