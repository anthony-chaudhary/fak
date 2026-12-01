package managedocs

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestCanonicalManageFrontDoor(t *testing.T) {
	if os.Getenv("FAK_ADVISORY_PINS") != "1" {
		t.Skip("advisory pin, not a ci-fast gate: retained guard-occurrence ledger churns on every doc rewrite; run with FAK_ADVISORY_PINS=1 (docs/ci/test-pruning-2026-12-01.md)")
	}
	root := filepath.Clean(filepath.Join("..", ".."))
	if err := Audit(root); err != nil {
		t.Fatal(err)
	}
}

func TestDocumentScannerConfigurationAcceptsLongGeneratedLine(t *testing.T) {
	longLine := strings.Repeat("x", 128*1024)
	root := t.TempDir()
	if err := os.MkdirAll(filepath.Join(root, "docs"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(root, "examples"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "README.md"), []byte("ok\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "docs", "long.txt"), []byte(longLine+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	// RetainedOccurrences belongs to the real repository, so reaching stale-entry
	// validation proves the long line was scanned without Scanner's token error.
	err := Audit(root)
	if err == nil || strings.Contains(err.Error(), "token too long") {
		t.Fatalf("Audit() error = %v, want post-scan stale-entry findings", err)
	}
}

func TestAuditRejectsUnclassifiedGuardExample(t *testing.T) {
	root := t.TempDir()
	if err := os.MkdirAll(filepath.Join(root, "docs"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(root, "examples"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "README.md"), []byte("run `fak guard claude`\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	err := Audit(root)
	if err == nil || !strings.Contains(err.Error(), "README.md:1: unclassified") {
		t.Fatalf("Audit() error = %v, want unclassified occurrence", err)
	}
}

func TestCurrentGuardPosturesAreClassified(t *testing.T) {
	want := map[string]string{
		"docs/cli/verbs.md":                        "also append automatically",
		"docs/cli-reference.md":                    "fak guard [flags]",
		"docs/generated/disambiguation-index.json": "optionally wraps it with fak guard",
		"docs/integrations/session-new.md":         "always starts behind `fak guard`",
		"docs/notes/graft-study-2026-08-18.md":     "`fak guard` registers capability",
		"docs/response-profiles.md":                "external harness through `fak guard`",
	}
	for path, fragment := range want {
		found := false
		for _, retained := range RetainedOccurrences {
			if retained.Path == path && strings.Contains(retained.Line, fragment) {
				found = true
				break
			}
		}
		if !found {
			t.Errorf("%s guard posture containing %q is not classified", path, fragment)
		}
	}
}

// Operator approval/revocation examples are retained documentation, not harness
// launch entry points. Keep their classification exact rather than broadening
// the scanner or admitting arbitrary guard commands.
func TestOperatorApprovalOccurrencesAreClassified(t *testing.T) {
	want := []struct{ path, line string }{
		{"docs/README-legacy.md", "  exact refused call with `fak guard allow --approve` (the agent cannot approve"},
		{"docs/integrations/openai-codex.md", "fak guard allow --user --approve ap-0123456789ab"},
		{"docs/integrations/openai-codex.md", "fak guard allow --user --approve --remove ap-0123456789ab"},
		{"docs/notes/GUARD-OPERATOR-APPROVAL-2026-10-23.md", "fak guard allow --user --approve ap-0123456789ab"},
	}
	for _, occurrence := range want {
		count := 0
		for _, retained := range RetainedOccurrences {
			if retained.Path == occurrence.path && retained.Line == occurrence.line {
				count++
			}
		}
		if count != 1 {
			t.Errorf("%s: exact operator example %q has %d classifications, want 1", occurrence.path, occurrence.line, count)
		}
	}
	for _, retained := range RetainedOccurrences {
		if retained.Path == "docs/integrations/openai-codex.md" && retained.Line == "kernel verdict. `default_open`, `fak guard allow`, and confirmation tokens do not" {
			t.Error("removed operator-approval wording remains in the occurrence inventory")
		}
	}
}

// writeScanRoot builds a temp repo root with README.md, docs/, and examples/,
// writing each rel->content pair. Audit's stale-entry findings are expected
// here (RetainedOccurrences belongs to the real repo), so tests assert only on
// unclassified-occurrence findings.
func writeScanRoot(t *testing.T, files map[string]string) string {
	t.Helper()
	root := t.TempDir()
	for _, dir := range []string{"docs", "examples"} {
		if err := os.MkdirAll(filepath.Join(root, dir), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(root, "README.md"), []byte("ok\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	for rel, content := range files {
		path := filepath.Join(root, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return root
}

func TestReleaseNoteGuardSubjectIsExempt(t *testing.T) {
	root := writeScanRoot(t, map[string]string{
		"docs/releases/v0.62.0.md": "- fix(guard): cleaned subject mentions fak guard verbatim\n",
	})
	err := Audit(root)
	if err != nil && strings.Contains(err.Error(), "docs/releases/v0.62.0.md") {
		t.Fatalf("Audit() error = %v, want versioned release note exempt", err)
	}
}

func TestNonReleaseDocGuardLineStillFails(t *testing.T) {
	root := writeScanRoot(t, map[string]string{
		"docs/other.md": "run `fak guard claude`\n",
	})
	err := Audit(root)
	if err == nil || !strings.Contains(err.Error(), "docs/other.md:1: unclassified") {
		t.Fatalf("Audit() error = %v, want unclassified docs/other.md occurrence", err)
	}
}

func TestReleaseNoteNearMissPathStillFails(t *testing.T) {
	root := writeScanRoot(t, map[string]string{
		"docs/releases/notes.md": "run `fak guard claude`\n",
	})
	err := Audit(root)
	if err == nil || !strings.Contains(err.Error(), "docs/releases/notes.md:1: unclassified") {
		t.Fatalf("Audit() error = %v, want unclassified docs/releases/notes.md occurrence", err)
	}
}
