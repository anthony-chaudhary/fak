package wavefuel

import (
	"bytes"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
)

// fak-test:runtime fast est=2s lane=default
func TestWiringAuditContract(t *testing.T) {
	t.Parallel()

	const importPath = "github.com/anthony-chaudhary/fak/internal/wavefuel"

	wd, err := os.Getwd()
	if err != nil {
		t.Fatalf("os.Getwd failed: %v", err)
	}
	repoRoot := filepath.Clean(filepath.Join(wd, "..", ".."))

	roots := []string{"cmd", "internal", "pkg", "platform", "examples", "tools"}
	for _, name := range roots {
		st, err := os.Stat(filepath.Join(repoRoot, name))
		if err != nil {
			if name == "cmd" || name == "internal" {
				t.Fatalf("required scan root %q is missing (%v); the wiring audit cannot run without it", name, err)
			}
			continue
		}
		if !st.IsDir() {
			t.Fatalf("scan root %q exists but is not a directory", name)
		}
	}

	var refs []string
	for _, name := range roots {
		root := filepath.Join(repoRoot, name)
		if _, err := os.Stat(root); err != nil {
			continue
		}
		err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if d.IsDir() {
				switch d.Name() {
				case "testdata", "vendor", ".git", "_scratch":
					return filepath.SkipDir
				}
				return nil
			}
			if !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
				return nil
			}
			rel, err := filepath.Rel(repoRoot, path)
			if err != nil {
				return err
			}
			rel = filepath.ToSlash(rel)
			if strings.HasPrefix(rel, "internal/wavefuel/") {
				return nil
			}
			data, err := os.ReadFile(path)
			if err != nil {
				return err
			}
			if bytes.Contains(data, []byte(importPath)) {
				refs = append(refs, rel)
			}
			return nil
		})
		if err != nil {
			t.Fatalf("walk of scan root %q failed: %v", name, err)
		}
	}
	sort.Strings(refs)

	docPath := filepath.Join(repoRoot, "internal", "wavefuel", "WIRING-AUDIT.md")
	doc, err := os.ReadFile(docPath)
	if err != nil {
		t.Fatalf("cannot read WIRING-AUDIT.md beside this test: %v; the executable contract has no record to check", err)
	}
	body := string(doc)

	if !strings.Contains(body, "debtwave2-internal-wavefuel") {
		t.Fatal("WIRING-AUDIT.md does not name ticket debtwave2-internal-wavefuel; restore the ticket meta line")
	}

	var verdicts []string
	for _, line := range strings.Split(body, "\n") {
		if strings.HasPrefix(line, "verdict:") {
			verdicts = append(verdicts, strings.TrimSpace(strings.TrimPrefix(line, "verdict:")))
		}
	}
	if len(verdicts) != 1 {
		t.Fatalf("WIRING-AUDIT.md must contain exactly one line starting with 'verdict:', found %d; the executable contract parses a single machine-readable verdict", len(verdicts))
	}
	switch verdicts[0] {
	case "ABSENT":
		if len(refs) != 0 {
			t.Fatalf("record says ABSENT but %d non-test .go file(s) now reference %s: %v. The wiring changed; flip WIRING-AUDIT.md to 'verdict: WIRED' and list these seam files.", len(refs), importPath, refs)
		}
	case "WIRED":
		if len(refs) == 0 {
			t.Fatal("record says WIRED but no non-test .go file outside internal/wavefuel references the import path; land the cmd/ seam or flip WIRING-AUDIT.md back to 'verdict: ABSENT'")
		}
		for _, ref := range refs {
			if !strings.Contains(body, ref) {
				t.Fatalf("record says WIRED but does not list seam file %q; add it to the seam list in WIRING-AUDIT.md", ref)
			}
		}
	default:
		t.Fatalf("WIRING-AUDIT.md verdict must be ABSENT or WIRED, got %q; fix the machine-readable line", verdicts[0])
	}
}
