package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"
)

// fak-test:runtime fast est=300ms lane=default
func TestGitIgnoredPathUnderMissingParentDir(t *testing.T) {
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git not on PATH")
	}
	root := t.TempDir()
	if out, err := exec.Command("git", "init", "-q", root).CombinedOutput(); err != nil {
		t.Fatalf("git init: %v: %s", err, out)
	}
	if err := os.MkdirAll(filepath.Join(root, "docs"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, ".gitignore"), []byte("docs/_audits/\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		rel  string
		want bool
	}{
		{"docs/_audits/x.md", true},
		{"docs/_audits/newsub/x.md", true},
		{"docs/tracked.md", false},
		{"docs/newdir/x.md", false},
	}
	for _, c := range cases {
		abs := filepath.ToSlash(filepath.Join(root, filepath.FromSlash(c.rel)))
		if got := gitIgnoredPathWithin(abs, 30*time.Second); got != c.want {
			t.Errorf("gitIgnoredPath(%s) = %v, want %v", c.rel, got, c.want)
		}
	}
}
