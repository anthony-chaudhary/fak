package scorecard

import (
	"os"
	"path/filepath"
	"testing"
)

// writeCorpusFile creates rel under root with body, creating parent directories.
func writeCorpusFile(t *testing.T, root, rel, body string) {
	t.Helper()
	p := filepath.Join(root, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestHasSuffixGlobIsByteExact(t *testing.T) {
	cases := []struct {
		name, suffix string
		want         bool
	}{
		{"main.go", ".go", true},
		{"MAIN.GO", ".go", false},
		{"main.Go", ".go", false},
		{"main.go.bak", ".go", false},
		{"x.md", ".md", true},
		{"X.MD", ".md", false},
	}
	for _, c := range cases {
		if got := hasSuffixGlob(c.name, c.suffix); got != c.want {
			t.Errorf("hasSuffixGlob(%q, %q) = %v, want %v", c.name, c.suffix, got, c.want)
		}
	}
}

func TestLoadTreeIgnoresPeerScratchAndStateDirs(t *testing.T) {
	root := t.TempDir()
	writeCorpusFile(t, root, "internal/real/real.go", "package real\n\nvar zqxreal = 1\n")
	writeCorpusFile(t, root, "internal/.worktrees/lane/peer.go", "package peer\n\nvar zqxpeer = 1\n")
	writeCorpusFile(t, root, "internal/_scratch/tmp.go", "package tmp\n\nvar zqxscratch = 1\n")
	writeCorpusFile(t, root, "cmd/.fak/state.go", "package state\n\nvar zqxstate = 1\n")
	writeCorpusFile(t, root, "internal/real/UPPER.GO", "package real\n\nvar zqxupper = 1\n")
	writeCorpusFile(t, root, "docs/.worktrees/peer.md", "# zqxdocpeer\n")
	writeCorpusFile(t, root, "docs/real.md", "# zqxdocreal\n")

	tree := LoadTree(root)

	if !tree.InTree("zqxreal") {
		t.Errorf("production source symbol zqxreal not in tree")
	}
	for _, tok := range []string{"zqxpeer", "zqxscratch", "zqxstate", "zqxupper", "zqxdocpeer"} {
		if tree.InTree(tok) {
			t.Errorf("token %q from a skipped or non-.go path leaked into the tree", tok)
		}
	}
	if !tree.Structural["zqxdocreal"] {
		t.Errorf("doc heading token zqxdocreal missing from structural set")
	}
}

func TestLoadTreeIsDeterministicAcrossRepeatedLoads(t *testing.T) {
	root := t.TempDir()
	for _, f := range []string{"a/a.go", "a/b.go", "b/c.go"} {
		writeCorpusFile(t, root, "internal/"+f, "package p\n\nvar zqx"+filepath.Base(f)[:1]+" = 1\n")
	}
	writeCorpusFile(t, root, "internal/.worktrees/x/junk.go", "package j\n\nvar zqxjunk = 1\n")

	first := LoadTree(root)
	for i := 0; i < 3; i++ {
		again := LoadTree(root)
		if len(again.SymFiles) != len(first.SymFiles) {
			t.Fatalf("run %d: SymFiles size %d, want %d", i, len(again.SymFiles), len(first.SymFiles))
		}
		for tok, n := range first.SymFiles {
			if again.SymFiles[tok] != n {
				t.Fatalf("run %d: SymFiles[%q] = %d, want %d", i, tok, again.SymFiles[tok], n)
			}
		}
	}
	if first.InTree("zqxjunk") {
		t.Errorf("peer worktree symbol leaked into deterministic tree")
	}
}

func TestLoadTreeScansWorkspaceInsideSkippedAncestor(t *testing.T) {
	root := filepath.Join(t.TempDir(), ".worktrees", "ticket-lane")
	writeCorpusFile(t, root, "internal/real/real.go", "package real\n\nvar zqxlanereal = 1\n")
	writeCorpusFile(t, root, "internal/.worktrees/nested/peer.go", "package peer\n\nvar zqxlanepeer = 1\n")
	writeCorpusFile(t, root, "docs/real.md", "# zqxlanedoc\n")

	tree := LoadTree(root)

	if !tree.InTree("zqxlanereal") {
		t.Errorf("a workspace under .worktrees lost its own production source")
	}
	if !tree.Structural["zqxlanedoc"] {
		t.Errorf("a workspace under .worktrees lost its own doc headings")
	}
	if tree.InTree("zqxlanepeer") {
		t.Errorf("nested peer worktree leaked into the lane corpus")
	}
}
