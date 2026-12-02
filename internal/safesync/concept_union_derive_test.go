package safesync

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// Regression (slice 4a): trees come from refs, never from the caller. A caller
// observation that disagrees with the ref refuses, an unknown ref is unresolved,
// and a union with no reader bound refuses instead of trusting caller input.
func TestConceptUnionDerivesTreesFromRefs(t *testing.T) {
	t.Run("ref moved to a different tree than the packet observed", func(t *testing.T) {
		in := conceptInput()
		conceptFake(in).refs["ours"] = "moved-tree"
		_, err := PlanConceptUnion(in)
		requireRefusal(t, err, RefuseStaleRef)
	})
	t.Run("observed base tree disagrees with the base ref", func(t *testing.T) {
		in := conceptInput()
		in.ObservedBaseTree = "forged-tree"
		_, err := PlanConceptUnion(in)
		requireRefusal(t, err, RefuseStaleRef)
	})
	t.Run("unknown ref name is unresolved", func(t *testing.T) {
		in := conceptInput()
		in.TheirsRef = "no-such-ref"
		_, err := PlanConceptUnion(in)
		requireRefusal(t, err, RefuseUnresolved)
	})
	t.Run("no reader and no repository bound refuses", func(t *testing.T) {
		in := conceptInput()
		in.Git = nil
		_, err := PlanConceptUnion(in)
		requireRefusal(t, err, RefuseUnresolved)
	})
	t.Run("blob bytes come from the derived tree", func(t *testing.T) {
		in := conceptInput(conceptFixture{Path: "corpus/b.txt", Kind: ConceptSource,
			Base: conceptBlob("B\n"), Ours: conceptBlob("B\n"), Theirs: conceptBlob("B2\n")})
		plan, err := PlanConceptUnion(in)
		if err != nil {
			t.Fatalf("PlanConceptUnion: %v", err)
		}
		if r := findResolution(t, plan, "corpus/b.txt"); string(r.Data) != "B2\n" {
			t.Fatalf("bytes not read from theirs tree: %+v", r)
		}
	})
}

// Native witness: a real repository. The planner resolves refs with rev-parse,
// reads blobs with ls-tree and cat-file, and derives the index with write-tree.
func TestConceptUnionReadsGitRepositoryNatively(t *testing.T) {
	dir := t.TempDir()
	git(t, dir, "init", "-q")
	// CI runners have no global git identity; pin one so fixture commits never depend on the host.
	git(t, dir, "config", "user.name", "test")
	git(t, dir, "config", "user.email", "test@example.com")
	git(t, dir, "config", "commit.gpgsign", "false")
	commitFile := func(content string) string {
		t.Helper()
		if err := os.WriteFile(filepath.Join(dir, "corpus.txt"), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
		git(t, dir, "add", "corpus.txt")
		git(t, dir, "commit", "-q", "-m", "fixture "+strings.TrimSpace(content))
		return strings.TrimSpace(gitOutput(t, dir, "rev-parse", "HEAD"))
	}
	baseSHA := commitFile("base\n")
	oursSHA := commitFile("ours\n")
	git(t, dir, "update-ref", "refs/heads/base", baseSHA)
	git(t, dir, "update-ref", "refs/heads/ours", oursSHA)
	git(t, dir, "update-ref", "refs/heads/theirs", baseSHA)
	// Leave the index and worktree at the base content, so theirs is unchanged there.
	git(t, dir, "checkout", "-q", baseSHA)

	tree := func(rev string) string { return strings.TrimSpace(gitOutput(t, dir, "rev-parse", rev+"^{tree}")) }
	index := strings.TrimSpace(gitOutput(t, dir, "write-tree"))
	in := ConceptUnionInput{
		Repo:               dir,
		BaseRef:            "refs/heads/base",
		OursRef:            "refs/heads/ours",
		TheirsRef:          "refs/heads/theirs",
		ObservedBaseTree:   tree("base"),
		ObservedOursTree:   tree("ours"),
		ObservedTheirsTree: tree("theirs"),
		ObservedIndexTree:  index,
		Paths:              []ConceptPathSpec{{Path: "corpus.txt", Kind: ConceptSource}},
	}

	plan, err := PlanConceptUnion(in)
	if err != nil {
		t.Fatalf("native union refused: %v", err)
	}
	if r := findResolution(t, plan, "corpus.txt"); r.Action != ConceptTakeOurs || string(r.Data) != "ours\n" {
		t.Fatalf("native bytes wrong: %+v", r)
	}

	// Moving the ours ref after the packet was read must refuse, not trust the old observation.
	git(t, dir, "update-ref", "refs/heads/ours", baseSHA)
	_, err = PlanConceptUnion(in)
	requireRefusal(t, err, RefuseStaleRef)
}
