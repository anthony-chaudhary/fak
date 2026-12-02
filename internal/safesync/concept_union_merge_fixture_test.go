package safesync

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// applyRepo is a real repository for the concept apply path (#14090 slice 7).
//
//   - base is HEAD (ours) and holds docs/a.txt=a1 and docs/b.txt=b1.
//   - theirs is a commit on base that rewrites both files to A2 and B2.
//   - The plan covers both paths, so the apply takes theirs and writes A2 and B2.
//
// With extraInTheirs, theirs also adds docs/extra.txt, which the plan does not cover.
type applyRepo struct {
	dir    string
	head   string
	target string
	in     ConceptUnionInput
	// remote is a local bare repository named origin. It holds base on branch, so a
	// published merge is a fast-forward of the remote branch (#14090 slice 8).
	remote string
	branch string
}

type applyRepoOptions struct {
	initArgs      []string
	extraInTheirs bool
}

func newApplyRepo(t *testing.T, dir string, opts applyRepoOptions) applyRepo {
	t.Helper()
	git(t, dir, append([]string{"init", "-q"}, opts.initArgs...)...)
	git(t, dir, "config", "user.email", "fixture@example.invalid")
	git(t, dir, "config", "user.name", "fixture")
	write := func(rel, content string) {
		t.Helper()
		if err := os.MkdirAll(filepath.Join(dir, filepath.Dir(filepath.FromSlash(rel))), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, filepath.FromSlash(rel)), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	rev := func(r string) string { return strings.TrimSpace(gitOutput(t, dir, "rev-parse", r)) }
	tree := func(r string) string { return rev(r + "^{tree}") }

	write("docs/a.txt", "a1")
	write("docs/b.txt", "b1")
	git(t, dir, "add", "-A")
	git(t, dir, "commit", "-q", "-m", "base")
	base := rev("HEAD")

	// theirs: the edits (and, optionally, the uncovered extra file) on top of base.
	write("docs/a.txt", "A2")
	write("docs/b.txt", "B2")
	if opts.extraInTheirs {
		write("docs/extra.txt", "extra")
	}
	git(t, dir, "add", "-A")
	theirsTree := strings.TrimSpace(gitOutput(t, dir, "write-tree"))
	theirs := strings.TrimSpace(gitOutput(t, dir, "commit-tree", theirsTree, "-p", base, "-m", "theirs"))
	// Return the worktree and index to base so HEAD stays ours.
	write("docs/a.txt", "a1")
	write("docs/b.txt", "b1")
	if opts.extraInTheirs {
		if err := os.Remove(filepath.Join(dir, "docs", "extra.txt")); err != nil {
			t.Fatal(err)
		}
	}
	git(t, dir, "add", "-A")

	git(t, dir, "update-ref", "refs/heads/base", base)
	git(t, dir, "update-ref", "refs/heads/theirs", theirs)

	remote := filepath.Join(t.TempDir(), "remote.git")
	git(t, dir, "init", "-q", "--bare", remote)
	branch := strings.TrimSpace(gitOutput(t, dir, "symbolic-ref", "--short", "HEAD"))
	git(t, dir, "remote", "add", "origin", remote)
	git(t, dir, "push", "-q", "origin", "HEAD:refs/heads/"+branch)

	in := ConceptUnionInput{
		Repo:               dir,
		BaseRef:            "refs/heads/base",
		OursRef:            "HEAD",
		TheirsRef:          "refs/heads/theirs",
		ObservedBaseTree:   tree(base),
		ObservedOursTree:   tree("HEAD"),
		ObservedTheirsTree: tree(theirs),
		ObservedIndexTree:  strings.TrimSpace(gitOutput(t, dir, "write-tree")),
		Paths: []ConceptPathSpec{
			{Path: "docs/a.txt", Kind: ConceptSource},
			{Path: "docs/b.txt", Kind: ConceptSource},
		},
	}
	return applyRepo{dir: dir, head: base, target: theirs, in: in, remote: remote, branch: branch}
}

// packet is the reconciliation packet the apply binds to, generated from the repository's
// current state as the planner does. A concept packet is planned as
// semantic-conflict-review, which the concept path accepts (#14090 slice 9). Its LocalHead
// and DirtyPaths are read now, so the shared executor integrity gates see the same state.
func (r applyRepo) packet(t *testing.T) *ReconciliationPacket {
	t.Helper()
	dirty, err := workingTreeDirtyPaths(context.Background(), RealRunner, r.dir)
	if err != nil {
		t.Fatalf("packet dirty paths: %v", err)
	}
	return &ReconciliationPacket{
		TargetRef:   "refs/heads/theirs",
		TargetSHA:   r.target,
		LocalHead:   r.headSHA(t),
		DirtyPaths:  dirty,
		Disposition: DispositionSemanticConflictReview,
	}
}

// headSHA resolves the current HEAD of the fixture repository.
func (r applyRepo) headSHA(t *testing.T) string {
	t.Helper()
	return strings.TrimSpace(gitOutput(t, r.dir, "rev-parse", "HEAD"))
}
