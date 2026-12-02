package safesync

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// Regression (#14090 slice 6): when .git is a file, the default receipt directory must
// be resolved through Git rather than joined onto <repo>/.git. The fixture is a real
// linked worktree made with `git worktree add` inside the test temp dir, so Git
// reports a git dir (<common>/worktrees/<name>) that differs from the common dir. The
// apply must succeed and leave its receipt under that linked git dir.
func TestConceptApplyDefaultReceiptDirInLinkedWorktree(t *testing.T) {
	main := t.TempDir()
	fx := newApplyRepo(t, main, applyRepoOptions{})

	linked := filepath.Join(t.TempDir(), "wt")
	git(t, main, "worktree", "add", "-q", "--detach", linked, fx.head)

	// The git dir Git itself reports must be the linked one, not the common .git.
	gitDir := strings.TrimSpace(gitOutput(t, linked, "rev-parse", "--git-dir"))
	if !filepath.IsAbs(gitDir) {
		gitDir = filepath.Join(linked, gitDir)
	}
	wantDir := filepath.Join(main, ".git", "worktrees", "wt")
	if !sameExistingDir(t, gitDir, wantDir) {
		t.Fatalf("git dir = %q, want linked dir %q", gitDir, wantDir)
	}
	if info, statErr := os.Stat(filepath.Join(linked, ".git")); statErr != nil || info.IsDir() {
		t.Fatalf("linked worktree must keep a .git file: stat err=%v", statErr)
	}

	in := fx.in
	in.Repo = linked
	receipt, err := NewPacketExecutor(ExecuteOptions{
		Repo:         linked,
		ConceptUnion: &in,
		ConceptApply: true,
	}).Execute(context.Background(), fx.packet(t))
	if err != nil {
		t.Fatalf("apply in linked worktree: %v", err)
	}
	if receipt == nil || receipt.Status != ExecuteStatusExecuted {
		t.Fatalf("want EXECUTED receipt, got %+v", receipt)
	}
	requireFile(t, linked, "docs/a.txt", "A2")

	rec := readApplyReceiptForTest(t, filepath.Join(wantDir, "fak-concept-union"))
	if rec.Status != conceptReceiptComplete {
		t.Fatalf("receipt status = %q, want complete", rec.Status)
	}
	if _, statErr := os.Stat(filepath.Join(main, ".git", "fak-concept-union")); statErr == nil {
		t.Fatal("receipt must not land in the common git dir")
	}
}

// sameExistingDir reports whether a and b name the same existing directory, comparing
// file identity so symlinked or 8.3 temp paths do not cause a false mismatch.
func sameExistingDir(t *testing.T, a, b string) bool {
	t.Helper()
	ia, err := os.Stat(a)
	if err != nil {
		t.Fatalf("stat %s: %v", a, err)
	}
	ib, err := os.Stat(b)
	if err != nil {
		t.Fatalf("stat %s: %v", b, err)
	}
	return os.SameFile(ia, ib)
}
