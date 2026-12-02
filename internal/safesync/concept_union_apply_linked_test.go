package safesync

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
)

// Regression (#14090 slice 6): a fault on the first path fires before any write, so
// the in-progress receipt must already exist on disk. A receipt written only after the
// first write would be missing here, and a crash could then leave bytes with no record.
func TestConceptApplyRecordsReceiptBeforeFirstWrite(t *testing.T) {
	repo, receiptDir := t.TempDir(), t.TempDir()
	in := applyFixture()
	_, err := applyExecutor(repo, receiptDir, &in, func(p string) error {
		if p == "docs/a.txt" {
			return errors.New("injected crash before a.txt")
		}
		return nil
	}).Execute(context.Background(), &ReconciliationPacket{})
	if err == nil {
		t.Fatal("injected failure before the first write must surface")
	}
	rec := readApplyReceiptForTest(t, receiptDir)
	if rec.Status != conceptReceiptProgress {
		t.Fatalf("receipt status = %q, want in-progress", rec.Status)
	}
	if entryApplied(rec, "docs/a.txt") || entryApplied(rec, "docs/b.txt") {
		t.Fatalf("no path may be marked applied before the first write: %+v", rec.Entries)
	}
	if _, statErr := os.Stat(filepath.Join(repo, "docs", "a.txt")); !os.IsNotExist(statErr) {
		t.Fatalf("a.txt must not exist before its apply, stat err=%v", statErr)
	}
}

// Regression (#14090 slice 6): in a linked worktree .git is a file, so the default
// receipt directory must be resolved through Git rather than joined onto <repo>/.git.
// The apply must succeed and leave its receipt under the real git directory.
func TestConceptApplyDefaultReceiptDirInLinkedWorktree(t *testing.T) {
	main := t.TempDir()
	gitDir := filepath.Join(main, ".git")
	for _, d := range []string{"objects", "refs"} {
		if err := os.MkdirAll(filepath.Join(gitDir, d), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(gitDir, "HEAD"), []byte("ref: refs/heads/main\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	linkedGit := filepath.Join(gitDir, "worktrees", "wt")
	if err := os.MkdirAll(linkedGit, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(linkedGit, "HEAD"), []byte("ref: refs/heads/main\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(linkedGit, "commondir"), []byte("../..\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	linked := t.TempDir()
	if err := os.WriteFile(filepath.Join(linked, ".git"), []byte("gitdir: "+filepath.ToSlash(linkedGit)+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	in := applyFixture()
	exec := NewPacketExecutor(ExecuteOptions{
		Repo:         linked,
		ConceptUnion: &in,
		ConceptApply: true,
	})
	receipt, err := exec.Execute(context.Background(), &ReconciliationPacket{})
	if err != nil {
		t.Fatalf("apply in linked worktree: %v", err)
	}
	if receipt == nil || receipt.Status != ConceptStatusApplied {
		t.Fatalf("want APPLIED receipt, got %+v", receipt)
	}
	requireFile(t, linked, "docs/a.txt", "A2")
	rec := readApplyReceiptForTest(t, filepath.Join(linkedGit, "fak-concept-union"))
	if rec.Status != conceptReceiptComplete {
		t.Fatalf("receipt status = %q, want complete", rec.Status)
	}
}
