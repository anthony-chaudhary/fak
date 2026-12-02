package safesync

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// Regression (#14090 slice 7): the clean apply is a real merge commit. HEAD's first
// parent is the pre-apply HEAD, its second parent is the target, and its tree holds the
// union bytes. The receipt records the merge SHA and a local readback, and the real
// index matches the new HEAD so the apply leaves no staged residue.
func TestConceptApplyCreatesMergeCommitWithBothParents(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	receipt, err := applyExecutor(fx.dir, t.TempDir(), &fx.in, nil).Execute(context.Background(), fx.packet(t))
	if err != nil {
		t.Fatalf("apply: %v", err)
	}
	merge := receipt.NewHEAD
	if merge == "" || merge == fx.head {
		t.Fatalf("apply must advance HEAD to a merge commit, got NewHEAD=%q", merge)
	}
	if got := strings.TrimSpace(gitOutput(t, fx.dir, "rev-parse", merge+"^1")); got != fx.head {
		t.Fatalf("first parent = %s, want pre-apply HEAD %s", got, fx.head)
	}
	if got := strings.TrimSpace(gitOutput(t, fx.dir, "rev-parse", merge+"^2")); got != fx.target {
		t.Fatalf("second parent = %s, want target %s", got, fx.target)
	}
	if got := strings.TrimSpace(gitOutput(t, fx.dir, "show", merge+":docs/a.txt")); got != "A2" {
		t.Fatalf("merge tree a.txt = %q, want A2", got)
	}
	if status := strings.TrimSpace(gitOutput(t, fx.dir, "status", "--porcelain")); status != "" {
		t.Fatalf("apply left residue in the index or worktree:\n%s", status)
	}
	if !receipt.LocalCommitsContained || !receipt.PeerBytesPreserved {
		t.Fatalf("local readback must hold: %+v", receipt)
	}
	if !receipt.Pushed || fx.remoteHead(t) != merge {
		t.Fatalf("concept merge must publish to the remote branch: pushed=%v", receipt.Pushed)
	}
}

// Regression (#14090 slice 7): peer dirty bytes outside the plan are byte-identical
// after the apply. The readback is recorded in the receipt, not assumed.
func TestConceptApplyPreservesPeerDirtyBytes(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	peer := filepath.Join(fx.dir, "notes", "peer.txt")
	if err := os.MkdirAll(filepath.Dir(peer), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(peer, []byte("peer wip\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	receipt, err := applyExecutor(fx.dir, t.TempDir(), &fx.in, nil).Execute(context.Background(), fx.packet(t))
	if err != nil {
		t.Fatalf("apply: %v", err)
	}
	if !receipt.PeerBytesPreserved {
		t.Fatalf("peer readback must be recorded as preserved: %+v", receipt)
	}
	requireFile(t, fx.dir, "notes/peer.txt", "peer wip\n")
}

// Regression (#14090 slice 7): the receipt temp file had a fixed name, so two writers
// or a leftover temp object at that name could collide. A directory squatting on the old
// name must not block the write, and the write leaves no temp file behind.
func TestConceptApplyReceiptTempNameIsUnique(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, conceptApplyReceiptFile)
	if err := os.Mkdir(path+".tmp", 0o755); err != nil {
		t.Fatal(err)
	}
	rec := conceptApplyReceipt{Schema: ConceptApplyReceiptSchema, Status: conceptReceiptProgress}
	if err := writeConceptApplyReceipt(path, rec); err != nil {
		t.Fatalf("receipt write must not depend on a fixed temp name: %v", err)
	}
	got := readApplyReceiptForTest(t, dir)
	if got.Status != conceptReceiptProgress {
		t.Fatalf("receipt status = %q", got.Status)
	}
	matches, err := filepath.Glob(filepath.Join(dir, "*.tmp*"))
	if err != nil {
		t.Fatal(err)
	}
	// The squatting directory is ours; no temp file from the write may remain beside it.
	for _, m := range matches {
		if m != path+".tmp" {
			t.Fatalf("temp file left behind: %s", m)
		}
	}
}
