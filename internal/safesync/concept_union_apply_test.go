package safesync

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// applyExecutor builds the guarded executor with the apply opt-in bound to receiptDir.
func applyExecutor(repo, receiptDir string, in *ConceptUnionInput, fault func(string) error) *PacketExecutor {
	return NewPacketExecutor(ExecuteOptions{
		Repo:              repo,
		ConceptUnion:      in,
		ConceptApply:      true,
		ConceptReceiptDir: receiptDir,
		conceptApplyFault: fault,
	})
}

// Regression (#14090 slice 6): a clean plan with the explicit apply opt-in writes the
// union bytes into the worktree and marks the receipt complete.
// Slice 7: the write is committed as a real merge commit with both parents, and the
// receipt records the merge SHA and the local readback. Nothing is published.
func TestConceptApplyWritesCleanPlanThroughExecutor(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	receiptDir := t.TempDir()
	receipt, err := applyExecutor(fx.dir, receiptDir, &fx.in, nil).Execute(context.Background(), fx.packet())
	if err != nil {
		t.Fatalf("apply: %v", err)
	}
	if receipt == nil || receipt.Status != ConceptStatusApplied {
		t.Fatalf("want APPLIED receipt, got %+v", receipt)
	}
	if receipt.Pushed {
		t.Fatalf("apply must not report a publish: %+v", receipt)
	}
	requireFile(t, fx.dir, "docs/a.txt", "A2")
	requireFile(t, fx.dir, "docs/b.txt", "B2")
	rec := readApplyReceiptForTest(t, receiptDir)
	if rec.Status != conceptReceiptComplete {
		t.Fatalf("receipt status = %q, want complete", rec.Status)
	}
	if rec.MergeCommit == "" || rec.MergeCommit != receipt.NewHEAD {
		t.Fatalf("receipt merge commit %q must equal receipt NewHEAD %q", rec.MergeCommit, receipt.NewHEAD)
	}
}

// Regression: a write interrupted mid-apply leaves a durable in-progress receipt that
// records exactly which paths were applied. A rerun with unchanged inputs resumes and
// finishes without rewriting the applied path.
func TestConceptApplyResumesInterruptedReceipt(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	receiptDir := t.TempDir()
	injected := errors.New("injected crash before b.txt")
	_, err := applyExecutor(fx.dir, receiptDir, &fx.in, func(p string) error {
		if p == "docs/b.txt" {
			return injected
		}
		return nil
	}).Execute(context.Background(), fx.packet())
	if err == nil {
		t.Fatal("injected mid-apply failure must surface")
	}
	mid := readApplyReceiptForTest(t, receiptDir)
	if mid.Status != conceptReceiptProgress {
		t.Fatalf("interrupted receipt status = %q, want in-progress", mid.Status)
	}
	if !entryApplied(mid, "docs/a.txt") || entryApplied(mid, "docs/b.txt") {
		t.Fatalf("receipt must record a applied and b pending: %+v", mid.Entries)
	}
	if fx.headSHA(t) != fx.head {
		t.Fatal("an interrupted write must not move HEAD")
	}
	requireFile(t, fx.dir, "docs/a.txt", "A2")
	requireFile(t, fx.dir, "docs/b.txt", "b1")

	// Sentinel: an applied path must not be rewritten on resume.
	if err := os.WriteFile(filepath.Join(fx.dir, "docs", "a.txt"), []byte("SENTINEL"), 0o644); err != nil {
		t.Fatal(err)
	}
	receipt, err := applyExecutor(fx.dir, receiptDir, &fx.in, nil).Execute(context.Background(), fx.packet())
	if err != nil || receipt == nil || receipt.Status != ConceptStatusApplied {
		t.Fatalf("resume: receipt=%+v err=%v", receipt, err)
	}
	requireFile(t, fx.dir, "docs/a.txt", "SENTINEL")
	requireFile(t, fx.dir, "docs/b.txt", "B2")
	if rec := readApplyReceiptForTest(t, receiptDir); rec.Status != conceptReceiptComplete {
		t.Fatalf("resumed receipt status = %q, want complete", rec.Status)
	}
}

// Regression: an interrupted receipt is not resumed when the inputs moved. The rerun
// refuses with a typed STALE_REF and writes nothing for the pending path.
func TestConceptApplyRefusesResumeWhenInputsMoved(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	receiptDir := t.TempDir()
	_, _ = applyExecutor(fx.dir, receiptDir, &fx.in, func(p string) error {
		if p == "docs/b.txt" {
			return errors.New("injected")
		}
		return nil
	}).Execute(context.Background(), fx.packet())

	// Ours moves after the interrupted apply: a new commit on HEAD.
	if err := os.WriteFile(filepath.Join(fx.dir, "docs", "a.txt"), []byte("A3"), 0o644); err != nil {
		t.Fatal(err)
	}
	git(t, fx.dir, "commit", "-q", "-am", "ours moved")
	receipt, err := applyExecutor(fx.dir, receiptDir, &fx.in, nil).Execute(context.Background(), fx.packet())
	if err == nil || receipt == nil || receipt.Status != ExecuteStatusRefused || receipt.Reason != string(RefuseStaleRef) {
		t.Fatalf("want REFUSED STALE_REF on moved inputs, got receipt=%+v err=%v", receipt, err)
	}
	requireFile(t, fx.dir, "docs/b.txt", "b1")
}

// Regression (slice 7): a planned path with uncommitted peer edits is refused with
// DIRTY_WRITE_OVERLAP before any write, and HEAD does not move.
func TestConceptApplyRefusesDirtyPlannedPath(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	receiptDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(fx.dir, "docs", "a.txt"), []byte("peer edit"), 0o644); err != nil {
		t.Fatal(err)
	}
	receipt, err := applyExecutor(fx.dir, receiptDir, &fx.in, nil).Execute(context.Background(), fx.packet())
	if err == nil || receipt == nil || receipt.Reason != ReasonDirtyWriteOverlap {
		t.Fatalf("want DIRTY_WRITE_OVERLAP refusal, got receipt=%+v err=%v", receipt, err)
	}
	if fx.headSHA(t) != fx.head {
		t.Fatal("refusal must not move HEAD")
	}
	requireFile(t, fx.dir, "docs/a.txt", "peer edit")
}

// Regression (slice 7): theirs changes a path the plan does not cover. A merge commit
// would silently drop that change, so the apply refuses before any write.
func TestConceptApplyRefusesTheirsChangeOutsidePlan(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{extraInTheirs: true})
	receiptDir := t.TempDir()
	receipt, err := applyExecutor(fx.dir, receiptDir, &fx.in, nil).Execute(context.Background(), fx.packet())
	if err == nil || receipt == nil || receipt.Reason != string(RefuseOutsidePlan) {
		t.Fatalf("want %s refusal, got receipt=%+v err=%v", RefuseOutsidePlan, receipt, err)
	}
	if fx.headSHA(t) != fx.head {
		t.Fatal("refusal must not move HEAD")
	}
	requireFile(t, fx.dir, "docs/a.txt", "a1")
	if !strings.Contains(receipt.Detail, "docs/extra.txt") {
		t.Fatalf("refusal must name the uncovered path: %q", receipt.Detail)
	}
}

// Regression (slice 7): the concept apply path runs no build or test witness and commit
// verification waivers are not wired into the safesync packet path, so a packet that
// requires witnesses is
// refused before any write or push rather than reporting unrun checks as passed.
func TestConceptApplyRefusesUnacknowledgedVerificationDebt(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	receiptDir := t.TempDir()
	packet := fx.packet()
	packet.RequiredWitnesses = []string{"build check", "tests"}
	receipt, err := applyExecutor(fx.dir, receiptDir, &fx.in, nil).Execute(context.Background(), packet)
	if err == nil || receipt == nil || receipt.Reason != string(RefuseVerificationDebt) {
		t.Fatalf("want %s refusal, got receipt=%+v err=%v", RefuseVerificationDebt, receipt, err)
	}
	if fx.headSHA(t) != fx.head {
		t.Fatal("debt refusal must not move HEAD")
	}
	requireFile(t, fx.dir, "docs/a.txt", "a1")
	if _, statErr := os.Stat(receiptDir + string(filepath.Separator) + conceptApplyReceiptFile); statErr == nil {
		t.Fatal("debt refusal must write no apply receipt")
	}
}

// Regression (#14090 slice 6): a fault on the first path fires before any write, so the
// in-progress receipt must already exist on disk. A receipt written only after the first
// write would be missing here, and a crash could then leave bytes with no record.
func TestConceptApplyRecordsReceiptBeforeFirstWrite(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	receiptDir := t.TempDir()
	_, err := applyExecutor(fx.dir, receiptDir, &fx.in, func(p string) error {
		if p == "docs/a.txt" {
			return errors.New("injected crash before a.txt")
		}
		return nil
	}).Execute(context.Background(), fx.packet())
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
	requireFile(t, fx.dir, "docs/a.txt", "a1")
}
