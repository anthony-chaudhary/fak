package safesync

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
)

// applyFixture is a two-path union where ours alone changed both files, so the plan
// is clean and take-ours for each path.
func applyFixture() ConceptUnionInput {
	return conceptInput(
		conceptFixture{Path: "docs/a.txt", Kind: ConceptSource, Base: conceptBlob("a1"), Ours: conceptBlob("A2"), Theirs: conceptBlob("a1")},
		conceptFixture{Path: "docs/b.txt", Kind: ConceptSource, Base: conceptBlob("b1"), Ours: conceptBlob("B2"), Theirs: conceptBlob("b1")},
	)
}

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
// union bytes into the worktree and marks the receipt complete. Nothing is committed.
func TestConceptApplyWritesCleanPlanThroughExecutor(t *testing.T) {
	repo, receiptDir := t.TempDir(), t.TempDir()
	in := applyFixture()
	receipt, err := applyExecutor(repo, receiptDir, &in, nil).Execute(context.Background(), &ReconciliationPacket{})
	if err != nil {
		t.Fatalf("apply: %v", err)
	}
	if receipt == nil || receipt.Status != ConceptStatusApplied {
		t.Fatalf("want APPLIED receipt, got %+v", receipt)
	}
	if receipt.Pushed || receipt.NewHEAD != "" {
		t.Fatalf("apply must not report a publish: %+v", receipt)
	}
	requireFile(t, repo, "docs/a.txt", "A2")
	requireFile(t, repo, "docs/b.txt", "B2")
	rec := readApplyReceiptForTest(t, receiptDir)
	if rec.Status != conceptReceiptComplete {
		t.Fatalf("receipt status = %q, want complete", rec.Status)
	}
}

// Regression: a write interrupted mid-apply leaves a durable in-progress receipt that
// records exactly which paths were applied. A rerun with unchanged inputs resumes and
// finishes without rewriting the applied path.
func TestConceptApplyResumesInterruptedReceipt(t *testing.T) {
	repo, receiptDir := t.TempDir(), t.TempDir()
	in := applyFixture()
	injected := errors.New("injected crash before b.txt")
	_, err := applyExecutor(repo, receiptDir, &in, func(p string) error {
		if p == "docs/b.txt" {
			return injected
		}
		return nil
	}).Execute(context.Background(), &ReconciliationPacket{})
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
	requireFile(t, repo, "docs/a.txt", "A2")
	if _, statErr := os.Stat(filepath.Join(repo, "docs", "b.txt")); !os.IsNotExist(statErr) {
		t.Fatalf("b.txt must not exist before its apply, stat err=%v", statErr)
	}

	// Sentinel: an applied path must not be rewritten on resume.
	if err := os.WriteFile(filepath.Join(repo, "docs", "a.txt"), []byte("SENTINEL"), 0o644); err != nil {
		t.Fatal(err)
	}
	in2 := applyFixture()
	receipt, err := applyExecutor(repo, receiptDir, &in2, nil).Execute(context.Background(), &ReconciliationPacket{})
	if err != nil || receipt == nil || receipt.Status != ConceptStatusApplied {
		t.Fatalf("resume: receipt=%+v err=%v", receipt, err)
	}
	requireFile(t, repo, "docs/a.txt", "SENTINEL")
	requireFile(t, repo, "docs/b.txt", "B2")
	if rec := readApplyReceiptForTest(t, receiptDir); rec.Status != conceptReceiptComplete {
		t.Fatalf("resumed receipt status = %q, want complete", rec.Status)
	}
}

// Regression: an interrupted receipt is not resumed when the inputs moved. The rerun
// refuses with a typed STALE_REF and writes nothing for the pending path.
func TestConceptApplyRefusesResumeWhenInputsMoved(t *testing.T) {
	repo, receiptDir := t.TempDir(), t.TempDir()
	in := applyFixture()
	_, _ = applyExecutor(repo, receiptDir, &in, func(p string) error {
		if p == "docs/b.txt" {
			return errors.New("injected")
		}
		return nil
	}).Execute(context.Background(), &ReconciliationPacket{})

	moved := applyFixture()
	conceptFake(moved).put("ours-tree", "docs/b.txt", conceptBlob("B3"))
	receipt, err := applyExecutor(repo, receiptDir, &moved, nil).Execute(context.Background(), &ReconciliationPacket{})
	if err == nil || receipt == nil || receipt.Status != ExecuteStatusRefused || receipt.Reason != string(RefuseStaleRef) {
		t.Fatalf("want REFUSED STALE_REF on moved inputs, got receipt=%+v err=%v", receipt, err)
	}
	if _, statErr := os.Stat(filepath.Join(repo, "docs", "b.txt")); !os.IsNotExist(statErr) {
		t.Fatalf("moved-input refusal must not write b.txt, stat err=%v", statErr)
	}
}
