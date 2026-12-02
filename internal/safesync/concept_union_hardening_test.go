package safesync

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// Regression (#14090 slice 7 review): an empty planned file hashes to the empty blob.
// The blob-id line must name it, and the object must exist in the repository. Git's
// stdin for hash-object is always an explicit reader, so an empty or nil payload never
// depends on the parent process's stdin.
func TestConceptIndexInfoEmptyPlannedFileHashesEmptyBlob(t *testing.T) {
	repo := t.TempDir()
	git(t, repo, "init", "-q")
	entries := []conceptApplyEntry{{Path: "docs/empty.txt", Action: ConceptTakeTheirs}}
	data := map[string][]byte{"docs/empty.txt": nil}

	index, err := conceptIndexInfo(repo, data, entries)
	if err != nil {
		t.Fatalf("index info with an empty planned file: %v", err)
	}
	const emptyBlob = "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
	want := "100644 " + emptyBlob + "\tdocs/empty.txt\n"
	if string(index) != want {
		t.Fatalf("index info = %q, want %q", index, want)
	}
	git(t, repo, "cat-file", "-e", emptyBlob)
}

// Regression (#14090 slice 7 review): an interrupted receipt whose head_sha starts with a
// dash must be refused before any git call, because git would parse it as an option.
// The receipt is produced by a real interrupted apply, then its head is tampered with.
func TestConceptApplyRefusesInterruptedReceiptWithDashedHead(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	receiptDir := t.TempDir()
	_, err := applyExecutor(fx.dir, receiptDir, &fx.in, func(p string) error {
		if p == "docs/b.txt" {
			return os.ErrDeadlineExceeded
		}
		return nil
	}).Execute(context.Background(), fx.packet(t))
	if err == nil {
		t.Fatal("injected failure must leave an interrupted receipt")
	}
	recPath := filepath.Join(receiptDir, conceptApplyReceiptFile)
	rec := readApplyReceiptForTest(t, receiptDir)
	if rec.Status != conceptReceiptProgress {
		t.Fatalf("receipt status = %q, want in-progress", rec.Status)
	}
	rec.Head = "--output=" + filepath.Join(receiptDir, "pwned")
	if err := writeConceptApplyReceipt(recPath, rec); err != nil {
		t.Fatal(err)
	}

	receipt, _ := applyExecutor(fx.dir, receiptDir, &fx.in, nil).Execute(context.Background(), fx.packet(t))
	if receipt == nil || receipt.Reason != string(RefuseUnresolved) {
		t.Fatalf("want %s refusal for a dashed head, got %+v", RefuseUnresolved, receipt)
	}
	if !strings.Contains(receipt.Detail, "invalid head") {
		t.Fatalf("refusal must name the invalid receipt field: %q", receipt.Detail)
	}
	if _, statErr := os.Stat(filepath.Join(receiptDir, "pwned")); statErr == nil {
		t.Fatal("a dashed head must never reach git as an option")
	}
	if fx.headSHA(t) != fx.head {
		t.Fatal("refused receipt must not move HEAD")
	}
	// a.txt was applied before the injected failure on b.txt, so its bytes stay as written.
	requireFile(t, fx.dir, "docs/a.txt", "A2")
}
