package workerworktree

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestPreserveWorktreeReceiptsMovesReceiptsAndSkipsScratch(t *testing.T) {
	root := t.TempDir()
	wt := filepath.Join(root, ".worktrees", "ticket-123")
	past := time.Now().Add(-48 * time.Hour).Truncate(time.Second)

	plant := func(rel, body string) string {
		p := filepath.Join(wt, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatalf("mkdir %s: %v", p, err)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatalf("write %s: %v", p, err)
		}
		if err := os.Chtimes(p, past, past); err != nil {
			t.Fatalf("chtimes %s: %v", p, err)
		}
		return p
	}

	r1 := plant(".fak/receipts/task-1-receipt.json", `{"ok":true}`)
	r2 := plant(".fak/handoff/lane-1.json", `{"lane":"1"}`)
	r3 := plant(".fak/test-executions/run-1.json", `{"passed":true}`)
	r4 := plant(".fak/runs/123/landed.json", `{"landed":true}`)
	scratch := plant(".fak/runs/123/scratch/big.bin", "scratch-bytes")

	res, err := PreserveWorktreeReceipts(root, wt)
	if err != nil {
		t.Fatalf("PreserveWorktreeReceipts: %v", err)
	}
	if res.Moved != 4 {
		t.Fatalf("Moved = %d, want 4 (res=%+v)", res.Moved, res)
	}

	for _, rel := range []string{
		".fak/receipts/task-1-receipt.json",
		".fak/handoff/lane-1.json",
		".fak/test-executions/run-1.json",
		".fak/runs/123/landed.json",
	} {
		dst := filepath.Join(root, filepath.FromSlash(rel))
		info, err := os.Stat(dst)
		if err != nil {
			t.Fatalf("expected %s at root: %v", rel, err)
		}
		if info.ModTime().Sub(past).Abs() > 2*time.Second {
			t.Fatalf("mtime not preserved for %s: got %v want %v", rel, info.ModTime(), past)
		}
	}

	for _, src := range []string{r1, r2, r3, r4} {
		if _, err := os.Stat(src); !os.IsNotExist(err) {
			t.Fatalf("expected source %s to be removed, err=%v", src, err)
		}
	}
	if _, err := os.Stat(scratch); err != nil {
		t.Fatalf("expected scratch %s to remain untouched in worktree, err=%v", scratch, err)
	}
}

func TestPreserveWorktreeReceiptsCollisionNonDestructive(t *testing.T) {
	root := t.TempDir()
	wt := filepath.Join(root, ".worktrees", "ticket-456")

	rootReceipts := filepath.Join(root, ".fak", "receipts")
	wtReceipts := filepath.Join(wt, ".fak", "receipts")
	if err := os.MkdirAll(rootReceipts, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(wtReceipts, 0o755); err != nil {
		t.Fatal(err)
	}

	if err := os.WriteFile(filepath.Join(rootReceipts, "same.json"), []byte("same"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(wtReceipts, "same.json"), []byte("same"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(rootReceipts, "diff.json"), []byte("root-version"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(wtReceipts, "diff.json"), []byte("wt-version"), 0o644); err != nil {
		t.Fatal(err)
	}

	res, err := PreserveWorktreeReceipts(root, wt)
	if err != nil {
		t.Fatalf("PreserveWorktreeReceipts: %v", err)
	}
	if res.SkippedIdentical != 1 || res.Moved != 1 {
		t.Fatalf("got %+v, want Moved=1 SkippedIdentical=1", res)
	}

	gotRoot, err := os.ReadFile(filepath.Join(rootReceipts, "diff.json"))
	if err != nil || string(gotRoot) != "root-version" {
		t.Fatalf("root diff.json clobbered: %q err=%v", gotRoot, err)
	}
	gotAlt, err := os.ReadFile(filepath.Join(rootReceipts, "diff.from-ticket-456.json"))
	if err != nil || string(gotAlt) != "wt-version" {
		t.Fatalf("expected sibling diff.from-ticket-456.json, got %q err=%v", gotAlt, err)
	}
}
