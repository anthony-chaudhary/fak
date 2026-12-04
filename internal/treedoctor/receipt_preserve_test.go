package treedoctor

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestSweepPreservesReceiptsBeforeWorktreeRemove(t *testing.T) {
	main := t.TempDir()
	mergedDir := filepath.Join(main, "wt-merged")
	receiptDir := filepath.Join(mergedDir, ".fak", "receipts")
	if err := os.MkdirAll(receiptDir, 0o755); err != nil {
		t.Fatal(err)
	}
	old := time.Now().Add(-time.Hour)
	writeAt(t, filepath.Join(mergedDir, "f"), old)
	if err := os.WriteFile(filepath.Join(receiptDir, "task-receipt.json"), []byte(`{"ok":true}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(filepath.Join(receiptDir, "task-receipt.json"), old, old); err != nil {
		t.Fatal(err)
	}

	f := &fakeGit{
		listOut: listPorcelain(
			[2]string{main, "aaaa"},
			[2]string{mergedDir, "bbbb"},
		),
		ancestor: map[string]bool{mergedDir: true},
	}

	_, actions := Sweep(context.Background(), f.run, Options{RepoRoot: main, Now: time.Now()}, true)
	if len(actions) == 0 {
		t.Fatal("expected Sweep to prune merged worktree")
	}
	got, err := os.ReadFile(filepath.Join(main, ".fak", "receipts", "task-receipt.json"))
	if err != nil || string(got) != `{"ok":true}` {
		t.Fatalf("expected preserved receipt at repo root, got %q err=%v", got, err)
	}
}
