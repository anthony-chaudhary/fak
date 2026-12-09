package treedoctor

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/workerworktree"
)

func TestDiagnoseAndSweepUnregisteredWorktreesOnDisk(t *testing.T) {
	main := t.TempDir()
	now := time.Date(2026, time.December, 9, 12, 0, 0, 0, time.UTC)
	old := now.Add(-2 * time.Hour)
	fresh := now.Add(-2 * time.Minute)

	wtBase := filepath.Join(main, ".worktrees")
	registered := filepath.Join(wtBase, "registered-wt")
	staleOrphan := filepath.Join(wtBase, "stale-orphan")
	staleEmpty := filepath.Join(wtBase, "stale-empty")
	youngOrphan := filepath.Join(wtBase, "young-orphan")
	liveLease := filepath.Join(wtBase, "live-lease-orphan")
	liveHeartbeat := filepath.Join(wtBase, "live-heartbeat-orphan")

	for _, dir := range []string{registered, staleOrphan, staleEmpty, youngOrphan, liveLease, liveHeartbeat} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	regularFile := filepath.Join(wtBase, "README.txt")
	if err := os.WriteFile(regularFile, []byte("keep\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	writeAt(t, filepath.Join(registered, "f.txt"), old)
	writeAt(t, filepath.Join(staleOrphan, "f.txt"), old)
	if err := workerworktree.WriteWorkerLease(staleOrphan, workerworktree.WorkerLease{
		PID:         9001,
		SessionID:   "dead",
		CreatedAt:   old,
		HeartbeatTS: old,
	}); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(filepath.Join(staleOrphan, workerworktree.WorkerLeaseFileName), old, old); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(staleOrphan, old, old); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(staleEmpty, old, old); err != nil {
		t.Fatal(err)
	}

	writeAt(t, filepath.Join(youngOrphan, "f.txt"), fresh)
	if err := os.Chtimes(youngOrphan, fresh, fresh); err != nil {
		t.Fatal(err)
	}

	writeAt(t, filepath.Join(liveLease, "f.txt"), old)
	if err := workerworktree.WriteWorkerLease(liveLease, workerworktree.WorkerLease{
		PID:         4242,
		SessionID:   "alive",
		CreatedAt:   old,
		HeartbeatTS: old,
	}); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(filepath.Join(liveLease, workerworktree.WorkerLeaseFileName), old, old); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(liveLease, old, old); err != nil {
		t.Fatal(err)
	}

	writeAt(t, filepath.Join(liveHeartbeat, "f.txt"), old)
	if err := workerworktree.WriteWorkerLease(liveHeartbeat, workerworktree.WorkerLease{
		PID:         9002,
		SessionID:   "fresh-hb",
		CreatedAt:   old,
		HeartbeatTS: fresh,
	}); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(filepath.Join(liveHeartbeat, workerworktree.WorkerLeaseFileName), old, old); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(liveHeartbeat, old, old); err != nil {
		t.Fatal(err)
	}

	git := &fakeGit{
		listOut:  listPorcelain([2]string{main, "aaaa"}, [2]string{registered, "bbbb"}),
		ancestor: map[string]bool{registered: false},
	}
	opts := Options{
		RepoRoot:     main,
		Now:          now,
		LiveWindow:   10 * time.Minute,
		ProcessAlive: func(pid int) bool { return pid == 4242 },
	}

	dryRep, dryActions := Sweep(context.Background(), git.run, opts, false)
	byPath := map[string]WorktreeState{}
	for _, w := range dryRep.Worktrees {
		byPath[w.Path] = w
	}

	if w := byPath[registered]; w.Unregistered {
		t.Fatalf("registered worktree must not be marked unregistered: %+v", w)
	}
	for _, p := range []string{staleOrphan, staleEmpty} {
		w, ok := byPath[p]
		if !ok || !w.Unregistered || !w.Prunable || w.Live {
			t.Fatalf("expected prunable unregistered residue for %s, got %+v (ok=%v)", p, w, ok)
		}
		if _, err := os.Stat(p); err != nil {
			t.Fatalf("dry-run must not remove %s: %v", p, err)
		}
	}
	for _, p := range []string{youngOrphan, liveLease, liveHeartbeat} {
		w, ok := byPath[p]
		if !ok || !w.Unregistered || w.Prunable || !w.Live {
			t.Fatalf("expected kept live unregistered dir for %s, got %+v (ok=%v)", p, w, ok)
		}
	}
	dryJoined := strings.Join(dryActions, "\n")
	if !strings.Contains(dryJoined, "would prune unregistered worktree residue "+staleOrphan) ||
		!strings.Contains(dryJoined, "would prune unregistered worktree residue "+staleEmpty) {
		t.Fatalf("missing dry-run actions for unregistered residue: %v", dryActions)
	}

	_, applyActions := Sweep(context.Background(), git.run, opts, true)
	applyJoined := strings.Join(applyActions, "\n")
	if !strings.Contains(applyJoined, "pruned unregistered worktree residue "+staleOrphan) ||
		!strings.Contains(applyJoined, "pruned unregistered worktree residue "+staleEmpty) {
		t.Fatalf("missing apply actions for unregistered residue: %v", applyActions)
	}
	for _, p := range []string{staleOrphan, staleEmpty} {
		if _, err := os.Stat(p); !os.IsNotExist(err) {
			t.Fatalf("apply should have removed %s, stat err=%v", p, err)
		}
	}
	for _, p := range []string{registered, youngOrphan, liveLease, liveHeartbeat, regularFile} {
		if _, err := os.Stat(p); err != nil {
			t.Fatalf("apply must preserve %s: %v", p, err)
		}
	}
}
