package workerworktree

import (
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"
)

func TestColdReapListScansNoGitWorkerResidue(t *testing.T) {
	wtRoot := t.TempDir()
	now := time.Date(2026, time.December, 9, 12, 0, 0, 0, time.UTC)
	floor := 30 * time.Minute
	old := now.Add(-2 * time.Hour)
	young := now.Add(-5 * time.Minute)

	registered := coldTempWorktree(t, wtRoot, "cmd", "100", 2*time.Hour, now)
	if err := os.WriteFile(filepath.Join(registered, ".git"), []byte("gitdir: /repo/.git/worktrees/cmd\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(registered, old, old); err != nil {
		t.Fatal(err)
	}

	staleNoGit := coldTempWorktree(t, wtRoot, "docs", "111", 2*time.Hour, now)
	staleFile := filepath.Join(staleNoGit, "partial.txt")
	if err := os.WriteFile(staleFile, []byte("residue"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(staleFile, old, old); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(staleNoGit, old, old); err != nil {
		t.Fatal(err)
	}

	youngNoGit := coldTempWorktree(t, wtRoot, "docs", "222", 5*time.Minute, now)
	if err := os.Chtimes(youngNoGit, young, young); err != nil {
		t.Fatal(err)
	}

	liveLockNoGit := coldTempWorktree(t, wtRoot, "docs", "333", 2*time.Hour, now)
	lockPath := prepareLockPath(liveLockNoGit)
	if err := os.MkdirAll(filepath.Dir(lockPath), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(lockPath, []byte(strconv.Itoa(4242)+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	liveOwnerNoGit := coldTempWorktree(t, wtRoot, "docs", "444", 2*time.Hour, now)
	if err := writeOwnerStamp(liveOwnerNoGit, OwnerStamp{PID: 4242, LeaseID: "resolve-docs", CreatedAt: old}); err != nil {
		t.Fatal(err)
	}

	withGitMarker := coldTempWorktree(t, wtRoot, "docs", "555", 2*time.Hour, now)
	if err := os.WriteFile(filepath.Join(withGitMarker, ".git"), []byte("gitdir: /other\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(withGitMarker, old, old); err != nil {
		t.Fatal(err)
	}

	g := newFakeGit().reply("worktree", 0, "worktree "+registered+"\n").reply("status", 0, "")
	alive := func(pid int) bool { return pid == 4242 }
	plan := ColdReapListWithOptions("/repo", g.run, now, floor, func(string) bool { return false }, ColdReapOptions{
		WorktreeRoot: wtRoot,
		ProcessAlive: alive,
	})

	byPath := map[string]ColdWorktree{}
	for _, c := range plan {
		byPath[filepath.Clean(c.Path)] = c
	}
	if _, exists := byPath[filepath.Clean(withGitMarker)]; exists {
		t.Fatalf("unregistered dir with .git must not be classified as no-.git residue: %+v", byPath[filepath.Clean(withGitMarker)])
	}
	if c, ok := byPath[filepath.Clean(registered)]; !ok || c.NoGitResidue {
		t.Fatalf("registered worktree misclassified: %+v (ok=%v)", c, ok)
	}
	if c, ok := byPath[filepath.Clean(staleNoGit)]; !ok || !c.NoGitResidue || !c.Eligible {
		t.Fatalf("stale no-.git residue must be eligible: %+v (ok=%v)", c, ok)
	}
	if c, ok := byPath[filepath.Clean(youngNoGit)]; !ok || !c.NoGitResidue || c.Eligible {
		t.Fatalf("young no-.git residue must be kept: %+v (ok=%v)", c, ok)
	}
	if c, ok := byPath[filepath.Clean(liveLockNoGit)]; !ok || !c.NoGitResidue || c.Eligible {
		t.Fatalf("live-lock no-.git residue must be kept: %+v (ok=%v)", c, ok)
	}
	if c, ok := byPath[filepath.Clean(liveOwnerNoGit)]; !ok || !c.NoGitResidue || c.Eligible {
		t.Fatalf("live-owner no-.git residue must be kept: %+v (ok=%v)", c, ok)
	}

	dryRes := ReapColdNoGitResidue(staleNoGit, now, floor, func(string) bool { return false }, alive, false)
	if !dryRes.OK || dryRes.Removed {
		t.Fatalf("dry-run reap unexpected result: %+v", dryRes)
	}
	if _, err := os.Stat(staleNoGit); err != nil {
		t.Fatalf("dry-run must preserve %s: %v", staleNoGit, err)
	}

	refused := ReapColdNoGitResidue(liveLockNoGit, now, floor, func(string) bool { return false }, alive, true)
	if refused.OK || refused.Removed || !refused.Preserved {
		t.Fatalf("live-lock residue must be refused: %+v", refused)
	}
	if _, err := os.Stat(liveLockNoGit); err != nil {
		t.Fatalf("refused residue must remain: %v", err)
	}

	applyRes := ReapColdNoGitResidue(staleNoGit, now, floor, func(string) bool { return false }, alive, true)
	if !applyRes.OK || !applyRes.Removed {
		t.Fatalf("apply reap failed: %+v", applyRes)
	}
	if _, err := os.Stat(staleNoGit); !os.IsNotExist(err) {
		t.Fatalf("apply reap should have removed %s, stat err=%v", staleNoGit, err)
	}
}

func TestGarbageCollectScansAndRemovesNoGitWorkerResidue(t *testing.T) {
	wtRoot := t.TempDir()
	now := time.Date(2026, time.December, 9, 15, 0, 0, 0, time.UTC)
	old := now.Add(-2 * time.Hour)
	young := now.Add(-10 * time.Minute)

	staleBare := coldTempWorktree(t, wtRoot, "cmd", "101", 2*time.Hour, now)
	staleDeadOwner := makeGCWorktree(t, wtRoot, "cmd", "102", OwnerStamp{PID: 101, LeaseID: "resolve-dead", CreatedAt: old})
	if err := os.Chtimes(staleDeadOwner, old, old); err != nil {
		t.Fatal(err)
	}

	liveLock := coldTempWorktree(t, wtRoot, "cmd", "103", 2*time.Hour, now)
	lockPath := prepareLockPath(liveLock)
	if err := os.MkdirAll(filepath.Dir(lockPath), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(lockPath, []byte(strconv.Itoa(202)+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	liveOwner := makeGCWorktree(t, wtRoot, "cmd", "104", OwnerStamp{PID: 202, LeaseID: "resolve-cmd", CreatedAt: old})
	if err := os.Chtimes(liveOwner, old, old); err != nil {
		t.Fatal(err)
	}

	youngNoGit := coldTempWorktree(t, wtRoot, "cmd", "105", 10*time.Minute, now)
	if err := os.Chtimes(youngNoGit, young, young); err != nil {
		t.Fatal(err)
	}

	withGit := coldTempWorktree(t, wtRoot, "cmd", "106", 2*time.Hour, now)
	if err := os.WriteFile(filepath.Join(withGit, ".git"), []byte("gitdir: /other\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(withGit, old, old); err != nil {
		t.Fatal(err)
	}

	g := &gcGit{list: ""}
	opts := baseGCOptions(now, wtRoot)

	dry := GarbageCollect("/repo", g.run, opts)
	if len(dry.Failures) != 0 {
		t.Fatalf("dry-run failures: %+v", dry.Failures)
	}
	if dry.WouldReap != 2 || dry.Reaped != 0 {
		t.Fatalf("dry-run counts = would:%d reaped:%d, want 2/0; worktrees=%+v kept=%+v", dry.WouldReap, dry.Reaped, dry.Worktrees, dry.Kept)
	}
	for _, row := range dry.Worktrees {
		if !row.NoGitResidue || !row.Eligible {
			t.Fatalf("expected eligible no-.git residue row: %+v", row)
		}
	}
	if _, err := os.Stat(staleBare); err != nil {
		t.Fatalf("dry-run must preserve %s: %v", staleBare, err)
	}

	opts.Apply = true
	applied := GarbageCollect("/repo", g.run, opts)
	if len(applied.Failures) != 0 {
		t.Fatalf("apply failures: %+v", applied.Failures)
	}
	if applied.WouldReap != 2 || applied.Reaped != 2 {
		t.Fatalf("apply counts = would:%d reaped:%d, want 2/2; worktrees=%+v", applied.WouldReap, applied.Reaped, applied.Worktrees)
	}
	for _, p := range []string{staleBare, staleDeadOwner} {
		if _, err := os.Stat(p); !os.IsNotExist(err) {
			t.Fatalf("apply should have removed %s, stat err=%v", p, err)
		}
	}
	if _, err := os.Stat(OwnerStampPath(staleDeadOwner)); !os.IsNotExist(err) {
		t.Fatalf("apply should have cleaned owner stamp for %s, stat err=%v", staleDeadOwner, err)
	}
	for _, p := range []string{liveLock, liveOwner, youngNoGit, withGit} {
		if _, err := os.Stat(p); err != nil {
			t.Fatalf("apply must preserve %s: %v", p, err)
		}
	}
}
