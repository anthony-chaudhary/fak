package workerworktree

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestPrepareCleansUpLockedInitializingOnFailure(t *testing.T) {
	root := t.TempDir()
	wtRoot := t.TempDir()
	if err := os.MkdirAll(filepath.Join(root, ".git", "worktrees"), 0o755); err != nil {
		t.Fatal(err)
	}
	target := Path("cmd", "initfail", wtRoot)
	adminDir := filepath.Join(root, ".git", "worktrees", filepath.Base(target))

	// Simulate `git worktree add` creating the directory and `locked` = "initializing"
	// before timing out / failing mid-checkout.
	fakeGit := func(dir string, args []string) (int, string) {
		if len(args) >= 2 && args[0] == "rev-parse" && args[1] == "HEAD" {
			return 0, "abc1234567890"
		}
		if len(args) >= 4 && args[0] == "-c" && args[2] == "worktree" && args[3] == "add" {
			_ = os.MkdirAll(target, 0o755)
			_ = os.MkdirAll(adminDir, 0o755)
			_ = os.WriteFile(filepath.Join(target, ".git"), []byte("gitdir: "+filepath.ToSlash(adminDir)+"\n"), 0o644)
			_ = os.WriteFile(filepath.Join(adminDir, "gitdir"), []byte(filepath.ToSlash(filepath.Join(target, ".git"))+"\n"), 0o644)
			_ = os.WriteFile(filepath.Join(adminDir, "locked"), []byte("initializing\n"), 0o644)
			return ReapTimeoutExitCode, "timed out during worktree add"
		}
		if len(args) >= 2 && args[0] == "worktree" && args[1] == "remove" {
			// Real git refuses to remove a locked worktree.
			if _, err := os.Stat(filepath.Join(adminDir, "locked")); err == nil {
				return 128, "fatal: cannot remove a locked working tree"
			}
			_ = os.RemoveAll(target)
			return 0, ""
		}
		if len(args) >= 2 && args[0] == "worktree" && args[1] == "prune" {
			if _, err := os.Stat(filepath.Join(adminDir, "locked")); err == nil {
				return 0, ""
			}
			if _, err := os.Stat(target); os.IsNotExist(err) {
				_ = os.RemoveAll(adminDir)
			}
			return 0, ""
		}
		return 0, ""
	}

	res := Prepare(root, "cmd", "initfail", "", wtRoot, fakeGit)
	if res.OK {
		t.Fatalf("expected Prepare to fail, got %+v", res)
	}
	if _, err := os.Stat(target); !os.IsNotExist(err) {
		t.Fatalf("expected partial target dir %s to be removed, err=%v", target, err)
	}
	if _, err := os.Stat(adminDir); !os.IsNotExist(err) {
		t.Fatalf("expected locked initializing admin dir %s to be removed, err=%v", adminDir, err)
	}
}

func TestSweepDeadWorktreesReapsStaleLockedInitializing(t *testing.T) {
	root := t.TempDir()
	wtRoot := t.TempDir()
	worktreesAdmin := filepath.Join(root, ".git", "worktrees")
	if err := os.MkdirAll(worktreesAdmin, 0o755); err != nil {
		t.Fatal(err)
	}
	oldTime := time.Now().Add(-2 * time.Hour)
	youngTime := time.Now().Add(-5 * time.Minute)

	// 1. Stale missing-checkout worker registration with locked=initializing.
	staleMissingWT := Path("cmd", "stale-missing", wtRoot)
	staleMissingAdmin := filepath.Join(worktreesAdmin, filepath.Base(staleMissingWT))
	if err := os.MkdirAll(staleMissingAdmin, 0o755); err != nil {
		t.Fatal(err)
	}
	_ = os.WriteFile(filepath.Join(staleMissingAdmin, "gitdir"), []byte(filepath.ToSlash(filepath.Join(staleMissingWT, ".git"))+"\n"), 0o644)
	staleMissingLock := filepath.Join(staleMissingAdmin, "locked")
	_ = os.WriteFile(staleMissingLock, []byte("initializing\n"), 0o644)
	_ = os.Chtimes(staleMissingLock, oldTime, oldTime)

	// 2. Stale half-materialized worker checkout on disk (no owner stamp/lease) with locked=initializing.
	staleDiskWT := Path("cmd", "stale-disk", wtRoot)
	staleDiskAdmin := filepath.Join(worktreesAdmin, filepath.Base(staleDiskWT))
	if err := os.MkdirAll(staleDiskWT, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(staleDiskAdmin, 0o755); err != nil {
		t.Fatal(err)
	}
	_ = os.WriteFile(filepath.Join(staleDiskWT, ".git"), []byte("gitdir: "+filepath.ToSlash(staleDiskAdmin)+"\n"), 0o644)
	_ = os.WriteFile(filepath.Join(staleDiskAdmin, "gitdir"), []byte(filepath.ToSlash(filepath.Join(staleDiskWT, ".git"))+"\n"), 0o644)
	staleDiskLock := filepath.Join(staleDiskAdmin, "locked")
	_ = os.WriteFile(staleDiskLock, []byte("initializing\n"), 0o644)
	_ = os.Chtimes(staleDiskLock, oldTime, oldTime)

	// 3. Young half-materialized worker checkout on disk -> must be kept.
	youngDiskWT := Path("cmd", "young-disk", wtRoot)
	youngDiskAdmin := filepath.Join(worktreesAdmin, filepath.Base(youngDiskWT))
	if err := os.MkdirAll(youngDiskWT, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(youngDiskAdmin, 0o755); err != nil {
		t.Fatal(err)
	}
	_ = os.WriteFile(filepath.Join(youngDiskWT, ".git"), []byte("gitdir: "+filepath.ToSlash(youngDiskAdmin)+"\n"), 0o644)
	_ = os.WriteFile(filepath.Join(youngDiskAdmin, "gitdir"), []byte(filepath.ToSlash(filepath.Join(youngDiskWT, ".git"))+"\n"), 0o644)
	youngDiskLock := filepath.Join(youngDiskAdmin, "locked")
	_ = os.WriteFile(youngDiskLock, []byte("initializing\n"), 0o644)
	_ = os.Chtimes(youngDiskLock, youngTime, youngTime)

	noopGit := func(_ string, args []string) (int, string) {
		if len(args) >= 2 && args[0] == "worktree" && args[1] == "prune" {
			return 0, ""
		}
		return 0, ""
	}
	report := SweepDeadWorktrees(root, wtRoot, noopGit)
	if report.Pruned < 2 {
		t.Fatalf("expected at least 2 pruned entries, got %+v", report)
	}
	if _, err := os.Stat(staleMissingAdmin); !os.IsNotExist(err) {
		t.Fatalf("expected stale missing admin %s to be removed", staleMissingAdmin)
	}
	if _, err := os.Stat(staleDiskWT); !os.IsNotExist(err) {
		t.Fatalf("expected stale disk wt %s to be removed", staleDiskWT)
	}
	if _, err := os.Stat(staleDiskAdmin); !os.IsNotExist(err) {
		t.Fatalf("expected stale disk admin %s to be removed", staleDiskAdmin)
	}
	if _, err := os.Stat(youngDiskWT); err != nil {
		t.Fatalf("expected young disk wt %s to be preserved: %v", youngDiskWT, err)
	}
	if _, err := os.Stat(youngDiskAdmin); err != nil {
		t.Fatalf("expected young disk admin %s to be preserved: %v", youngDiskAdmin, err)
	}
	_ = strings.TrimSpace
}
