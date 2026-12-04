package worktree

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestPruneHuskDirs_SafetyAndApply(t *testing.T) {
	tmpDir := t.TempDir()
	wtRoot := filepath.Join(tmpDir, ".worktrees")
	if err := os.MkdirAll(wtRoot, 0755); err != nil {
		t.Fatal(err)
	}

	mustMkdir := func(name string) string {
		p := filepath.Join(wtRoot, name)
		if err := os.MkdirAll(p, 0755); err != nil {
			t.Fatal(err)
		}
		return p
	}

	huskDir := mustMkdir("ticket-husk-1")
	registeredDir := mustMkdir("ticket-registered")
	gitFileDir := mustMkdir("ticket-has-git-file")
	if err := os.WriteFile(filepath.Join(gitFileDir, ".git"), []byte("gitdir: ../.git/worktrees/x\n"), 0644); err != nil {
		t.Fatal(err)
	}
	lockedDir := mustMkdir("ticket-locked")
	if err := os.WriteFile(filepath.Join(lockedDir, "locked"), []byte("initializing\n"), 0644); err != nil {
		t.Fatal(err)
	}
	leaseDir := mustMkdir("ticket-lease")
	if err := os.WriteFile(filepath.Join(leaseDir, ".fak-worker-lease.json"), []byte("{}"), 0644); err != nil {
		t.Fatal(err)
	}
	liveProcDir := mustMkdir("ticket-live-proc")
	probeErrDir := mustMkdir("ticket-probe-err")
	youngDir := mustMkdir("ticket-young")
	metaDir := mustMkdir(".trunk-fence")

	oldTime := time.Now().Add(-2 * time.Hour)
	for _, d := range []string{huskDir, registeredDir, gitFileDir, lockedDir, leaseDir, liveProcDir, probeErrDir, metaDir} {
		if err := os.Chtimes(d, oldTime, oldTime); err != nil {
			t.Fatal(err)
		}
	}

	mockRunner := func(ctx context.Context, dir string, env []string, args ...string) (string, string, error) {
		return "worktree " + tmpDir + "\nworktree " + registeredDir + "\n", "", nil
	}
	mgr := NewManager(tmpDir, WithRunner(mockRunner))

	isLive := func(p string) (bool, error) {
		switch filepath.Clean(p) {
		case filepath.Clean(liveProcDir):
			return true, nil
		case filepath.Clean(probeErrDir):
			return false, errors.New("census failed")
		default:
			return false, nil
		}
	}

	t.Run("dry_run_reports_only_husk_eligible", func(t *testing.T) {
		rep, err := mgr.PruneHuskDirs(context.Background(), HuskPruneOptions{
			Apply:    false,
			AgeFloor: 30 * time.Minute,
			IsLive:   isLive,
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if rep.ScannedCount != 8 {
			t.Fatalf("expected 8 scanned (excluding dot-dir), got %d", rep.ScannedCount)
		}
		if rep.EligibleCount != 1 || rep.RemovedCount != 0 || rep.KeptCount != 7 {
			t.Fatalf("unexpected counts: %+v", rep)
		}
		if _, err := os.Stat(huskDir); err != nil {
			t.Fatalf("dry-run should not remove huskDir: %v", err)
		}
	})

	t.Run("apply_removes_only_eligible_husk", func(t *testing.T) {
		rep, err := mgr.PruneHuskDirs(context.Background(), HuskPruneOptions{
			Apply:    true,
			AgeFloor: 30 * time.Minute,
			IsLive:   isLive,
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if rep.EligibleCount != 1 || rep.RemovedCount != 1 || rep.KeptCount != 7 {
			t.Fatalf("unexpected counts: %+v", rep)
		}
		if _, err := os.Stat(huskDir); !os.IsNotExist(err) {
			t.Fatalf("expected huskDir to be removed, stat err=%v", err)
		}
		for _, preserved := range []string{registeredDir, gitFileDir, lockedDir, leaseDir, liveProcDir, probeErrDir, youngDir, metaDir} {
			if _, err := os.Stat(preserved); err != nil {
				t.Fatalf("expected %s to be preserved: %v", preserved, err)
			}
		}
	})
}

func TestPruneHuskDirs_BoundedMaxCountAndFailClosed(t *testing.T) {
	tmpDir := t.TempDir()
	wtRoot := filepath.Join(tmpDir, ".worktrees")
	if err := os.MkdirAll(wtRoot, 0755); err != nil {
		t.Fatal(err)
	}

	for _, name := range []string{"husk-a", "husk-b", "husk-c"} {
		if err := os.MkdirAll(filepath.Join(wtRoot, name), 0755); err != nil {
			t.Fatal(err)
		}
	}

	t.Run("max_count_bounds_removals", func(t *testing.T) {
		mgr := NewManager(tmpDir, WithRunner(func(ctx context.Context, dir string, env []string, args ...string) (string, string, error) {
			return "worktree " + tmpDir + "\n", "", nil
		}))
		rep, err := mgr.PruneHuskDirs(context.Background(), HuskPruneOptions{
			Apply:    true,
			MaxCount: 2,
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if rep.RemovedCount != 2 || !rep.Truncated {
			t.Fatalf("expected 2 removed and Truncated=true, got %+v", rep)
		}
	})

	t.Run("git_worktree_list_error_fails_closed", func(t *testing.T) {
		mgr := NewManager(tmpDir, WithRunner(func(ctx context.Context, dir string, env []string, args ...string) (string, string, error) {
			return "", "git error", errors.New("exit 1")
		}))
		_, err := mgr.PruneHuskDirs(context.Background(), HuskPruneOptions{Apply: true})
		if err == nil {
			t.Fatal("expected error when git worktree list fails")
		}
	})
}
