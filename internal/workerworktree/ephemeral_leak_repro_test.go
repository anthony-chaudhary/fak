package workerworktree

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"
)

func TestSweepLockedCandidateRegistrationsCoversEphemeralFamilies(t *testing.T) {
	root := t.TempDir()
	parent := t.TempDir()
	worktreesAdmin := filepath.Join(root, ".git", "worktrees")
	if err := os.MkdirAll(worktreesAdmin, 0o755); err != nil {
		t.Fatal(err)
	}

	deadNames := []string{
		".fak-cand-pool-99999999-0-abc",
		".fak-witness-pool-99999999-0-def",
		"fak-land-pin-99999999-0-ghi",
		"fak-release-ship-99999999-0-jkl",
		"fak-selfupdate-build-99999999",
	}
	for _, name := range deadNames {
		admin := filepath.Join(worktreesAdmin, name)
		if err := os.MkdirAll(admin, 0o755); err != nil {
			t.Fatal(err)
		}
		wt := filepath.Join(parent, name)
		_ = os.WriteFile(filepath.Join(admin, "gitdir"), []byte(filepath.ToSlash(filepath.Join(wt, ".git"))+"\n"), 0o644)
		_ = os.WriteFile(filepath.Join(admin, "locked"), []byte("initializing\n"), 0o644)
	}

	// Live PID registration must be preserved.
	liveName := fmt.Sprintf(".fak-cand-pool-%s-0-live", strconv.Itoa(os.Getpid()))
	liveAdmin := filepath.Join(worktreesAdmin, liveName)
	if err := os.MkdirAll(liveAdmin, 0o755); err != nil {
		t.Fatal(err)
	}
	liveWT := filepath.Join(parent, liveName)
	_ = os.WriteFile(filepath.Join(liveAdmin, "gitdir"), []byte(filepath.ToSlash(filepath.Join(liveWT, ".git"))+"\n"), 0o644)
	_ = os.WriteFile(filepath.Join(liveAdmin, "locked"), []byte("initializing\n"), 0o644)

	fakeGit := func(_ string, args []string) (int, string) {
		if len(args) >= 2 && args[0] == "rev-parse" && args[1] == "--git-common-dir" {
			return 0, filepath.Join(root, ".git")
		}
		return 0, ""
	}

	report := SweepTopologyCandidates(root, parent, fakeGit, CandidateSweepOptions{
		Now:   time.Now(),
		Apply: true,
		ProcessAlive: func(pid int) bool {
			return pid == os.Getpid()
		},
		ProcessStart: func(pid int) (time.Time, bool) {
			return time.UnixMilli(0), true
		},
	})
	if report.Reaped != len(deadNames) {
		t.Fatalf("Reaped = %d, want %d (report=%+v)", report.Reaped, len(deadNames), report)
	}
	for _, name := range deadNames {
		lockPath := filepath.Join(worktreesAdmin, name, "locked")
		if _, err := os.Stat(lockPath); !os.IsNotExist(err) {
			t.Fatalf("expected locked file %s to be removed", lockPath)
		}
	}
	if _, err := os.Stat(filepath.Join(liveAdmin, "locked")); err != nil {
		t.Fatalf("expected live locked file to be preserved: %v", err)
	}
}
