package workerworktree

import (
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"
)

func TestPrepareTargetLockUnlinksAndContends(t *testing.T) {
	root := t.TempDir()
	wtPath := Path("tools", "lock-release", root)
	lockPath := prepareLockPath(wtPath)

	var recordedPID string
	err := withPrepareTargetLock(wtPath, time.Second, func() {
		data, readErr := os.ReadFile(lockPath)
		if readErr != nil {
			t.Fatalf("read lock while held: %v", readErr)
		}
		recordedPID = string(data)
		busyErr := withPrepareTargetLock(wtPath, 10*time.Millisecond, func() {
			t.Fatal("contending caller entered critical section")
		})
		if !errors.Is(busyErr, errPrepareTargetBusy) {
			t.Fatalf("contending error = %v, want errPrepareTargetBusy", busyErr)
		}
	})
	if err != nil {
		t.Fatalf("withPrepareTargetLock: %v", err)
	}
	if recordedPID != strconv.Itoa(os.Getpid())+"\n" {
		t.Fatalf("recorded lock pid = %q, want %d\\n", recordedPID, os.Getpid())
	}
	if _, statErr := os.Stat(lockPath); !os.IsNotExist(statErr) {
		t.Fatalf("lock file still exists after release: %v", statErr)
	}
}

func TestReapStalePrepareLocks(t *testing.T) {
	root := t.TempDir()
	lockDir := filepath.Join(root, prepareLockDir)
	if err := os.MkdirAll(lockDir, poolStateDirPerm); err != nil {
		t.Fatal(err)
	}

	now := time.Now()
	deadPIDLock := filepath.Join(lockDir, "fak-worker-wt-dead-pid.lock")
	if err := os.WriteFile(deadPIDLock, []byte("999999\n"), poolLockFilePerm); err != nil {
		t.Fatal(err)
	}

	oldEmptyLock := filepath.Join(lockDir, "fak-worker-wt-old-empty.lock")
	if err := os.WriteFile(oldEmptyLock, nil, poolLockFilePerm); err != nil {
		t.Fatal(err)
	}
	oldTime := now.Add(-(prepareLockStaleFloor + 10*time.Second))
	if err := os.Chtimes(oldEmptyLock, oldTime, oldTime); err != nil {
		t.Fatal(err)
	}

	oldLiveLock := filepath.Join(lockDir, "fak-worker-wt-old-live.lock")
	if err := os.WriteFile(oldLiveLock, []byte("4242\n"), poolLockFilePerm); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(oldLiveLock, oldTime, oldTime); err != nil {
		t.Fatal(err)
	}

	freshLiveLock := filepath.Join(lockDir, "fak-worker-wt-fresh-live.lock")
	if err := os.WriteFile(freshLiveLock, []byte("4242\n"), poolLockFilePerm); err != nil {
		t.Fatal(err)
	}

	freshEmptyLock := filepath.Join(lockDir, "fak-worker-wt-fresh-empty.lock")
	if err := os.WriteFile(freshEmptyLock, nil, poolLockFilePerm); err != nil {
		t.Fatal(err)
	}

	reaped := reapStalePrepareLocks(lockDir, now, func(pid int) bool {
		return pid == 4242
	})
	if reaped != 3 {
		t.Fatalf("reaped = %d, want 3", reaped)
	}
	for _, gone := range []string{deadPIDLock, oldEmptyLock, oldLiveLock} {
		if _, err := os.Stat(gone); !os.IsNotExist(err) {
			t.Fatalf("stale lock %s still exists: %v", gone, err)
		}
	}
	for _, kept := range []string{freshLiveLock, freshEmptyLock} {
		if _, err := os.Stat(kept); err != nil {
			t.Fatalf("active/fresh lock %s should remain: %v", kept, err)
		}
	}
}

func TestWithPrepareTargetLockReapsStaleNeighbors(t *testing.T) {
	root := t.TempDir()
	wtPath := Path("tools", "active", root)
	lockDir := filepath.Dir(prepareLockPath(wtPath))
	if err := os.MkdirAll(lockDir, poolStateDirPerm); err != nil {
		t.Fatal(err)
	}
	staleNeighbor := filepath.Join(lockDir, "fak-worker-wt-stale-neighbor.lock")
	if err := os.WriteFile(staleNeighbor, nil, poolLockFilePerm); err != nil {
		t.Fatal(err)
	}
	oldTime := time.Now().Add(-(prepareLockStaleFloor + time.Minute))
	if err := os.Chtimes(staleNeighbor, oldTime, oldTime); err != nil {
		t.Fatal(err)
	}

	if err := withPrepareTargetLock(wtPath, time.Second, func() {}); err != nil {
		t.Fatalf("withPrepareTargetLock: %v", err)
	}
	if _, err := os.Stat(staleNeighbor); !os.IsNotExist(err) {
		t.Fatalf("stale neighbor lock %s was not reaped: %v", staleNeighbor, err)
	}
}
