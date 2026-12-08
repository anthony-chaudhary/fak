package workerworktree

import (
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/flock"
	"github.com/anthony-chaudhary/fak/internal/processalive"
)

// THE PREPARE TARGET LOCK
//
// One advisory file lock per target path serializes materialize → verify → stamp
// → cleanup across concurrent Prepare and dead-sweep calls. Lock files record the
// holder PID, are unlinked on release, and stale `.lock` files with a dead
// owner PID or mtime older than prepareLockStaleFloor are reaped automatically.

const (
	prepareLockDir = ".fak-worker-prepare-locks"
	prepareLockExt = ".lock"

	// PrepareLockWaitEnv bounds how long an unbounded Prepare waits for another
	// attempt on the same target (a Go duration such as "30s"). A bounded prepare
	// waits at most its remaining budget instead.
	PrepareLockWaitEnv = "FAK_WORKER_PREPARE_LOCK_WAIT"
	// defaultPrepareLockWait outlasts one bounded CLI prepare (2m budget plus the
	// 30s partial cleanup), so a retry queued behind it observes its final state.
	defaultPrepareLockWait = 2*time.Minute + 30*time.Second
	prepareLockPoll        = 25 * time.Millisecond
	prepareLockStaleFloor  = 2 * time.Minute

	// PrepareCodeBusy reports that another prepare attempt holds this target. The
	// refused attempt touched nothing; retry once that attempt has reported.
	PrepareCodeBusy = "PREPARE_BUSY"
	// PrepareCodeReuseLost reports a same-key reuse whose checkout or git
	// registration disappeared before prepare could emit its receipt.
	PrepareCodeReuseLost = "PREPARE_REUSE_LOST"
	// PrepareCodeIncomplete reports a worktree git calls ready whose checkout is
	// not the requested tree: zero or partial index, go.mod or a sparse-cone
	// directory tracked at HEAD but not materialized, or the directory missing.
	PrepareCodeIncomplete = "PREPARE_INCOMPLETE"
	// PrepareCodeSparseFailed reports that the sparse checkout could not be
	// applied. Prepare fails typed instead of silently materializing the full tree.
	PrepareCodeSparseFailed = "PREPARE_SPARSE_FAILED"
)

var errPrepareTargetBusy = errors.New("prepare target is held by another attempt")

func prepareLockPath(wtPath string) string {
	clean := filepath.Clean(wtPath)
	return filepath.Join(filepath.Dir(clean), prepareLockDir, filepath.Base(clean)+prepareLockExt)
}

func reapStalePrepareLocks(lockDir string, now time.Time, alive func(int) bool) int {
	if alive == nil {
		alive = processalive.Check
	}
	entries, err := os.ReadDir(lockDir)
	if err != nil {
		return 0
	}
	reaped := 0
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), prepareLockExt) {
			continue
		}
		p := filepath.Join(lockDir, entry.Name())
		info, err := entry.Info()
		if err != nil {
			continue
		}
		pid := readPrepareLockPID(p)
		staleByAge := now.Sub(info.ModTime()) > prepareLockStaleFloor
		staleByPID := pid > 0 && !alive(pid)
		if !staleByPID && !staleByAge {
			continue
		}
		if os.Remove(p) == nil {
			reaped++
		}
	}
	return reaped
}

func readPrepareLockPID(lockPath string) int {
	data, err := os.ReadFile(lockPath)
	if err != nil {
		return 0
	}
	pid, err := strconv.Atoi(strings.TrimSpace(string(data)))
	if err != nil || pid <= 0 {
		return 0
	}
	return pid
}

func writePrepareLockPID(f *os.File, pid int) {
	_ = f.Truncate(0)
	_, _ = f.Seek(0, 0)
	_, _ = f.WriteString(strconv.Itoa(pid) + "\n")
}

// withPrepareTargetLock runs fn while holding wtPath's target lock, polling for
// at most wait (wait <= 0 is one non-blocking attempt). errPrepareTargetBusy
// reports contention; any other error means the lock could not be established,
// and callers fail toward not touching the target.
func withPrepareTargetLock(wtPath string, wait time.Duration, fn func()) error {
	lockPath := prepareLockPath(wtPath)
	lockDir := filepath.Dir(lockPath)
	if err := os.MkdirAll(lockDir, poolStateDirPerm); err != nil {
		return err
	}
	reapStalePrepareLocks(lockDir, time.Now(), processalive.Check)
	deadline := time.Now().Add(wait)
	var f *os.File
	for {
		var err error
		f, err = os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, poolLockFilePerm)
		if err != nil {
			return err
		}
		err = flock.TryLock(f)
		if err == nil {
			fiPath, errPath := os.Stat(lockPath)
			fiFile, errFile := f.Stat()
			if errPath == nil && errFile == nil && os.SameFile(fiPath, fiFile) {
				break
			}
			_ = flock.Unlock(f)
			_ = f.Close()
			if !time.Now().Before(deadline) {
				return errPrepareTargetBusy
			}
			time.Sleep(prepareLockPoll)
			continue
		}
		_ = f.Close()
		if !errors.Is(err, flock.ErrLockBusy) {
			return err
		}
		if !time.Now().Before(deadline) {
			return errPrepareTargetBusy
		}
		time.Sleep(prepareLockPoll)
	}
	writePrepareLockPID(f, os.Getpid())
	defer func() {
		_ = flock.Unlock(f)
		_ = f.Close()
		_ = os.Remove(lockPath)
	}()
	fn()
	return nil
}

func prepareLockWait() time.Duration {
	if v := strings.TrimSpace(os.Getenv(PrepareLockWaitEnv)); v != "" {
		if d, err := time.ParseDuration(v); err == nil && d >= 0 {
			return d
		}
	}
	return defaultPrepareLockWait
}

// worktreeListing is one block of `git worktree list --porcelain`.
type worktreeListing struct {
	Path     string
	Prunable bool
}

func parseWorktreeListing(porcelain string) []worktreeListing {
	var out []worktreeListing
	for _, line := range strings.Split(porcelain, "\n") {
		line = strings.TrimRight(line, "\r")
		switch {
		case strings.HasPrefix(line, "worktree "):
			out = append(out, worktreeListing{Path: strings.TrimSpace(line[len("worktree "):])})
		case line == "prunable" || strings.HasPrefix(line, "prunable "):
			if len(out) > 0 {
				out[len(out)-1].Prunable = true
			}
		}
	}
	return out
}

// liveWorktreeRegistration reports whether git registers wt as a linked
// worktree it would keep: listed, not flagged prunable, and still carrying its
// `.git` link. A registration whose checkout was gutted by a concurrent deleter
// is listed but prunable, and must never be reported as a reusable worktree.
// listOK is false when git could not produce the listing at all.
func liveWorktreeRegistration(root, wt string, git GitRunner) (live, listOK bool) {
	rc, out := run(git, root, []string{"worktree", "list", "--porcelain"})
	if rc != 0 {
		return false, false
	}
	if _, err := os.Lstat(filepath.Join(wt, ".git")); err != nil {
		return false, true
	}
	for _, entry := range parseWorktreeListing(out) {
		if samePath(entry.Path, wt) {
			return !entry.Prunable, true
		}
	}
	return false, true
}
