package workerworktree

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/processalive"
	"github.com/anthony-chaudhary/fak/internal/worktreeprune"
)

const (
	// WorkerLeaseFileName is the standard lease file written inside each worker worktree.
	WorkerLeaseFileName = "lease.json"

	// DefaultHeartbeatStaleThreshold is the cutoff after which a worktree with an un-updated
	// heartbeat is considered stale and eligible for reaping (#11239, #11508).
	DefaultHeartbeatStaleThreshold = 15 * time.Minute
)

// WorkerLease represents the durable heartbeat lease stored inside each worker worktree (#11239).
type WorkerLease struct {
	PID         int       `json:"pid"`
	SessionID   string    `json:"session_id"`
	CreatedAt   time.Time `json:"created_at"`
	HeartbeatTS time.Time `json:"heartbeat_ts"`
}

// WriteWorkerLease writes lease.json inside wtPath atomically.
func WriteWorkerLease(wtPath string, lease WorkerLease) error {
	if wtPath == "" {
		return fmt.Errorf("worker worktree path cannot be empty")
	}
	if lease.PID <= 0 {
		lease.PID = os.Getpid()
	}
	now := time.Now().UTC()
	if lease.CreatedAt.IsZero() {
		lease.CreatedAt = now
	}
	if lease.HeartbeatTS.IsZero() {
		lease.HeartbeatTS = now
	}
	data, err := json.MarshalIndent(lease, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal worker lease: %w", err)
	}
	data = append(data, '\n')
	if err := os.MkdirAll(wtPath, 0o755); err != nil {
		return fmt.Errorf("create worker worktree dir: %w", err)
	}
	target := filepath.Join(wtPath, WorkerLeaseFileName)
	tmp := target + ".tmp"
	if err := os.WriteFile(tmp, data, 0o644); err != nil {
		return fmt.Errorf("write temp worker lease: %w", err)
	}
	var renameErr error
	for attempt := 0; attempt < 10; attempt++ {
		renameErr = os.Rename(tmp, target)
		if renameErr == nil {
			return nil
		}
		_ = os.Remove(target)
		time.Sleep(25 * time.Millisecond)
	}
	_ = os.Remove(tmp)
	return fmt.Errorf("replace worker lease: %w", renameErr)
}

// ReadWorkerLease reads and parses lease.json from wtPath.
func ReadWorkerLease(wtPath string) (WorkerLease, error) {
	var lease WorkerLease
	if wtPath == "" {
		return lease, fmt.Errorf("worker worktree path cannot be empty")
	}
	data, err := os.ReadFile(filepath.Join(wtPath, WorkerLeaseFileName))
	if err != nil {
		return lease, err
	}
	if err := json.Unmarshal(data, &lease); err != nil {
		return lease, fmt.Errorf("unmarshal worker lease: %w", err)
	}
	return lease, nil
}

// UpdateHeartbeat updates the heartbeat_ts in lease.json of wtPath to the current UTC time.
func UpdateHeartbeat(wtPath string) error {
	lease, err := ReadWorkerLease(wtPath)
	if err != nil {
		return err
	}
	lease.HeartbeatTS = time.Now().UTC()
	return WriteWorkerLease(wtPath, lease)
}

// ensureGitExclude appends pattern to the git info/exclude file so metadata like
// lease.json is excluded from git status and untracked file listings.
func ensureGitExclude(root, pattern string) {
	if root == "" || pattern == "" {
		return
	}
	fi, err := os.Stat(filepath.Join(root, ".git"))
	if err != nil {
		// Not a repository: never conjure one (fixture root "/r" became C:/r).
		return
	}
	excludePath := filepath.Join(root, ".git", "info", "exclude")
	if !fi.IsDir() {
		if data, err := os.ReadFile(filepath.Join(root, ".git")); err == nil {
			s := strings.TrimSpace(string(data))
			if strings.HasPrefix(s, "gitdir: ") {
				gd := strings.TrimPrefix(s, "gitdir: ")
				if !filepath.IsAbs(gd) {
					gd = filepath.Join(root, gd)
				}
				excludePath = filepath.Join(gd, "info", "exclude")
			}
		}
	}
	if data, err := os.ReadFile(excludePath); err == nil {
		if strings.Contains(string(data), pattern) {
			return
		}
	}
	_ = os.MkdirAll(filepath.Dir(excludePath), 0o755)
	f, err := os.OpenFile(excludePath, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err == nil {
		_, _ = f.WriteString("\n" + pattern + "\n")
		_ = f.Close()
	}
}

// DeadWorktreeSweepReport records the outcome of a dead worktree sweep.
type DeadWorktreeSweepReport struct {
	Inspected int      `json:"inspected"`
	Pruned    int      `json:"pruned"`
	Unlocked  int      `json:"unlocked"`
	Paths     []string `json:"paths,omitempty"`
	PruneErr  string   `json:"prune_err,omitempty"`
	// PruneSkippedForeign records that the sweep earned a targeted removal but
	// withheld the repository-wide trailing prune because a foreign-platform
	// registration was present (#11813, #11814).
	PruneSkippedForeign bool `json:"prune_skipped_foreign,omitempty"`
}

// DeadOwnerReapGrace is how long a worktree whose recorded owner PID is dead
// stays protected from the prepare-time sweep, measured from its newest owner
// evidence (lease heartbeat or creation, owner-stamp creation). The CLI's default
// owner is the `prepare` process itself, which exits as soon as it prints its
// receipt, so every CLI-prepared or re-adopted worktree reads "owner dead" within
// seconds; without the grace, the next Prepare anywhere on the host deleted the
// tree out from under the worker it had just been handed to.
const DeadOwnerReapGrace = DefaultHeartbeatStaleThreshold

// isWorktreeDirty reports whether wtPath may hold uncommitted work. Metadata
// files like lease.json are ignored. It fails closed: a status probe that errors
// or outlives the sweep's shared budget reports dirty, because "could not tell"
// must never authorize deleting a worker's edits.
func isWorktreeDirty(wtPath string, git GitRunner) bool {
	if wtPath == "" {
		return false
	}
	rc, out := run(git, wtPath, []string{"status", "--porcelain"})
	if rc != 0 {
		return true
	}
	return strings.TrimSpace(cleanStatusWithoutLease(out)) != ""
}

// deadOwnerSweepable reports whether an existing checkout's recorded owner is
// provably gone: a dead lease or owner-stamp PID (or an unknown PID with a stale
// heartbeat), no live PID on either record, and no owner evidence newer than
// DeadOwnerReapGrace. Idle pool members and unknown owners are kept. It does not
// probe the working tree; sweepRemoveCheckout does that under the target lock.
func deadOwnerSweepable(wtPath string, now time.Time) bool {
	if record, err := readPoolMember(wtPath); err == nil && record.State == poolStateIdle {
		return false
	}
	dead, stale := false, false
	var newest time.Time
	observe := func(ts time.Time) {
		if ts.After(newest) {
			newest = ts
		}
	}
	if lease, err := ReadWorkerLease(wtPath); err == nil {
		if lease.PID > 0 {
			if processalive.Check(lease.PID) {
				return false
			}
			dead = true
		}
		if !lease.HeartbeatTS.IsZero() && now.Sub(lease.HeartbeatTS) > DefaultHeartbeatStaleThreshold {
			stale = true
		}
		observe(lease.CreatedAt)
		observe(lease.HeartbeatTS)
	}
	if stamp, err := readOwnerStamp(wtPath); err == nil {
		// readOwnerStamp only returns stamps carrying a positive PID.
		if processalive.Check(stamp.PID) {
			return false
		}
		dead = true
		if now.Sub(stamp.CreatedAt) > DefaultHeartbeatStaleThreshold {
			stale = true
		}
		observe(stamp.CreatedAt)
	}
	if !dead && !stale {
		return false
	}
	return newest.IsZero() || now.Sub(newest) >= DeadOwnerReapGrace
}

// sweepRemoveCheckout runs remove for one dead-owner checkout while holding its
// prepare target lock, re-checking ownership and dirtiness under the lock so a
// Prepare that adopted the path after the first look keeps it. A busy lock means
// a Prepare is working on the path right now, so the sweep leaves it alone.
func sweepRemoveCheckout(wtPath string, git GitRunner, remove func()) bool {
	removed := false
	_ = withPrepareTargetLock(wtPath, 0, func() {
		if !deadOwnerSweepable(wtPath, time.Now()) || isWorktreeDirty(wtPath, git) {
			return
		}
		remove()
		removed = true
	})
	return removed
}

// SweepDeadWorktrees runs a non-blocking sweep of managed worker worktrees.
// It checks .git/worktrees/fak-worker-wt-*, _scratch/fak-worker-wt-*, and wtRoot.
// Only a dead recorded PID older than DeadOwnerReapGrace, or a missing checkout,
// authorizes removal. An old heartbeat or creation time alone does not prove
// death; unknown owners are kept. Active processes and dirty worktrees, including
// any whose status cannot be read, are always preserved.
func SweepDeadWorktrees(root, wtRoot string, git GitRunner) DeadWorktreeSweepReport {
	return SweepDeadWorktreesContext(context.Background(), root, wtRoot, git)
}

func SweepDeadWorktreesContext(parent context.Context, root, wtRoot string, git GitRunner) DeadWorktreeSweepReport {
	var report DeadWorktreeSweepReport
	if parent == nil {
		parent = context.Background()
	}
	if parent.Err() != nil {
		return report
	}
	ctx, cancel := context.WithTimeout(parent, 5*time.Second)
	defer cancel()

	cleanupGit := git
	if cleanupGit == nil {
		cleanupGit = BoundedGitRunner(ctx)
	}

	gitCommon := commonGitDirFor(root)
	foreignPresent := hasForeignPlatformRegistration(gitCommon)

	worktreesDir := filepath.Join(gitCommon, "worktrees")
	if entries, err := os.ReadDir(worktreesDir); err == nil {
		now := time.Now()
		for _, entry := range entries {
			if ctx.Err() != nil {
				return report
			}
			if !entry.IsDir() {
				continue
			}
			wtAdminDir := filepath.Join(worktreesDir, entry.Name())
			gitdirFile := filepath.Join(wtAdminDir, "gitdir")
			lockedFile := filepath.Join(wtAdminDir, "locked")

			var wtPath string
			var rawGitdir string
			if content, err := os.ReadFile(gitdirFile); err == nil {
				rawGitdir = strings.TrimSpace(string(content))
				rawGitdir = strings.TrimPrefix(rawGitdir, "gitdir: ")
				rawGitdir = strings.TrimSpace(rawGitdir)
				wtPath = filepath.Dir(rawGitdir)
			}

			if isForeignPlatformRegistration(rawGitdir, wtPath) {
				// Foreign-platform worktree that cannot be stat-ed locally.
				// Preserve the registration so cross-platform worker checkouts are not wiped (#11814).
				continue
			}

			isWorker := IsWorkerWorktree(entry.Name()) || (wtPath != "" && IsWorkerWorktree(wtPath))
			isLockedInit := false
			var lockAge time.Duration
			if lockInfo, lerr := os.Stat(lockedFile); lerr == nil {
				if body, berr := os.ReadFile(lockedFile); berr == nil && strings.TrimSpace(string(body)) == "initializing" {
					isLockedInit = true
					if d := now.Sub(lockInfo.ModTime()); d > 0 {
						lockAge = d
					}
				}
			}

			if !isWorker && !(isLockedInit && lockAge >= DeadOwnerReapGrace) {
				continue
			}
			report.Inspected++

			checkoutMissing := wtPath == ""
			if !checkoutMissing {
				_, err := os.Stat(wtPath)
				checkoutMissing = os.IsNotExist(err)
			}
			removeRegistration := func() {
				_ = os.Remove(lockedFile)
				run(cleanupGit, root, []string{"worktree", "unlock", entry.Name()})
				if wtPath != "" {
					run(cleanupGit, root, []string{"worktree", "unlock", wtPath})
					_ = os.RemoveAll(wtPath)
					_ = os.Remove(OwnerStampPath(wtPath))
				}
				_ = os.RemoveAll(wtAdminDir)
			}
			if !isWorker {
				// Non-worker "locked initializing" registration past grace window.
				base := filepath.Base(wtPath)
				if ephemeralOwnerLive(base) {
					continue
				}
				if checkoutMissing {
					_ = os.Remove(lockedFile)
					_ = os.RemoveAll(wtAdminDir)
				} else if isEphemeralRegistrationName(base) {
					removeRegistration()
				} else {
					continue
				}
			} else if checkoutMissing {
				// No checkout is left to protect; only the admin record remains.
				removeRegistration()
			} else if isLockedInit && lockAge >= DeadOwnerReapGrace && !hasLiveWorkerOwner(wtPath) {
				removedInit := false
				_ = withPrepareTargetLock(wtPath, 0, func() {
					if hasLiveWorkerOwner(wtPath) {
						return
					}
					removeRegistration()
					removedInit = true
				})
				if !removedInit {
					continue
				}
			} else if !deadOwnerSweepable(wtPath, now) ||
				!sweepRemoveCheckout(wtPath, cleanupGit, removeRegistration) {
				continue
			}
			report.Pruned++
			report.Unlocked++
			if wtPath != "" {
				report.Paths = append(report.Paths, wtPath)
			}
		}
	}

	var scratchDirs []string
	if root != "" {
		scratchDirs = append(scratchDirs, filepath.Join(root, "_scratch"))
	}
	if wtRoot != "" && wtRoot != filepath.Join(root, "_scratch") {
		scratchDirs = append(scratchDirs, wtRoot)
	}

	for _, sdir := range scratchDirs {
		entries, err := os.ReadDir(sdir)
		if err != nil {
			continue
		}
		for _, entry := range entries {
			if !entry.IsDir() || !IsWorkerWorktree(entry.Name()) {
				continue
			}
			wtPath := filepath.Join(sdir, entry.Name())
			if !deadOwnerSweepable(wtPath, time.Now()) {
				continue
			}
			if !sweepRemoveCheckout(wtPath, cleanupGit, func() {
				run(cleanupGit, root, []string{"worktree", "unlock", wtPath})
				run(cleanupGit, root, []string{"worktree", "unlock", entry.Name()})
				_ = os.RemoveAll(wtPath)
				_ = os.Remove(OwnerStampPath(wtPath))
			}) {
				continue
			}
			report.Pruned++
			report.Paths = append(report.Paths, wtPath)
		}
	}

	if report.Pruned > 0 && !foreignPresent {
		if rc, out := run(cleanupGit, root, []string{"worktree", "prune", "--expire", "now"}); rc != 0 {
			report.PruneErr = strings.TrimSpace(out)
		}
	} else if report.Pruned > 0 && foreignPresent {
		// A foreign-platform registration (e.g. a live WSL /tmp checkout) cannot be
		// stat-ed locally, so a repository-wide prune may silently remove its shared
		// admin directory even though this sweep's own targeted removal did not
		// select it (#11813, #11814). The targeted per-registration cleanup above
		// already removed the registrations this sweep earned; skipping the broad
		// prune preserves every unselected registration.
		report.PruneSkippedForeign = true
	}

	return report
}

// commonGitDirFor resolves the shared git administration directory for root,
// following a `.git` file that points at a linked worktree's admin dir.
func commonGitDirFor(root string) string {
	gitCommon := filepath.Join(root, ".git")
	if fi, err := os.Stat(gitCommon); err == nil && !fi.IsDir() {
		if data, err := os.ReadFile(gitCommon); err == nil {
			s := strings.TrimSpace(string(data))
			if strings.HasPrefix(s, "gitdir: ") {
				gd := strings.TrimPrefix(s, "gitdir: ")
				if !filepath.IsAbs(gd) {
					gd = filepath.Join(root, gd)
				}
				if filepath.Base(filepath.Dir(gd)) == "worktrees" {
					gitCommon = filepath.Dir(filepath.Dir(gd))
				} else {
					gitCommon = gd
				}
			}
		}
	}
	return gitCommon
}

// hasForeignPlatformRegistration reports whether a repository-wide `git worktree
// prune` is unsafe under gitCommon: any registration, worker-named or not (the
// 2026-10-22 prune wiped fak-flow lanes), whose gitdir names a foreign-OS path,
// or an unreadable registration set. Skipping a prune only leaves stale entries;
// a wrong prune strands a lane.
func hasForeignPlatformRegistration(gitCommon string) bool {
	return worktreeprune.GuardBroadPrune(gitCommon) != nil
}

var prepareCleanupHook = func(ctx context.Context, root, wtRoot string, git GitRunner) {
	if ctx == nil {
		_ = DebouncedSweepDeadWorktrees(root, wtRoot, git)
		return
	}
	_ = SweepDeadWorktreesContext(ctx, root, wtRoot, git)
}

func sweepDeadWorktrees(root, wtRoot string, git GitRunner) {
	_ = DebouncedSweepDeadWorktrees(root, wtRoot, git)
}

func runPrepareCleanup(ctx context.Context, root, wtRoot string, git GitRunner) error {
	hook := prepareCleanupHook
	if ctx == nil {
		hook(nil, root, wtRoot, git)
		return nil
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	done := make(chan struct{})
	go func() {
		defer close(done)
		hook(ctx, root, wtRoot, git)
	}()
	select {
	case <-done:
		return ctx.Err()
	case <-ctx.Done():
		return ctx.Err()
	}
}

// isForeignPlatformRegistration reports whether rawGitdir or wtPath represents a
// foreign-platform path that cannot be stat-ed locally or is from a foreign OS
// namespace (e.g. POSIX /mnt/... or paths without a Windows volume on Windows,
// or Windows drive letter / backslash paths on Linux/macOS) (#11813, #11814).
func isForeignPlatformRegistration(rawGitdir, wtPath string) bool {
	if rawGitdir == "" && wtPath == "" {
		return false
	}
	if !isForeignOSPath(rawGitdir) && !isForeignOSPath(wtPath) {
		return false
	}
	// The path belongs to a foreign OS namespace. If it cannot be translated
	// or is from a foreign OS namespace, preserve it rather than treating it as dead (#11813).
	if translated, ok := translateForeignPath(rawGitdir); ok {
		if canStatLocally(translated) || canStatLocally(filepath.Dir(translated)) {
			// Even if the translated path exists on disk, it belongs to a foreign
			// OS worker whose PID and git metadata cannot be safely verified locally.
			return true
		}
	}
	if translated, ok := translateForeignPath(wtPath); ok {
		if canStatLocally(translated) {
			return true
		}
	}
	return true
}

// isForeignOSPath reports whether p looks like a path from a foreign operating
// system; the classifier is shared with every broad-prune guard (#11813).
func isForeignOSPath(p string) bool { return worktreeprune.IsForeignOSPath(p) }

// translateForeignPath attempts to translate a foreign-platform path to the local platform path.
// On Windows, it translates /mnt/<drive>/... to <drive>:\...
// On Linux/macOS, it translates <drive>:\... or <drive>:/... to /mnt/<drive>/...
// Returns ("", false) if translation is not possible (#11813).
func translateForeignPath(p string) (string, bool) {
	if p == "" {
		return "", false
	}
	if runtime.GOOS == "windows" {
		normalized := filepath.ToSlash(p)
		if strings.HasPrefix(normalized, "/mnt/") && len(normalized) >= 6 && isDriveLetter(normalized[5]) {
			if len(normalized) == 6 || normalized[6] == '/' {
				drive := strings.ToUpper(string(normalized[5])) + ":"
				rest := ""
				if len(normalized) > 7 {
					rest = normalized[7:]
				}
				return filepath.Join(drive+`\`, filepath.FromSlash(rest)), true
			}
		}
		return "", false
	}
	if worktreeprune.IsWindowsDrivePath(p) {
		drive := strings.ToLower(string(p[0]))
		rest := p[2:]
		rest = strings.TrimPrefix(rest, `\`)
		rest = strings.TrimPrefix(rest, `/`)
		rest = strings.ReplaceAll(rest, `\`, `/`)
		return "/mnt/" + drive + "/" + rest, true
	}
	return "", false
}

func isWindowsAbsolutePath(p string) bool {
	return worktreeprune.IsWindowsDrivePath(p) || strings.HasPrefix(p, `\\`)
}

func isDriveLetter(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
}

func canStatLocally(p string) bool {
	if p == "" {
		return false
	}
	_, err := os.Stat(p)
	return err == nil
}

func hasLiveWorkerOwner(wtPath string) bool {
	if record, err := readPoolMember(wtPath); err == nil && record.State == poolStateIdle {
		return true
	}
	if lease, err := ReadWorkerLease(wtPath); err == nil && lease.PID > 0 && processalive.Check(lease.PID) {
		return true
	}
	if stamp, err := readOwnerStamp(wtPath); err == nil && stamp.PID > 0 && processalive.Check(stamp.PID) {
		return true
	}
	return false
}
