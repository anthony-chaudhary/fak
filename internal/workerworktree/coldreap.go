package workerworktree

import (
	"archive/zip"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/processalive"
)

// THE COLD-WORKTREE LEAK (#5351, census #5345, retention/GC epic #3873)
// Prepare CREATES a ~450MB detached worktree per worker; Reap collects exactly ONE
// (its --worktree is required) and only the dispatch witness sweep calls it on a
// clean exit. A worker whose session died mid-land — or whose lane finished without
// the sweep firing — leaves its worktree behind forever, so the namespace grows
// unbounded (5.8GB across ~13 worktrees observed). This file adds the BULK cold
// side: enumerate every worker worktree, decide which are COLD (their lane lease is
// no longer live AND they are past an age grace floor), and hand the caller the plan
// so it can Reap the cold ones. It DELETES NOTHING itself — planning is pure.
//
// THE SAFETY INVARIANT (same as #5343 for sessions): a worktree whose worker lane
// lease is still LIVE is NEVER cold. A live worker may be mid-build; reaping its
// worktree corrupts an in-flight land. Liveness keys on the lease's own TTL/liveness
// (read by the caller), NOT on a pid — a dead pid on a lease is EXPECTED and does not
// alone prove staleness. On top of that a worktree younger than the age floor is kept
// even when its lease looks dead, to tolerate a lease-record lag during a land. Both
// gates err toward KEEPING: a false keep only wastes disk; a false reap loses work.
//
// THE THIRD GATE — UNLANDED WORK. Lease-death plus age prove nobody is WATCHING a
// worktree; they say nothing about whether it still HOLDS work. A worker that died
// after editing but before landing leaves a dead lease, ages past the floor, and reads
// as textbook cold while carrying the only copy of its diff — so the first two gates
// alone turn "a false reap loses work" into exactly that. Measured 2026-07-26: of 20
// cold-eligible worktrees, 17 carried uncommitted entries and one held 15 modified
// TRACKED files after 253h. This gate closes that hole by asking git what the worktree
// still contains, and keeps any worktree that answers with anything at all.
//
// Kept-because-dirty is reported as HeldByWork rather than folded into the generic
// keep, because the two demand different operator actions: a live or young worktree
// needs only WAITING, while one holding unlanded work needs a decision — land it or
// abandon it. The sweep cannot make that call, so it surfaces it instead of guessing.

// DefaultColdAgeFloor is the grace window a worker worktree must exceed before it is
// eligible for the cold sweep even with a dead lease. It absorbs a brief lease-record
// lag during a land (the lease can read dead for a moment while the worker finishes),
// so a freshly-prepared worktree is never swept out from under a starting worker.
const DefaultColdAgeFloor = 30 * time.Minute

// DefaultColdReapConcurrency bounds filesystem and git pressure during an all-cold
// census. Callers may select a smaller ceiling through ColdReapOptions.
const DefaultColdReapConcurrency = 8

// LeaseLiveFn reports whether the worker bound to wtPath still holds a LIVE lane
// lease. Injected so the enumeration is testable without real leases; the production
// wiring reads leaseref live records and matches by lane. It MUST fail toward "live"
// (return true) when liveness cannot be determined, so an unreadable lease store can
// never cause a false reap.
type LeaseLiveFn func(wtPath string) bool

// ColdWorktree is one enumerated worker worktree with its cold-reap decision. The
// caller reaps only those with Eligible == true, and only under an explicit apply
// opt-in; Reason carries the human why-eligible / why-kept for the dry-run ledger.
type ColdWorktree struct {
	Path      string `json:"path"`
	AgeSec    int64  `json:"age_sec"`
	LeaseLive bool   `json:"lease_live"`
	Eligible  bool   `json:"eligible"`
	Reason    string `json:"reason"`
	// Unlanded is the number of uncommitted `git status --porcelain` entries the
	// worktree still carries, or -1 when git could not be asked. It is 0 for a
	// worktree the earlier gates already kept, which is NOT a cleanliness claim —
	// the probe is skipped there because its answer cannot change the verdict.
	Unlanded int `json:"unlanded"`
	// HeldByWork marks a worktree that passed the lease and age gates and was kept
	// only because it still holds unlanded work OR its HEAD is an unlanded tip
	// reachable from no ref. This is the set an operator must triage — land it or
	// abandon it — and the set an --even-if-unlanded override promotes back to
	// reapable. Reaping it destroys that work.
	HeldByWork bool `json:"held_by_work,omitempty"`
	// TipAnchored reports whether HEAD is reachable from a durable ref (a local
	// branch, a remote-tracking branch, or a refs/fak preserving ref). It is only
	// probed once the worktree is otherwise cold; a worktree kept by the lease or
	// age gate carries the safe default true. False keeps an otherwise-cold
	// worktree, because reaping a clean detached checkout whose HEAD is on no ref
	// orphans a unique commit (#13522).
	TipAnchored bool `json:"tip_anchored"`
	// ReclaimBytes is the logical file-byte estimate for this worktree when it is
	// eligible and the complete tree was readable. ReclaimBytesKnown distinguishes
	// a measured empty tree from an estimate that could not be completed.
	ReclaimBytes      int64 `json:"reclaim_bytes"`
	ReclaimBytesKnown bool  `json:"reclaim_bytes_known"`
	NoGitResidue      bool  `json:"no_git_residue,omitempty"`
}

// ColdReapProgress is emitted after each worktree census completes. Byte totals
// include eligible worktrees only; EligibleBytesUnknown counts eligible trees whose
// complete logical size could not be measured, so zero is never presented as known.
type ColdReapProgress struct {
	Completed            int   `json:"completed"`
	Total                int   `json:"total"`
	Eligible             int   `json:"eligible"`
	EligibleBytes        int64 `json:"eligible_bytes"`
	EligibleBytesKnown   int   `json:"eligible_bytes_known"`
	EligibleBytesUnknown int   `json:"eligible_bytes_unknown"`
}

// ColdReapOptions controls the bounded all-cold census. Size may be supplied by
// tests or callers that have a more appropriate accounting source. Progress is
// called serially as results arrive; it must return promptly.
type ColdReapOptions struct {
	Concurrency int
	Size        func(path string) (int64, error)
	Progress    func(ColdReapProgress)
	// OwnerRoot is the repo whose refs anchor a worktree tip. It is empty for the
	// compatibility entry points, which disable the tip-reachability gate; the
	// production CLI sets it so a clean detached worktree whose HEAD is on no ref
	// is KEPT instead of reaped (#13522).
	OwnerRoot string
	// TipAnchored, when non-nil, overrides the default TipIsAnchored reachability
	// oracle for one worktree. Tests inject it instead of a real repo.
	TipAnchored  func(wtPath string) bool
	WorktreeRoot string
	ProcessAlive ProcessLiveFn
}

// WorktreeAge returns how long ago the worktree directory was last modified — the age
// proxy the grace floor compares against. A stat error (or a future mtime) yields 0,
// which reads as "brand new" and is therefore KEPT, so a probe failure never over-reaps.
func WorktreeAge(wtPath string, now time.Time) time.Duration {
	fi, err := os.Stat(wtPath)
	if err != nil {
		return 0
	}
	d := now.Sub(fi.ModTime())
	if d < 0 {
		return 0
	}
	return d
}

// LaneOf recovers the lane segment from a worker worktree path — the inverse of
// DirName's <marker>-<lane>-<hashedKey> composition. Returns "" when the basename is
// not a lane-bearing worker worktree (the bare marker, or a name too short to carry a
// hashed key), so a caller that binds by lane treats it as unclassifiable and keeps it.
func LaneOf(wtPath string) string {
	name := filepath.Base(filepath.Clean(wtPath))
	rest := strings.TrimPrefix(name, WorktreeMarker+"-")
	if rest == name || rest == "" {
		return "" // not "<marker>-..." — no lane to recover
	}
	// rest is "<lane>-<hashedKey>"; the hashed key is the trailing keyHashLen chars
	// after the final '-'. Strip exactly that suffix to leave the (possibly dashed) lane.
	cut := len(rest) - keyHashLen - 1
	if cut <= 0 || rest[cut] != '-' {
		return ""
	}
	return rest[:cut]
}

const halfCheckoutDeletedThreshold = 100

func isIgnoredLeasePorcelainLine(line string) bool {
	trimmed := strings.TrimSpace(line)
	return trimmed == "" ||
		strings.HasSuffix(trimmed, WorkerLeaseFileName) ||
		strings.HasSuffix(trimmed, WorkerLeaseFileName+".tmp")
}

func countHalfCheckoutDeleted(porcelain string) (int, bool) {
	deleted := 0
	for _, raw := range strings.Split(porcelain, "\n") {
		line := strings.TrimRight(raw, "\r")
		if isIgnoredLeasePorcelainLine(line) {
			continue
		}
		if len(line) < 3 || line[0] != ' ' || line[1] != 'D' || line[2] != ' ' {
			return 0, false
		}
		deleted++
	}
	return deleted, deleted >= halfCheckoutDeletedThreshold
}

func countIndexDeletedOnly(porcelain string) (int, bool) {
	deleted := 0
	for _, raw := range strings.Split(porcelain, "\n") {
		line := strings.TrimRight(raw, "\r")
		if isIgnoredLeasePorcelainLine(line) {
			continue
		}
		if len(line) >= 3 && line[0] == 'D' && line[1] == ' ' {
			deleted++
			continue
		}
		if strings.HasPrefix(line, "?? ") {
			continue
		}
		return 0, false
	}
	return deleted, deleted >= halfCheckoutDeletedThreshold
}

func isEmptyIndexInitializingWorktree(wtPath string, git GitRunner) bool {
	rc, out := run(git, wtPath, []string{"rev-parse", "--git-dir"})
	if rc != 0 {
		return false
	}
	gitDir := strings.TrimSpace(out)
	if gitDir == "" {
		return false
	}
	if !filepath.IsAbs(gitDir) {
		gitDir = filepath.Join(wtPath, gitDir)
	}
	locked, err := os.ReadFile(filepath.Join(gitDir, "locked"))
	if err != nil || strings.TrimSpace(string(locked)) != "initializing" {
		return false
	}
	rc, lsOut := run(git, wtPath, []string{"ls-files"})
	if rc != 0 || strings.TrimSpace(lsOut) != "" {
		return false
	}
	return true
}

// IsHalfCheckoutStatus reports whether git status --porcelain output represents
// a dead half-initialized checkout (e.g. `git worktree add` killed mid-checkout):
// at least 100 worktree-deleted-only (` D`) entries and zero modified, added,
// staged, renamed, copied, unmerged, or untracked entries (ignoring lease files).
func IsHalfCheckoutStatus(porcelain string) bool {
	_, ok := countHalfCheckoutDeleted(porcelain)
	return ok
}

// UnlandedCount reports how many uncommitted entries a worker worktree still carries,
// counting BOTH tracked modifications and untracked files: a worker that died before
// landing may hold its only new source file as untracked, so ignoring `??` would reap
// exactly the work this gate exists to protect. Git's own ignore rules already exclude
// build output, so an ignored artifact tree does not read as work.
//
// A dead half-initialized checkout (IsHalfCheckoutStatus == true) reports 0 so it is
// eligible for cold reaping instead of being held forever as uncommitted work.
//
// Returns -1 when git could not be asked (a missing directory, a broken worktree
// registration, git absent). That is deliberately NOT 0: the sweep treats "cannot tell"
// as "carries work" and keeps the worktree, so a probe failure never over-reaps.
func UnlandedCount(wtPath string, git GitRunner) int {
	unlanded, _ := unlandedCountWithHalfCheckout(wtPath, git)
	return unlanded
}

func unlandedCountWithHalfCheckout(wtPath string, git GitRunner) (unlanded int, halfDeleted int) {
	rc, out := run(git, wtPath, []string{"status", "--porcelain"})
	if rc != 0 {
		return -1, 0
	}
	if deleted, half := countHalfCheckoutDeleted(out); half {
		return 0, deleted
	}
	if deleted, ok := countIndexDeletedOnly(out); ok && isEmptyIndexInitializingWorktree(wtPath, git) {
		return 0, deleted
	}
	n := 0
	for _, line := range strings.Split(out, "\n") {
		if !isIgnoredLeasePorcelainLine(line) {
			n++
		}
	}
	return n, 0
}

// TipIsAnchored reports whether a worktree's HEAD commit is reachable from a durable
// ref in the owner repo — a local branch, a remote-tracking branch, or a refs/fak
// preserving ref. Prepare CREATES a worktree detached at the base SHA, so a worktree
// whose only anchor is itself reads as cold under the lease/age/clean gates while
// carrying commits on no ref; reaping it orphans those commits to the next gc (issue
// #13522). This is the ORACLE for that fourth gate.
//
// FAIL-SAFE: a probe that cannot run, an empty HEAD, or an unresolvable commit reads
// as NOT anchored, so an unreadable repo keeps the worktree rather than losing work.
func TipIsAnchored(git GitRunner, ownerRoot, wtPath string) bool {
	rc, out := run(git, wtPath, []string{"rev-parse", "HEAD"})
	if rc != 0 {
		return false
	}
	head := strings.TrimSpace(out)
	if head == "" {
		return false
	}
	rc, refs := run(git, ownerRoot, []string{"for-each-ref", "--contains", head, "--format=%(refname)", "refs/heads", "refs/remotes", "refs/fak"})
	if rc != 0 {
		return false
	}
	return strings.TrimSpace(refs) != ""
}

// tipGateEnabled reports whether the fourth (tip-reachability) gate should run for
// this census. It is on only when the caller supplied an owner repo or an explicit
// oracle, so the compatibility entry points keep their three-gate behavior.
func tipGateEnabled(ownerRoot string, oracle func(string) bool) bool {
	return ownerRoot != "" || oracle != nil
}

// tipAnchorOracle is the single reachability probe: the injected oracle wins when
// present, otherwise the default TipIsAnchored reads the owner repo's refs.
func tipAnchorOracle(git GitRunner, opts ColdReapOptions, wtPath string) bool {
	if opts.TipAnchored != nil {
		return opts.TipAnchored(wtPath)
	}
	return TipIsAnchored(git, opts.OwnerRoot, wtPath)
}

// coldEligible is the PURE reap decision for ONE worktree: cold iff its lane lease is
// NOT live, it is at least ageFloor old, AND it carries no unlanded work. Returns the
// verdict, whether it was kept SOLELY for unlanded work, and a human reason for the
// ledger. Every keep-branch documents WHY the worktree was spared.
//
// unlanded is the UnlandedCount reading: 0 means nothing uncommitted, a positive count
// means real content, and -1 means the probe could not answer — which keeps the
// worktree, since an unreadable tree is the case where a wrong reap is least recoverable.
//
// This is the three-gate decision. The tip-reachability gate is applied by callers as
// an override AFTER this returns a cold verdict (see ColdReapListWithOptions), so a
// clean detached worktree whose HEAD is on no ref is kept without widening this
// signature.
func coldEligible(leaseLive bool, age, ageFloor time.Duration, unlanded int) (eligible, heldByWork bool, reason string) {
	if leaseLive {
		return false, false, "kept: worker lane lease still live"
	}
	if age < ageFloor {
		return false, false, fmt.Sprintf("kept: lease dead but age %s under grace floor %s",
			age.Round(time.Second), ageFloor.Round(time.Second))
	}
	if unlanded < 0 {
		return false, true, "kept: lease dead and past floor, but its working tree could not be read — refusing to reap what cannot be inspected"
	}
	if unlanded > 0 {
		return false, true, fmt.Sprintf("kept: lease dead and age %s past floor, but %d uncommitted entr%s remain — land or abandon before reaping",
			age.Round(time.Second), unlanded, plural(unlanded, "y", "ies"))
	}
	return true, false, fmt.Sprintf("cold: lease dead, age %s past grace floor %s, working tree clean",
		age.Round(time.Second), ageFloor.Round(time.Second))
}

// tipUnanchoredReason is the keep reason for the fourth gate: a worktree that is cold
// under the lease/age/clean gates but whose HEAD is reachable from no durable ref.
// Reaping it would orphan the only anchor of a unique commit (#13522).
func tipUnanchoredReason(age time.Duration) string {
	return fmt.Sprintf("kept: lease dead and age %s past floor, but its HEAD is an unlanded tip reachable from no ref — land it or preserve it (git update-ref refs/fak/preserved/<slug> <tip>) before reaping",
		age.Round(time.Second))
}

// plural picks the singular or plural suffix for n, so a reason line reads as prose
// ("1 uncommitted entry" / "9 uncommitted entries") in an operator-facing ledger.
func plural(n int, one, many string) string {
	if n == 1 {
		return one
	}
	return many
}

// worktreeLogicalBytes returns the complete logical file size beneath path. Any
// unreadable entry makes the estimate unknown; partial totals are never reported as
// complete. Symlinks are counted by their link metadata and never followed.
func worktreeLogicalBytes(path string) (int64, error) {
	var total int64
	err := filepath.WalkDir(path, func(_ string, entry fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		info, err := entry.Info()
		if err != nil {
			return err
		}
		if !info.IsDir() {
			total += info.Size()
		}
		return nil
	})
	if err != nil {
		return 0, err
	}
	return total, nil
}

// ColdReapList enumerates and plans with the bounded default census settings.
// It remains the compatibility entry point for callers that do not need progress.
func ColdReapList(root string, git GitRunner, now time.Time, ageFloor time.Duration, leaseLive LeaseLiveFn) []ColdWorktree {
	return ColdReapListWithOptions(root, git, now, ageFloor, leaseLive, ColdReapOptions{})
}

// ColdReapListWithOptions enumerates worker worktrees and decides which are cold,
// deleting nothing. Expensive per-tree status and size probes run under one explicit
// worker-pool ceiling. Results retain Count's order even though progress reflects
// actual completion order. A nil lease oracle fails toward live; status or size probe
// failures fail toward preserving work or reporting bytes unknown, respectively.
func ColdReapListWithOptions(root string, git GitRunner, now time.Time, ageFloor time.Duration, leaseLive LeaseLiveFn, opts ColdReapOptions) []ColdWorktree {
	if ageFloor <= 0 {
		ageFloor = DefaultColdAgeFloor
	}
	concurrency := opts.Concurrency
	if concurrency <= 0 {
		concurrency = DefaultColdReapConcurrency
	}
	size := opts.Size
	if size == nil {
		size = worktreeLogicalBytes
	}

	_, paths := Count(root, git)
	residuePaths := scanNoGitWorkerResidue(opts.WorktreeRoot, paths)
	totalPaths := len(paths) + len(residuePaths)
	out := make([]ColdWorktree, totalPaths)
	if totalPaths == 0 {
		return out
	}
	if concurrency > totalPaths {
		concurrency = totalPaths
	}

	type job struct {
		index   int
		path    string
		residue bool
	}
	type result struct {
		index int
		item  ColdWorktree
	}
	jobs := make(chan job)
	results := make(chan result)
	var workers sync.WaitGroup
	workers.Add(concurrency)
	for range concurrency {
		go func() {
			defer workers.Done()
			for work := range jobs {
				p := work.path
				if work.residue {
					item := classifyColdNoGitResidue(p, now, ageFloor, leaseLive, opts.ProcessAlive)
					if item.Eligible {
						if bytes, err := size(p); err == nil {
							item.ReclaimBytes = bytes
							item.ReclaimBytesKnown = true
						}
					}
					results <- result{index: work.index, item: item}
					continue
				}
				live := true
				if leaseLive != nil {
					live = leaseLive(p)
				}
				age := WorktreeAge(p, now)
				unlanded := 0
				halfDeleted := 0
				tipAnchored := true
				if !live && age >= ageFloor {
					unlanded, halfDeleted = unlandedCountWithHalfCheckout(p, git)
					if unlanded == 0 && tipGateEnabled(opts.OwnerRoot, opts.TipAnchored) {
						tipAnchored = tipAnchorOracle(git, opts, p)
					}
				}
				eligible, heldByWork, reason := coldEligible(live, age, ageFloor, unlanded)
				if eligible && halfDeleted > 0 {
					reason = fmt.Sprintf("cold: dead half-initialized checkout (%d missing tracked files, 0 local edits)", halfDeleted)
				}
				if eligible && !tipAnchored {
					eligible, heldByWork = false, true
					reason = tipUnanchoredReason(age)
				}
				item := ColdWorktree{
					Path: p, AgeSec: int64(age / time.Second), LeaseLive: live,
					Eligible: eligible, Reason: reason, Unlanded: unlanded,
					HeldByWork: heldByWork, TipAnchored: tipAnchored,
				}
				if eligible {
					if bytes, err := size(p); err == nil {
						item.ReclaimBytes = bytes
						item.ReclaimBytesKnown = true
					}
				}
				results <- result{index: work.index, item: item}
			}
		}()
	}
	go func() {
		for i, p := range paths {
			jobs <- job{index: i, path: p}
		}
		for i, p := range residuePaths {
			jobs <- job{index: len(paths) + i, path: p, residue: true}
		}
		close(jobs)
		workers.Wait()
		close(results)
	}()

	progress := ColdReapProgress{Total: totalPaths}
	for result := range results {
		out[result.index] = result.item
		progress.Completed++
		if result.item.Eligible {
			progress.Eligible++
			if result.item.ReclaimBytesKnown {
				progress.EligibleBytes += result.item.ReclaimBytes
				progress.EligibleBytesKnown++
			} else {
				progress.EligibleBytesUnknown++
			}
		}
		if opts.Progress != nil {
			opts.Progress(progress)
		}
	}
	return out
}

func scanNoGitWorkerResidue(wtRoot string, registered []string) []string {
	wtRoot = strings.TrimSpace(wtRoot)
	if wtRoot == "" {
		return nil
	}
	entries, err := os.ReadDir(wtRoot)
	if err != nil {
		return nil
	}
	regSet := make(map[string]bool, len(registered))
	for _, p := range registered {
		regSet[strings.ToLower(filepath.Clean(p))] = true
	}
	var out []string
	for _, entry := range entries {
		if entry.Type()&os.ModeSymlink != 0 || !entry.IsDir() || !IsWorkerWorktree(entry.Name()) {
			continue
		}
		p := filepath.Clean(filepath.Join(wtRoot, entry.Name()))
		if regSet[strings.ToLower(p)] {
			continue
		}
		if !noGitResidueMissingGitMarker(p) {
			continue
		}
		out = append(out, p)
	}
	sort.Strings(out)
	return out
}

func noGitResidueMissingGitMarker(wtPath string) bool {
	_, err := os.Lstat(filepath.Join(wtPath, ".git"))
	return os.IsNotExist(err)
}

func hasLivePrepareLock(wtPath string, now time.Time, alive ProcessLiveFn) bool {
	lockPath := prepareLockPath(wtPath)
	info, err := os.Stat(lockPath)
	if os.IsNotExist(err) {
		return false
	}
	if err != nil {
		return true
	}
	pid := readPrepareLockPID(lockPath)
	if pid > 0 {
		if alive == nil {
			alive = processalive.Check
		}
		return alive(pid)
	}
	return now.Sub(info.ModTime()) <= prepareLockStaleFloor
}

func noGitResidueAge(wtPath string, now time.Time) (time.Duration, bool) {
	latest, _, _, err := residueStats(wtPath)
	if err != nil {
		return 0, false
	}
	d := now.Sub(latest)
	if d < 0 {
		d = 0
	}
	return d, true
}

func noGitResidueOwnerLive(wtPath string, alive ProcessLiveFn) (bool, string) {
	if alive == nil {
		alive = processalive.Check
	}
	if meta, err := readPoolMember(wtPath); err == nil {
		if meta.Owner.PID > 0 && alive(meta.Owner.PID) {
			return true, "kept: pool owner process still live"
		}
	} else if _, statErr := os.Stat(poolMemberPath(wtPath)); statErr == nil {
		return true, "kept: pool metadata unreadable"
	}
	if stamp, err := readOwnerStamp(wtPath); err == nil {
		if stamp.PID > 0 && alive(stamp.PID) {
			return true, "kept: owner process still live"
		}
	} else if _, statErr := os.Stat(OwnerStampPath(wtPath)); statErr == nil {
		return true, "kept: owner stamp unreadable"
	}
	if lease, err := ReadWorkerLease(wtPath); err == nil {
		if lease.PID > 0 && alive(lease.PID) {
			return true, "kept: worker lease process still live"
		}
	} else if !os.IsNotExist(err) {
		return true, "kept: worker lease unreadable"
	}
	return false, ""
}

func classifyColdNoGitResidue(wtPath string, now time.Time, ageFloor time.Duration, leaseLive LeaseLiveFn, processAlive ProcessLiveFn) ColdWorktree {
	live := true
	if leaseLive != nil {
		live = leaseLive(wtPath)
	}
	age, ageOK := noGitResidueAge(wtPath, now)
	item := ColdWorktree{
		Path:         wtPath,
		AgeSec:       int64(age / time.Second),
		LeaseLive:    live,
		TipAnchored:  true,
		NoGitResidue: true,
	}
	if !noGitResidueMissingGitMarker(wtPath) {
		item.Reason = "kept: git marker present"
		return item
	}
	if live {
		item.Reason = "kept: worker lane lease still live"
		return item
	}
	if hasLivePrepareLock(wtPath, now, processAlive) {
		item.Reason = "kept: prepare lock still live"
		return item
	}
	if ownerLive, reason := noGitResidueOwnerLive(wtPath, processAlive); ownerLive {
		item.Reason = reason
		return item
	}
	if !ageOK {
		item.Reason = "kept: partial-delete residue unreadable"
		return item
	}
	if age < ageFloor {
		item.Reason = fmt.Sprintf("kept: lease dead but age %s under grace floor %s",
			age.Round(time.Second), ageFloor.Round(time.Second))
		return item
	}
	item.Eligible = true
	item.Reason = fmt.Sprintf("cold: partial-delete residue missing .git, age %s past grace floor %s, no live lock or owner",
		age.Round(time.Second), ageFloor.Round(time.Second))
	return item
}

func ReapColdNoGitResidue(wtPath string, now time.Time, ageFloor time.Duration, leaseLive LeaseLiveFn, processAlive ProcessLiveFn, apply bool) Result {
	clean := filepath.Clean(strings.TrimSpace(wtPath))
	if !IsWorkerWorktree(clean) {
		return Result{OK: false, Code: "REAP_PATH_REFUSED", Path: clean, Preserved: true, Reason: "refusing to reap non-worker path"}
	}
	if now.IsZero() {
		now = time.Now()
	}
	if ageFloor <= 0 {
		ageFloor = DefaultColdAgeFloor
	}
	item := classifyColdNoGitResidue(clean, now, ageFloor, leaseLive, processAlive)
	if !item.Eligible {
		return Result{OK: false, Code: ReapCodeProofRefused, Path: clean, Preserved: true, Reason: item.Reason}
	}
	if !apply {
		return Result{OK: true, Path: clean, Reason: "dry-run: " + item.Reason}
	}
	if err := safeRemoveAll(clean); err != nil {
		return Result{OK: false, Code: ReapCodeProofRefused, Path: clean, Preserved: true, Reason: "residue removal failed", Detail: err.Error()}
	}
	if _, err := os.Stat(clean); !os.IsNotExist(err) {
		return Result{OK: false, Code: ReapCodeProofRefused, Path: clean, Preserved: true, Reason: "residue remains after removal"}
	}
	removePoolMemberState(clean)
	removeOwnerStamp(clean)
	return Result{OK: true, Code: ReapCodeRemoved, Path: clean, Removed: true, Reason: item.Reason}
}

func ArchiveStaleDirtyDir(now time.Time) string {
	if now.IsZero() {
		now = time.Now()
	}
	base := os.Getenv("LOCALAPPDATA")
	if base == "" {
		base = os.TempDir()
	}
	return filepath.Join(base, "Fleet", "watchdog", "worktree-archive", now.Format("2006-01-02"), "stale-dirty")
}

func ArchiveStaleDirtyWorktree(wtPath, archiveDir string, now time.Time) (string, error) {
	if now.IsZero() {
		now = time.Now()
	}
	clean := filepath.Clean(wtPath)
	name := filepath.Base(clean)
	if name == "" || name == "." || name == string(filepath.Separator) {
		return "", fmt.Errorf("invalid worktree path for archive: %q", wtPath)
	}
	if strings.TrimSpace(archiveDir) == "" {
		archiveDir = ArchiveStaleDirtyDir(now)
	}
	if err := os.MkdirAll(archiveDir, 0o700); err != nil {
		return "", err
	}
	dst := filepath.Join(archiveDir, name+".zip")
	if err := zipDirectory(clean, dst); err != nil {
		return "", err
	}
	if err := verifyArchiveZip(dst); err != nil {
		return "", err
	}
	return filepath.ToSlash(dst), nil
}

func verifyArchiveZip(path string) error {
	st, err := os.Stat(path)
	if err != nil {
		return err
	}
	if st.Size() == 0 {
		return fmt.Errorf("archive zip is empty: %s", path)
	}
	r, err := zip.OpenReader(path)
	if err != nil {
		return fmt.Errorf("archive zip unreadable: %w", err)
	}
	n := len(r.File)
	if closeErr := r.Close(); closeErr != nil {
		return closeErr
	}
	if n == 0 {
		return fmt.Errorf("archive zip contains no entries: %s", path)
	}
	return nil
}
