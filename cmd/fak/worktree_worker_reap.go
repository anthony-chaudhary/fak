package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/leaseref"
	"github.com/anthony-chaudhary/fak/internal/procguard"
	"github.com/anthony-chaudhary/fak/internal/workerworktree"
	"github.com/anthony-chaudhary/fak/internal/worktree"
	"github.com/anthony-chaudhary/fak/internal/worktreeprune"
	"github.com/anthony-chaudhary/fak/internal/worktreereapcli"
	"github.com/anthony-chaudhary/fak/pkg/worktreecheck"
)

const (
	ReapCodePrestateUnknown = "REAP_PRESTATE_UNKNOWN"
)

func worktreeWorkerReap(argv []string) {
	flags := flag.NewFlagSet("worktree worker reap", flag.ExitOnError)
	worktree := flags.String("worktree", "", "the worker's managed worktree dir (single-worktree mode)")
	supersededBy := flags.String("superseded-by", "", "single-worktree mode: authorize dirty cleanup only when this commit is on trunk and byte-equivalent to the worktree")
	maxWait := flags.Duration("max-wait", 10*time.Second, "single-worktree mode: shared wall-clock deadline for inspection, verification, and removal")
	dryRun := flags.Bool("dry-run", false, "single-worktree mode: read-only proof preview (registration, anchor and content proof); releases and removes nothing")
	allCold := flags.Bool("all-cold", false, "bulk mode: enumerate ALL worker worktrees and reap only the COLD ones (dead lane lease, past the age floor, and clean). DRY-RUN unless --apply")
	apply := flags.Bool("apply", false, "with --all-cold, actually delete the cold worktrees (default: dry-run report only). Env "+worktreeColdApplyEnv+"=apply is equivalent")
	ageFloorMin := flags.Int("age-floor-min", int(workerworktree.DefaultColdAgeFloor/time.Minute), "with --all-cold, the age grace floor in minutes — a dead-lease worktree younger than this is kept")
	evenIfUnlanded := flags.Bool("even-if-unlanded", false, "with --all-cold, ALSO reap worktrees kept only because they still hold uncommitted work. DESTROYS that work — for reclaiming disk once the diffs are known to be abandoned")
	archiveStaleDirty := flags.Duration("archive-stale-dirty", 0, "with --all-cold, archive dead-lease dirty worktrees older than this duration into a verified zip under worktree-archive/<date>/stale-dirty/ before reaping (0 disables)")
	root := flags.String("root", "", "repo root (default: discover from cwd)")
	flags.Parse(argv)

	repoRoot := worktreeWorkerRoot(*root)
	if *allCold {
		effectiveApply := *apply || strings.EqualFold(strings.TrimSpace(os.Getenv(worktreeColdApplyEnv)), "apply")
		// This command's typed decision ledger is already the before/apply receipt.
		// The generic lifecycle wrapper would run a second serial git-status census
		// across every worktree before this bounded classifier can start.
		worktreeWorkerReapAllColdWithArchive(repoRoot, effectiveApply, time.Duration(*ageFloorMin)*time.Minute, *evenIfUnlanded, *archiveStaleDirty, "")
		return
	}
	if strings.TrimSpace(*worktree) == "" {
		fmt.Fprintln(os.Stderr, "fak worktree worker reap: --worktree is required (or pass --all-cold for the bulk cold sweep)")
		os.Exit(2)
	}
	if *dryRun {
		if code := worktreereapcli.RunSinglePreview(os.Stdout, os.Stderr, repoRoot, strings.TrimSpace(*worktree), strings.TrimSpace(*supersededBy), *maxWait); code != 0 {
			os.Exit(code)
		}
		return
	}
	if code := worktreereapcli.RunSingle(os.Stdout, os.Stderr, repoRoot, strings.TrimSpace(*worktree), strings.TrimSpace(*supersededBy), *maxWait); code != 0 {
		os.Exit(code)
	}
}

func worktreeWorkerGC(argv []string) {
	flags := flag.NewFlagSet("worktree worker gc", flag.ExitOnError)
	receiptDir := flags.String("receipt-dir", "", "fresh absolute directory outside worker roots for atomic before.json/result.json receipts")
	var targets []string
	flags.Func("worktree", "restrict GC to this exact registered absolute path (repeatable; owner release and evidence disposition must already be reviewed)", func(path string) error { targets = append(targets, path); return nil })
	maxAge := flags.Duration("max-age", workerworktree.DefaultColdAgeFloor, "minimum owner-stamp age before a dead-owner/released-lease worktree is eligible (for example 30m, 24h)")
	dryRun := flags.Bool("dry-run", false, "list candidates and delete nothing (this is already the default)")
	apply := flags.Bool("apply", false, "force-remove selected worktrees and prune git administrative entries")
	candidates := flags.Bool("candidates", false, "collect leaked land-verify candidate checkouts (.fak-cand-validate-*) whose creating process is gone, instead of worker worktrees")
	legacyMaxAge := flags.Duration("legacy-max-age", workerworktree.LegacyCandidateMaxAge, "with --candidates, minimum untouched age before a candidate whose name carries no owner identity is eligible")
	root := flags.String("root", "", "repo root (default: discover from cwd)")
	flags.Parse(argv)
	if flags.NArg() != 0 {
		fmt.Fprintln(os.Stderr, "fak worktree worker gc: unexpected positional arguments")
		os.Exit(2)
	}
	if *dryRun && *apply {
		fmt.Fprintln(os.Stderr, "fak worktree worker gc: --dry-run and --apply are mutually exclusive")
		os.Exit(2)
	}
	repoRoot := worktreeWorkerRoot(*root)
	if *candidates && (*receiptDir != "" || len(targets) > 0) {
		fmt.Fprintln(os.Stderr, "fak worktree worker gc: --candidates cannot be combined with --receipt-dir or --worktree")
		os.Exit(2)
	}
	if *candidates {
		worktreeWorkerGCCandidates(repoRoot, *apply, *legacyMaxAge)
		return
	}
	report := workerworktree.GarbageCollect(repoRoot, nil, workerworktree.GCOptions{
		Targets:      targets,
		ReceiptDir:   *receiptDir,
		Now:          time.Now(),
		MaxAge:       *maxAge,
		Apply:        *apply,
		ProcessAlive: dispatchPIDAlive,
		LeaseLive:    worktreeStampedLeaseOracle(repoRoot, time.Now()),
	})
	worktreeWorkerEmit(report)
	if *apply {
		fmt.Fprintf(os.Stderr, "reaped %d/%d owner-dead, lease-released worktrees (apply)\n", report.Reaped, report.WouldReap)
	} else {
		fmt.Fprintf(os.Stderr, "would reap %d owner-dead, lease-released worktrees, 0 deleted (dry-run; pass --apply to collect)\n", report.WouldReap)
	}
	if len(report.Failures) > 0 {
		os.Exit(1)
	}
}

// worktreeWorkerGCCandidates collects the verify-only candidate checkouts a killed
// land or exec-witness run leaves behind. Both families are swept in every parent a
// full sweep must cover (the sibling parent and/or the system temp directory); a
// land already sweeps a few before creating its own, this is the unbounded operator
// form. Dry-run unless apply.
func worktreeWorkerGCCandidates(repoRoot string, apply bool, legacyMaxAge time.Duration) {
	parents := worktreecheck.TopologyCandidateParents(repoRoot)
	now := time.Now()
	reports := make([]worktreecheck.SweepReport, 0, len(parents))
	for _, parent := range parents {
		reports = append(reports, worktreecheck.Sweep(repoRoot, parent, worktreecheck.SweepOptions{
			Now:          now,
			LegacyMaxAge: legacyMaxAge,
			Apply:        apply,
		}))
	}

	// A single parent keeps the historical single-report JSON shape. A multi-parent
	// sweep (a sibling-escaping workspace scans both the sibling dir and temp) wraps
	// the per-parent reports in one top-level receipt with roll-up counts.
	if len(reports) == 1 {
		report := reports[0]
		worktreeWorkerEmit(report)
		worktreeWorkerGCCandidatesSummary(apply, report.Reaped, report.WouldReap, report.Parent, len(report.Failures))
		if len(report.Failures) > 0 {
			os.Exit(1)
		}
		return
	}

	out := worktreeGCCandidatesOut{
		Mode:    "dry-run",
		Parents: parents,
		Reports: reports,
	}
	if apply {
		out.Mode = "apply"
	}
	failures := 0
	for _, report := range reports {
		scanned, reaped, kept := worktreecheck.Counts(report)
		out.Scanned += scanned
		out.WouldReap += report.WouldReap
		out.Reaped += reaped
		out.Kept += kept
		failures += len(report.Failures)
	}
	worktreeWorkerEmit(out)
	worktreeWorkerGCCandidatesSummary(apply, out.Reaped, out.WouldReap, strings.Join(parents, ", "), failures)
	if failures > 0 {
		os.Exit(1)
	}
}

// worktreeGCCandidatesOut is the multi-parent receipt: one nested report per parent
// plus the roll-up the operator reads first. The single-parent case keeps emitting
// the bare CandidateSweepReport for backward compatibility.
type worktreeGCCandidatesOut struct {
	Mode      string                      `json:"mode"`
	Parents   []string                    `json:"parents"`
	Reports   []worktreecheck.SweepReport `json:"reports"`
	Scanned   int                         `json:"scanned"`
	WouldReap int                         `json:"would_reap"`
	Reaped    int                         `json:"reaped"`
	Kept      int                         `json:"kept"`
}

func worktreeWorkerGCCandidatesSummary(apply bool, reaped, wouldReap int, where string, failures int) {
	if apply {
		fmt.Fprintf(os.Stderr, "reaped %d/%d owner-gone verify candidates in %s (%d failures)\n", reaped, wouldReap, where, failures)
	} else {
		fmt.Fprintf(os.Stderr, "would reap %d owner-gone verify candidates in %s, 0 deleted (dry-run; pass --apply to collect)\n", wouldReap, where)
	}
}

// worktreeColdApplyEnv opts the bulk cold sweep into DELETING rather than reporting.
// The sweep DEFAULTS to a dry-run — it deletes only under an explicit apply opt-in
// (this env set to "apply", or the --apply flag) — mirroring the census keep-side
// default the sibling deleters land (#5079 grace-prune, #5349 growthgate's
// FAK_GARDEN_GROWTH_COLLECT=apply). A false reap of a live worker's worktree corrupts
// an in-flight land, so the collect side is never the default.
const worktreeColdApplyEnv = "FAK_WORKTREE_COLD_COLLECT"

// worktreeColdReapItem is one worktree's line in the bulk-sweep ledger: the pure
// cold decision (path, age, lease-live, eligible, reason) plus its on-disk bytes and,
// under --apply, whether it was actually removed.
type worktreeColdReapItem struct {
	workerworktree.ColdWorktree
	// BytesKnown and Bytes are retained for existing JSON consumers. They mirror
	// the provenance-honest reclaim fields on ColdWorktree.
	BytesKnown  bool   `json:"bytes_known"`
	Bytes       int64  `json:"bytes"`
	Removed     bool   `json:"removed,omitempty"`
	ArchivePath string `json:"archive_path,omitempty"`
}

// worktreeColdReapFailure records a worktree that was reapable in the planning
// snapshot but failed one of the apply-time revalidation or removal checks.
type worktreeColdReapFailure struct {
	Path   string `json:"path"`
	Reason string `json:"reason"`
}

// worktreeColdReapOut is the single JSON object the bulk cold sweep prints: the mode
// (dry-run|apply), the age floor, the per-worktree decision ledger, and the roll-up
// counts/bytes. In dry-run Reaped is always 0 and Bytes is the reclaimable total.
type worktreeColdReapOut struct {
	Mode                 string                    `json:"mode"`
	AgeFloorMin          int                       `json:"age_floor_min"`
	Worktrees            []worktreeColdReapItem    `json:"worktrees"`
	Failures             []worktreeColdReapFailure `json:"failures"`
	WouldReap            int                       `json:"would_reap"`
	Reaped               int                       `json:"reaped"`
	Bytes                int64                     `json:"bytes"`
	EligibleBytes        int64                     `json:"eligible_bytes"`
	EligibleBytesKnown   int                       `json:"eligible_bytes_known"`
	EligibleBytesUnknown int                       `json:"eligible_bytes_unknown"`
	ReapedBytes          int64                     `json:"reaped_bytes"`
	ReapedBytesKnown     int                       `json:"reaped_bytes_known"`
	ReapedBytesUnknown   int                       `json:"reaped_bytes_unknown"`
	// HeldByWork counts the worktrees that cleared the lease and age gates and were
	// kept only because they still carry uncommitted work, with their reclaimable
	// bytes. Reported separately from the generic keep because it is a triage queue,
	// not a wait: that disk comes back only once each diff is landed or abandoned.
	HeldByWork             int                                    `json:"held_by_work"`
	HeldByWorkBytes        int64                                  `json:"held_by_work_bytes"`
	HeldByWorkBytesUnknown int                                    `json:"held_by_work_bytes_unknown"`
	ArchivedStaleDirty     int                                    `json:"archived_stale_dirty,omitempty"`
	UnregisteredResidue    []workerworktree.ResidueItem           `json:"unregistered_residue,omitempty"`
	LockedInitializing     []worktreeprune.LockedInitializingItem `json:"locked_initializing,omitempty"`
	HuskDirs               *worktree.HuskPruneReport              `json:"husk_dirs,omitempty"`
}

// worktreeWorkerReapAllCold is the bulk cold sweep (#5351): enumerate every worker
// worktree, decide which are COLD (dead lane lease, past the age floor, and clean) via
// the pure workerworktree.ColdReapList plan, and — only under an explicit apply opt-in —
// Reap each cold one with the SAME per-id workerworktree.Reap the single mode uses.
// The default is a DRY-RUN that ledgers the would-reap set and deletes nothing.
func worktreeWorkerReapAllCold(repoRoot string, apply bool, ageFloor time.Duration, evenIfUnlanded bool) {
	worktreeWorkerReapAllColdWithArchiveTo(repoRoot, apply, ageFloor, evenIfUnlanded, 0, "", os.Stdout, os.Stderr)
}

func worktreeWorkerReapAllColdWithArchive(repoRoot string, apply bool, ageFloor time.Duration, evenIfUnlanded bool, archiveStaleDirty time.Duration, archiveDir string) {
	worktreeWorkerReapAllColdWithArchiveTo(repoRoot, apply, ageFloor, evenIfUnlanded, archiveStaleDirty, archiveDir, os.Stdout, os.Stderr)
}

func worktreeWorkerReapAllColdTo(repoRoot string, apply bool, ageFloor time.Duration, evenIfUnlanded bool, stdout, stderr io.Writer) {
	worktreeWorkerReapAllColdWithArchiveTo(repoRoot, apply, ageFloor, evenIfUnlanded, 0, "", stdout, stderr)
}

func worktreeWorkerReapAllColdWithArchiveTo(repoRoot string, apply bool, ageFloor time.Duration, evenIfUnlanded bool, archiveStaleDirty time.Duration, archiveDir string, stdout, stderr io.Writer) {
	if !apply && strings.EqualFold(strings.TrimSpace(os.Getenv(worktreeColdApplyEnv)), "apply") {
		apply = true
	}
	now := time.Now()
	progress := json.NewEncoder(stderr)
	progress.SetEscapeHTML(false)
	out := worktreeColdReapReportWithArchiveOptionsAndProbes(
		repoRoot, apply, ageFloor, archiveStaleDirty, archiveDir, now, evenIfUnlanded,
		workerworktree.ColdReapOptions{
			Concurrency: worktreeColdStatusConcurrency,
			Progress: func(event workerworktree.ColdReapProgress) {
				_ = progress.Encode(event)
			},
		},
		worktreeColdProcessSnapshot,
		worktreeColdProcessLive,
		func(root, path string) workerworktree.Result {
			return workerworktree.ForceReap(root, path, nil)
		},
	)
	residueOpts := workerworktree.ResidueOptions{Repo: repoRoot, Now: now, AgeFloor: ageFloor}
	residue, residueErr := workerworktree.CollectUnregisteredResidue(repoRoot, residueOpts)
	if residueErr == nil && apply {
		residue, residueErr = workerworktree.ApplyUnregisteredResidue(residue, residueOpts)
	}
	out.UnregisteredResidue = residue
	if residueErr != nil {
		out.Failures = append(out.Failures, worktreeColdReapFailure{Path: "unregistered-residue", Reason: residueErr.Error()})
	}
	if commonDir, cerr := worktreeprune.CommonDir(repoRoot); cerr == nil {
		initItems, initErr := worktreeprune.PruneLockedInitializing(commonDir, worktreeprune.PruneLockedInitializingOptions{
			Now:            now,
			Grace:          ageFloor,
			Apply:          apply,
			UnlockExisting: false,
			IsLive:         workerworktree.IsLockedInitializingOwnerLive,
		})
		if initErr != nil {
			out.Failures = append(out.Failures, worktreeColdReapFailure{Path: "locked-initializing", Reason: initErr.Error()})
		} else {
			for i := range initItems {
				if initItems[i].CheckoutExists && initItems[i].Reason == "kept: checkout_exists" && workerworktree.IsWorkerWorktree(initItems[i].WorktreeDir) {
					initItems[i].Eligible = true
					initItems[i].Reason = "eligible: locked_initializing_worker_stale"
					if apply {
						if res := workerworktree.ForceReap(repoRoot, initItems[i].WorktreeDir, nil); res.Removed {
							initItems[i].Removed = true
						}
					}
				}
			}
			out.LockedInitializing = initItems
		}
	}
	if huskReport, huskErr := worktree.NewManager(repoRoot).PruneHuskDirs(context.Background(), worktree.HuskPruneOptions{
		Apply:    apply,
		AgeFloor: ageFloor,
		Now:      now,
		IsLive:   newCachedColdProcessLive(),
	}); huskErr != nil {
		out.Failures = append(out.Failures, worktreeColdReapFailure{Path: "husk-dirs", Reason: huskErr.Error()})
	} else if huskReport != nil && huskReport.ScannedCount > 0 {
		out.HuskDirs = huskReport
	}
	final := json.NewEncoder(stdout)
	final.SetEscapeHTML(false)
	_ = final.Encode(out)
	// Progress and human summaries stay on stderr so stdout remains the single
	// backward-compatible final JSON receipt.
	kept := len(out.Worktrees) - out.WouldReap
	if apply {
		fmt.Fprintf(stderr, "reaped %d/%d cold worktrees (%s), %d kept (apply)\n",
			out.Reaped, out.WouldReap, coldReapBytesSummary(out.ReapedBytes, out.ReapedBytesUnknown), kept)
	} else {
		fmt.Fprintf(stderr, "would reap %d cold worktrees (%s), 0 deleted (dry-run; pass --apply to collect), %d kept\n",
			out.WouldReap, coldReapBytesSummary(out.EligibleBytes, out.EligibleBytesUnknown), kept)
	}
	// Unlanded work is called out on its own line: it is the one keep-reason the
	// operator must ACT on, and folding it into the "kept" tally is what let 17
	// worktrees of unlanded diffs read as ordinary reclaimable disk.
	if out.HeldByWork > 0 {
		verb := "held"
		if evenIfUnlanded {
			verb = "REAPED DESPITE"
		}
		fmt.Fprintf(stderr, "%s %d worktree(s) by unlanded work (%s) — land or abandon each before reclaiming\n",
			verb, out.HeldByWork, coldReapBytesSummary(out.HeldByWorkBytes, out.HeldByWorkBytesUnknown))
	}
}

func coldReapBytesSummary(known int64, unknown int) string {
	switch {
	case unknown == 0:
		return humanBytes(known)
	case known == 0:
		return fmt.Sprintf("unknown for %d worktree(s)", unknown)
	default:
		return fmt.Sprintf("%s known + %d worktree(s) unknown", humanBytes(known), unknown)
	}
}

// worktreeColdReapReport is the core of the bulk cold sweep, split out so a test drives
// it directly against a real repo without going through argv/stdout. It enumerates the
// worker worktrees, decides the cold set via workerworktree.ColdReapList under the
// lease-liveness gate, and — only when apply is true — Reaps each cold one. It NEVER
// deletes in dry-run: Reaped/ReapedBytes stay 0 and Bytes is the reclaimable total.
func worktreeColdReapReport(repoRoot string, apply bool, ageFloor time.Duration, now time.Time, evenIfUnlanded bool) worktreeColdReapOut {
	return worktreeColdReapReportWithOptions(repoRoot, apply, ageFloor, now, evenIfUnlanded, workerworktree.ColdReapOptions{})
}

func worktreeColdReapReportWithOptions(repoRoot string, apply bool, ageFloor time.Duration, now time.Time, evenIfUnlanded bool, coldOpts workerworktree.ColdReapOptions) worktreeColdReapOut {
	return worktreeColdReapReportWithOptionsAndProbes(
		repoRoot, apply, ageFloor, now, evenIfUnlanded, coldOpts,
		worktreeColdProcessSnapshot,
		worktreeColdProcessLive,
		func(root, path string) workerworktree.Result {
			return workerworktree.ForceReap(root, path, nil)
		},
	)
}

// worktreeColdReapReportWithProbes separates the two destructive-seam probes so
// tests can make process liveness change between planning and apply and can prove
// that a refused reap never reaches workerworktree.Reap.
func worktreeColdReapReportWithProbes(
	repoRoot string,
	apply bool,
	ageFloor time.Duration,
	now time.Time,
	evenIfUnlanded bool,
	processSnapshot func(paths []string) (map[string]bool, error),
	processLive func(path string) (bool, error),
	reap func(root, path string) workerworktree.Result,
) worktreeColdReapOut {
	return worktreeColdReapReportWithOptionsAndProbes(repoRoot, apply, ageFloor, now, evenIfUnlanded, workerworktree.ColdReapOptions{}, processSnapshot, processLive, reap)
}

func worktreeColdReapReportWithOptionsAndProbes(
	repoRoot string,
	apply bool,
	ageFloor time.Duration,
	now time.Time,
	evenIfUnlanded bool,
	coldOpts workerworktree.ColdReapOptions,
	processSnapshot func(paths []string) (map[string]bool, error),
	processLive func(path string) (bool, error),
	reap func(root, path string) workerworktree.Result,
) worktreeColdReapOut {
	return worktreeColdReapReportWithArchiveOptionsAndProbes(
		repoRoot, apply, ageFloor, 0, "", now, evenIfUnlanded, coldOpts, processSnapshot, processLive, reap,
	)
}

func worktreeColdReapReportWithArchiveOptionsAndProbes(
	repoRoot string,
	apply bool,
	ageFloor time.Duration,
	archiveStaleDirty time.Duration,
	archiveDir string,
	now time.Time,
	evenIfUnlanded bool,
	coldOpts workerworktree.ColdReapOptions,
	processSnapshot func(paths []string) (map[string]bool, error),
	processLive func(path string) (bool, error),
	reap func(root, path string) workerworktree.Result,
) worktreeColdReapOut {
	if ageFloor <= 0 {
		ageFloor = workerworktree.DefaultColdAgeFloor
	}
	if processSnapshot == nil {
		processSnapshot = func([]string) (map[string]bool, error) {
			return nil, fmt.Errorf("process liveness snapshot is unavailable")
		}
	}
	if processLive == nil {
		processLive = func(string) (bool, error) {
			return true, fmt.Errorf("process liveness probe is unavailable")
		}
	}
	if reap == nil {
		reap = func(_, path string) workerworktree.Result {
			return workerworktree.Result{Path: path, Reason: "reap function is unavailable"}
		}
	}
	oracle := worktreeLiveLeaseOracle(repoRoot, now)
	if coldOpts.Concurrency <= 0 {
		coldOpts.Concurrency = worktreeColdStatusConcurrency
	}
	// The repo root anchors each worktree's HEAD. Setting it lets the bulk classifier
	// KEEP a clean detached worktree whose tip is reachable from no ref instead of
	// reaping it and orphaning a unique commit (#13522).
	if coldOpts.OwnerRoot == "" {
		coldOpts.OwnerRoot = repoRoot
	}
	plan := workerworktree.ColdReapListWithOptions(repoRoot, nil, now, ageFloor, oracle, coldOpts)
	return worktreeColdReapReportFromPlanWithArchive(
		repoRoot,
		apply,
		ageFloor,
		archiveStaleDirty,
		archiveDir,
		now,
		evenIfUnlanded,
		plan,
		processSnapshot,
		processLive,
		reap,
	)
}

// worktreeColdReapReportFromPlan reduces one immutable eligibility snapshot into
// either a dry-run or apply receipt. Apply may refuse a planned item during its
// final safety revalidation, but it never re-enumerates or substitutes a second
// eligible set.
func worktreeColdReapReportFromPlan(
	repoRoot string,
	apply bool,
	ageFloor time.Duration,
	evenIfUnlanded bool,
	plan []workerworktree.ColdWorktree,
	processSnapshot func(paths []string) (map[string]bool, error),
	processLive func(path string) (bool, error),
	reap func(root, path string) workerworktree.Result,
) worktreeColdReapOut {
	return worktreeColdReapReportFromPlanWithArchive(
		repoRoot, apply, ageFloor, 0, "", time.Now(), evenIfUnlanded, plan, processSnapshot, processLive, reap,
	)
}

func worktreeColdReapReportFromPlanWithArchive(
	repoRoot string,
	apply bool,
	ageFloor time.Duration,
	archiveStaleDirty time.Duration,
	archiveDir string,
	now time.Time,
	evenIfUnlanded bool,
	plan []workerworktree.ColdWorktree,
	processSnapshot func(paths []string) (map[string]bool, error),
	processLive func(path string) (bool, error),
	reap func(root, path string) workerworktree.Result,
) worktreeColdReapOut {
	out := worktreeColdReapOut{
		Mode:        "dry-run",
		AgeFloorMin: int(ageFloor / time.Minute),
		Worktrees:   make([]worktreeColdReapItem, 0, len(plan)),
		Failures:    make([]worktreeColdReapFailure, 0),
	}
	if apply {
		out.Mode = "apply"
	}
	if now.IsZero() {
		now = time.Now()
	}
	processesByPath, processSnapshotErr := batchColdProcessRefsWithArchive(plan, evenIfUnlanded, archiveStaleDirty, now, processSnapshot)
	for _, c := range plan {
		item := worktreeColdReapItem{
			ColdWorktree: c,
			BytesKnown:   c.ReclaimBytesKnown,
			Bytes:        c.ReclaimBytes,
		}
		staleDirtyEligible := archiveStaleDirty > 0 && !c.LeaseLive && c.HeldByWork && workerworktree.WorktreeAge(c.Path, now) >= archiveStaleDirty
		// The override promotes ONLY the unlanded-work keeps. A live lease or a
		// worktree under the age floor stays kept either way: those protect an
		// in-flight land, which no disk-reclamation flag should be able to override.
		shouldReap := c.Eligible || (evenIfUnlanded && c.HeldByWork) || staleDirtyEligible
		if c.HeldByWork {
			out.HeldByWork++
			if item.BytesKnown {
				out.HeldByWorkBytes += item.Bytes
			} else {
				out.HeldByWorkBytesUnknown++
			}
		}
		if shouldReap {
			switch {
			case processSnapshotErr != nil:
				shouldReap = false
				item.Eligible = false
				item.Reason = "kept: process liveness probe failed: " + processSnapshotErr.Error()
			case processesByPath[c.Path]:
				shouldReap = false
				item.Eligible = false
				item.Reason = "kept: an active process still references this worktree"
			}
		}
		var beforeModTime time.Time
		if shouldReap {
			fi, err := os.Stat(c.Path)
			if err != nil {
				shouldReap = false
				item.Eligible = false
				item.Reason = "kept: worktree modtime could not be read: " + err.Error()
			} else {
				beforeModTime = fi.ModTime()
			}
		}
		if shouldReap {
			out.WouldReap++
			if item.ReclaimBytesKnown {
				out.Bytes += item.ReclaimBytes
				out.EligibleBytes += item.ReclaimBytes
				out.EligibleBytesKnown++
			} else {
				out.EligibleBytesUnknown++
			}
			if apply {
				applyNow := time.Now()
				applyOracle := worktreeLiveLeaseOracle(repoRoot, applyNow)
				leaseLive := applyOracle(c.Path)
				applyProcessLive, applyProcessErr := processLive(c.Path)
				currentInfo, modErr := os.Stat(c.Path)

				failureReason := ""
				switch {
				case leaseLive:
					failureReason = "lease_live"
				case !staleDirtyEligible && workerworktree.UnlandedCount(c.Path, nil) != 0:
					failureReason = "unlanded_work"
				case !staleDirtyEligible && !workerworktree.TipIsAnchored(nil, repoRoot, c.Path):
					// The tip became unreachable between plan and apply; refuse the
					// reap rather than orphan a unique commit (#13522).
					failureReason = "unlanded_tip"
				case staleDirtyEligible && workerworktree.WorktreeAge(c.Path, now) < archiveStaleDirty:
					failureReason = "too_young"
				case applyProcessErr != nil:
					failureReason = "process_probe_error"
				case applyProcessLive:
					failureReason = "process_live"
				case modErr != nil:
					failureReason = "modtime_unreadable"
				case !currentInfo.ModTime().Equal(beforeModTime):
					failureReason = "modtime_changed"
				}
				if failureReason != "" {
					out.Failures = append(out.Failures, worktreeColdReapFailure{Path: c.Path, Reason: failureReason})
					out.Worktrees = append(out.Worktrees, item)
					continue
				}

				if staleDirtyEligible {
					archPath, archErr := workerworktree.ArchiveStaleDirtyWorktree(c.Path, archiveDir, now)
					if archErr != nil {
						out.Failures = append(out.Failures, worktreeColdReapFailure{Path: c.Path, Reason: "archive_failed: " + archErr.Error()})
						out.Worktrees = append(out.Worktrees, item)
						continue
					}
					item.ArchivePath = archPath
				}

				res := reap(repoRoot, c.Path)
				_, statErr := os.Stat(c.Path)
				switch {
				case !res.Removed:
					out.Failures = append(out.Failures, worktreeColdReapFailure{Path: c.Path, Reason: "remove_failed"})
				case !os.IsNotExist(statErr):
					out.Failures = append(out.Failures, worktreeColdReapFailure{Path: c.Path, Reason: "directory_remains"})
				default:
					item.Removed = true
					out.Reaped++
					if staleDirtyEligible {
						out.ArchivedStaleDirty++
					}
					if item.BytesKnown {
						out.ReapedBytes += item.Bytes
						out.ReapedBytesKnown++
					} else {
						out.ReapedBytesUnknown++
					}
				}
			}
		}
		out.Worktrees = append(out.Worktrees, item)
	}
	return out
}

const worktreeColdStatusConcurrency = 8

func batchColdProcessRefs(plan []workerworktree.ColdWorktree, evenIfUnlanded bool, snapshot func([]string) (map[string]bool, error)) (map[string]bool, error) {
	return batchColdProcessRefsWithArchive(plan, evenIfUnlanded, 0, time.Time{}, snapshot)
}

func batchColdProcessRefsWithArchive(plan []workerworktree.ColdWorktree, evenIfUnlanded bool, archiveStaleDirty time.Duration, now time.Time, snapshot func([]string) (map[string]bool, error)) (map[string]bool, error) {
	paths := make([]string, 0, len(plan))
	for _, c := range plan {
		staleDirtyEligible := archiveStaleDirty > 0 && !c.LeaseLive && c.HeldByWork && workerworktree.WorktreeAge(c.Path, now) >= archiveStaleDirty
		if c.Eligible || (evenIfUnlanded && c.HeldByWork) || staleDirtyEligible {
			paths = append(paths, c.Path)
		}
	}
	if len(paths) == 0 {
		return map[string]bool{}, nil
	}
	return snapshot(paths)
}

// worktreeColdProcessSnapshot performs the expensive OS process census once for
// the entire planning set. Destructive apply still calls worktreeColdProcessLive
// per path immediately before removal so a process that starts after planning is
// preserved.
func worktreeColdProcessSnapshot(paths []string) (map[string]bool, error) {
	result := make(map[string]bool, len(paths))
	if len(paths) == 0 {
		return result, nil
	}
	procs, collectErr := procguard.CollectRelations()
	if collectErr != "" {
		return nil, fmt.Errorf("process census: %s", collectErr)
	}
	cleanPaths := make(map[string]string, len(paths))
	for _, path := range paths {
		cleanPaths[path] = filepath.Clean(path)
	}
	self := os.Getpid()
	for _, proc := range procs {
		if proc.PID == self {
			continue
		}
		for path, cleanPath := range cleanPaths {
			if !result[path] && strings.Contains(proc.Cmdline, cleanPath) {
				result[path] = true
			}
		}
	}
	return result, nil
}

// worktreeColdProcessLive is the production process-liveness gate for a worker
// worktree. A census failure is not an empty host: it fails closed by reporting
// the path live and returning the census error. The current process is excluded
// because its own argv may name the target while it performs the sweep.
func worktreeColdProcessLive(path string) (bool, error) {
	procs, collectErr := procguard.CollectRelations()
	if collectErr != "" {
		return true, fmt.Errorf("process census: %s", collectErr)
	}
	cleanPath := filepath.Clean(path)
	self := os.Getpid()
	for _, proc := range procs {
		if proc.PID == self {
			continue
		}
		if strings.Contains(proc.Cmdline, cleanPath) {
			return true, nil
		}
	}
	return false, nil
}

// worktreeLiveLeaseOracle builds the lease-liveness gate the bulk cold sweep keys on:
// a worktree is protected (treated as live) when a LIVE lane lease shares its lane. It
// reads leaseref's live records — the SAME TTL-based liveness the dispatcher's own lane
// admission uses (acquireDispatchLaneLease) — so it keys on the lease's own expiry, not
// a dead pid (a dead pid on a lease is EXPECTED and does not alone prove staleness).
// FAIL TOWARD KEEPING: if the lease store cannot be read, every worktree is protected,
// so an unreadable store never causes a false reap.
func worktreeLiveLeaseOracle(root string, now time.Time) workerworktree.LeaseLiveFn {
	live, _, err := leaseref.NewInDir(root).Live(context.Background(), now)
	if err != nil {
		return func(string) bool { return true }
	}
	lanes := map[string]bool{}
	for _, rec := range live {
		for _, lane := range dispatchLeaseLanes(rec.ID) {
			lanes[strings.ToLower(lane)] = true
		}
	}
	return func(wtPath string) bool {
		lane := workerworktree.LaneOf(wtPath)
		if lane == "" {
			return true // unclassifiable worktree -> keep
		}
		return lanes[strings.ToLower(lane)]
	}
}

// worktreeStampedLeaseOracle resolves a stamp's exact lease id while preserving the
// later cold sweep's lane-level protection: a coarse resolve-<lane> stamp is live when
// any live issue lease on that lane exists, and an exact issue stamp is live when its
// exact record or a coarse lane record exists. Read failures fail toward LIVE.
func worktreeStampedLeaseOracle(root string, now time.Time) workerworktree.LeaseIDLiveFn {
	live, _, err := leaseref.NewInDir(root).Live(context.Background(), now)
	if err != nil {
		return func(string) bool { return true }
	}
	ids := map[string]bool{}
	lanes := map[string]bool{}
	for _, rec := range live {
		ids[strings.ToLower(strings.TrimSpace(rec.ID))] = true
		for _, lane := range dispatchLeaseLanes(rec.ID) {
			lanes[strings.ToLower(lane)] = true
		}
	}
	return func(leaseID string) bool {
		leaseID = strings.ToLower(strings.TrimSpace(leaseID))
		if leaseID == "" {
			return true
		}
		if ids[leaseID] {
			return true
		}
		for _, lane := range dispatchLeaseLanes(leaseID) {
			if lanes[strings.ToLower(lane)] {
				return true
			}
		}
		return false
	}
}

// dispatchLeaseLanes returns the candidate lane token(s) a dispatch lease id binds to.
// Lease ids are "resolve-<lane>" (a lane lease) or "resolve-<lane>-<issue>" (an issue
// lease) — see dispatchLaneLeaseID / dispatchIssueLeaseID. Both the full tail and the
// issue-suffix-stripped tail are returned so a worktree lane matches either form; a
// non-resolve id yields nothing.
func dispatchLeaseLanes(id string) []string {
	rest := strings.TrimPrefix(id, "resolve-")
	if rest == id || rest == "" {
		return nil
	}
	out := []string{rest}
	if i := strings.LastIndex(rest, "-"); i > 0 && isDigitsOnly(rest[i+1:]) {
		out = append(out, rest[:i])
	}
	return out
}

func isDigitsOnly(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if r < '0' || r > '9' {
			return false
		}
	}
	return true
}

func newCachedColdProcessLive() func(string) (bool, error) {
	var once sync.Once
	var procs []procguard.Proc
	var collectErr string
	return func(path string) (bool, error) {
		once.Do(func() {
			procs, collectErr = procguard.CollectRelations()
		})
		if collectErr != "" {
			return true, fmt.Errorf("process census: %s", collectErr)
		}
		cleanPath := filepath.Clean(path)
		self := os.Getpid()
		for _, proc := range procs {
			if proc.PID == self {
				continue
			}
			if strings.Contains(proc.Cmdline, cleanPath) {
				return true, nil
			}
		}
		return false, nil
	}
}

func runBoundedAutomaticColdReapHook(repoRoot string) {
	if strings.TrimSpace(repoRoot) == "" {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	_, _ = worktree.NewManager(repoRoot).PruneHuskDirs(ctx, worktree.HuskPruneOptions{
		Apply:      true,
		MaxCount:   8,
		TimeBudget: 1500 * time.Millisecond,
		AgeFloor:   workerworktree.DefaultColdAgeFloor,
		Now:        time.Now(),
		IsLive:     newCachedColdProcessLive(),
	})
	_ = workerworktree.BoundedAutoReapBeforePrepare(repoRoot, "", nil, 1500*time.Millisecond, 4)
}
