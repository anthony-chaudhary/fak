package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/treedoctor"
	"github.com/anthony-chaudhary/fak/internal/windowgate"
)

// cmdTreeDoctor — `fak tree-doctor`: diagnose and (with --apply) repair a fak working tree
// that has gone un-tidy under the always-on agent fleet. It reports three reclaimable
// hazards and, on --apply, fixes only the provably-safe ones:
//
//   - a STALE commit lock: .git/fak-commit.lock still owned by a DEAD process, which on
//     Windows can wedge the WHOLE shared-trunk commit lane (the 2026-06-28 56-minute stall);
//   - ORPHAN lock residue: renamed-aside `.git/*.lock.orphan*` files a lock-recovery step
//     left behind (never an active lock name, so never a live-op race), aged past the live
//     window — cruft that otherwise accumulates in the hot shared .git;
//   - MERGED, not-live worktrees: left over from prior multi-agent runs, already folded into
//     the trunk and untouched recently.
//
// It NEVER removes a worktree that is unmerged, dirty-with-unmerged-work, or recently
// touched (a live session) — in an always-on tree, a false prune destroys a peer's
// in-flight work. Report-only by default; --apply performs the reclaim.
func cmdTreeDoctor(argv []string) {
	fs := flag.NewFlagSet("tree-doctor", flag.ExitOnError)
	apply := fs.Bool("apply", false, "perform the safe reclaim (reap stale lock, prune merged-not-live worktrees); default is report-only")
	asJSON := fs.Bool("json", false, "emit a machine-readable diagnosis/action report")
	root := fs.String("root", "", "repo root to inspect (default: discover from cwd)")
	trunk := fs.String("trunk", "", "merge target a worktree must be folded into to be prunable (default: origin/main)")
	build := fs.Bool("build", false, "probe each untracked file's package with `go build` to flag build poison (opt-in: spawns go, adds host load)")
	scratchDir := fs.String("scratch-dir", "", "create and print a directory below _scratch for generated artifacts")
	scratchPath := fs.String("scratch-path", "", "create the parent and print a file path below _scratch for a generated artifact")
	abandonAfter := fs.Duration("abandon-after", treedoctor.DefaultAbandonAfter, "an untracked source file older than this and not held by a live owner is surfaced as an abandonment candidate")
	sweepScratch := fs.Bool("sweep-scratch", false, "reap gitignored scratch under the repo root via `git clean -Xdf` (ignored-only: can never touch a tracked file or a real untracked WIP file)")
	dryRun := fs.Bool("dry-run", false, "with --sweep-scratch, preview via `git clean -Xdn` — list what would be reaped, delete nothing")
	var reapScratch string
	reapScratchSet := false
	fs.Func("reap-scratch", "remove exactly one declared _scratch/<producer> directory; paths, globs, and reparse points are refused", func(value string) error {
		reapScratchSet = true
		reapScratch = value
		return nil
	})
	goTmp := fs.Bool("go-tmp", false, "inventory and safely bound the configured repository Go compiler scratch (preview by default; --apply quarantines and reclaims only proven stale unreferenced children)")
	goTmpRoot := fs.String("go-tmp-root", "", "repository Go temp root (default: $GOTMPDIR, then <repo>/_scratch/go-tmp)")
	goTmpGrace := fs.Duration("go-tmp-grace", treedoctor.DefaultGoTmpMinAge, "minimum quiet age before a Go temp child can be quarantined")
	runs := fs.Bool("runs", false, "inventory and safely bound repository .fak/runs scratch and terminal re-exec receipts (preview by default; --apply reclaims proven stale unreferenced entries)")
	runsGrace := fs.Duration("runs-grace", treedoctor.DefaultRunsScratchMinAge, "minimum quiet age before a .fak/runs scratch tree or terminal re-exec receipt can be reclaimed")
	_ = fs.Parse(argv)

	repoRoot := strings.TrimSpace(*root)
	if repoRoot == "" {
		repoRoot = discoverRepoRoot()
	}
	if repoRoot == "" {
		fmt.Fprintln(os.Stderr, "tree-doctor: could not resolve a git repo root (pass --root)")
		os.Exit(2)
	}
	if reapScratchSet {
		if disallowed := disallowedTreeDoctorFlags(fs, "reap-scratch", "root", "json"); len(disallowed) > 0 || fs.NArg() > 0 {
			detail := fmt.Sprintf("--reap-scratch accepts one producer and only --root/--json; disallowed flags=%v arguments=%v", disallowed, fs.Args())
			receipt := treedoctor.ScratchProducerReceipt{
				Schema:   treedoctor.ScratchProducerReceiptSchema,
				Producer: reapScratch,
				Verdict:  treedoctor.ScratchProducerRefused,
				Error:    detail,
			}
			writeScratchProducerReceipt(os.Stdout, receipt, *asJSON)
			os.Exit(2)
		}
		receipt, err := treedoctor.CleanScratchProducer(repoRoot, reapScratch)
		writeScratchProducerReceipt(os.Stdout, receipt, *asJSON)
		if err != nil {
			if errors.Is(err, treedoctor.ErrUnsafeScratchProducer) {
				os.Exit(2)
			}
			os.Exit(1)
		}
		return
	}

	if *scratchDir != "" || *scratchPath != "" {
		if *scratchDir != "" && *scratchPath != "" {
			fmt.Fprintln(os.Stderr, "tree-doctor: choose only one of --scratch-dir or --scratch-path")
			os.Exit(2)
		}
		var (
			dest string
			err  error
		)
		if *scratchDir != "" {
			dest, err = treedoctor.PrepareScratchDir(repoRoot, *scratchDir)
		} else {
			dest, err = treedoctor.PrepareScratchPath(repoRoot, *scratchPath)
		}
		if err != nil {
			fmt.Fprintln(os.Stderr, "tree-doctor:", err)
			os.Exit(2)
		}
		if *asJSON {
			if err := json.NewEncoder(os.Stdout).Encode(map[string]string{"schema": "fak-scratch-path/1", "path": dest}); err != nil {
				fmt.Fprintln(os.Stderr, "tree-doctor: encode json:", err)
				os.Exit(1)
			}
		} else {
			fmt.Fprintln(os.Stdout, dest)
		}
		return
	}

	if *goTmp {
		configuredRoot := strings.TrimSpace(*goTmpRoot)
		if configuredRoot == "" {
			configuredRoot = treedoctor.GoTmpRootFromEnv(os.Getenv)
		}
		if configuredRoot == "" {
			configuredRoot = filepath.Join(repoRoot, "_scratch", "go-tmp")
		}
		rep := treedoctor.SweepGoTmp(treedoctor.GoTmpOptions{
			Root:     configuredRoot,
			RepoRoot: repoRoot,
			MinAge:   *goTmpGrace,
		}, *apply)
		now := time.Now()
		legacy := pruneLegacyGoTmp(repoRoot, *goTmpGrace, now, *apply)
		gocache := sweepRepoScratchGoCache(repoRoot, now, defaultScratchGoCacheMaxAge, defaultScratchGoCacheMaxBytes, *apply)
		if *asJSON {
			if err := writeGoTmpJSON(os.Stdout, rep); err != nil {
				fmt.Fprintf(os.Stderr, "tree-doctor: encode Go temp JSON: %v\n", err)
				os.Exit(1)
			}
		} else {
			writeGoTmpText(os.Stdout, rep)
			writeScratchHygieneSidecarText(os.Stdout, legacy, gocache, *apply)
		}
		if rep.Failed() {
			os.Exit(1)
		}
		return
	}

	if *runs {
		rep := treedoctor.SweepRuns(treedoctor.RunsOptions{
			RepoRoot:     repoRoot,
			MinAge:       *runsGrace,
			ProcessAlive: dispatchPIDAlive,
		}, *apply)
		if *asJSON {
			if err := writeRunsJSON(os.Stdout, rep); err != nil {
				fmt.Fprintf(os.Stderr, "tree-doctor: encode runs JSON: %v\n", err)
				os.Exit(1)
			}
		} else {
			writeRunsText(os.Stdout, rep)
		}
		if rep.Failed() {
			os.Exit(1)
		}
		return
	}

	if *sweepScratch {
		// The gitignored-scratch reaper (#3211) is its own mode: `git clean -Xdf` removes ONLY
		// gitignored scratch — never a tracked file, never real untracked WIP. The context is
		// bounded so a wedged filesystem walk cannot stall the doctor; gitRunner runs it as a
		// bounded exec.CommandContext.
		ctx, cancel := context.WithTimeout(context.Background(), treedoctor.ScratchSweepTimeout*time.Second)
		defer cancel()
		res, err := treedoctor.SweepScratch(ctx, gitRunner, repoRoot, *dryRun)
		if err != nil {
			fmt.Fprintf(os.Stderr, "tree-doctor: sweep-scratch: %v\n", err)
			os.Exit(1)
		}
		if *asJSON {
			if err := renderScratchSweepJSON(os.Stdout, scratchSweepJSON{
				Schema:   "fak-tree-doctor-scratch/1",
				RepoRoot: repoRoot,
				DryRun:   res.DryRun,
				Removed:  res.Removed,
			}); err != nil {
				fmt.Fprintf(os.Stderr, "tree-doctor: encode json: %v\n", err)
				os.Exit(1)
			}
			return
		}
		renderScratchSweepText(os.Stdout, res)
		return
	}

	wopts := treedoctor.WIPOptions{AbandonAfter: *abandonAfter}
	if *build {
		// Opt-in: `go build ./<pkg>/` per untracked file's package flags the shared-trunk
		// build poison that crash-loops peers. Gated because it spawns go (host load) and a
		// whole-package compile is not free — the age/owner inventory works without it.
		wopts.BuildProbe = goBuildProber(repoRoot)
	}
	opts := treedoctor.Options{RepoRoot: repoRoot, Trunk: *trunk, WIP: wopts, ProcessAlive: dispatchPIDAlive}
	rep, actions := treedoctor.Sweep(context.Background(), gitRunner, opts, *apply)
	now := time.Now()
	actions = append(actions, scratchSidecarHygieneActions(repoRoot, treedoctor.DefaultGoTmpMinAge, now, *apply)...)
	if *asJSON {
		jsonRep := rep
		if *apply && len(actions) > 0 {
			jsonRep = treedoctor.Diagnose(context.Background(), gitRunner, opts)
		}
		if err := renderTreeDoctorJSON(os.Stdout, treeDoctorJSON{
			Schema:      "fak-tree-doctor/1",
			Apply:       *apply,
			RepoRoot:    repoRoot,
			Trunk:       treeDoctorTrunk(*trunk),
			NeedsAction: treeDoctorNeedsAction(jsonRep),
			Report:      jsonRep,
			Actions:     actions,
		}); err != nil {
			fmt.Fprintf(os.Stderr, "tree-doctor: encode json: %v\n", err)
			os.Exit(1)
		}
		return
	}

	renderTreeDoctorText(os.Stdout, rep, actions, *apply)
}

type treeDoctorJSON struct {
	Schema      string            `json:"schema"`
	Apply       bool              `json:"apply"`
	RepoRoot    string            `json:"repo_root"`
	Trunk       string            `json:"trunk"`
	NeedsAction bool              `json:"needs_action"`
	Report      treedoctor.Report `json:"report"`
	Actions     []string          `json:"actions,omitempty"`
}

func renderTreeDoctorJSON(w io.Writer, payload treeDoctorJSON) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(payload)
}

func treeDoctorTrunk(trunk string) string {
	trunk = strings.TrimSpace(trunk)
	if trunk == "" {
		return treedoctor.DefaultTrunk
	}
	return trunk
}

// scratchSweepJSON is the machine-readable report for `tree-doctor --sweep-scratch --json`.
type scratchSweepJSON struct {
	Schema   string   `json:"schema"`
	RepoRoot string   `json:"repo_root"`
	DryRun   bool     `json:"dry_run"`
	Removed  []string `json:"removed"`
}

func renderScratchSweepJSON(w io.Writer, payload scratchSweepJSON) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(payload)
}

func writeScratchProducerReceipt(w io.Writer, receipt treedoctor.ScratchProducerReceipt, asJSON bool) {
	if asJSON {
		enc := json.NewEncoder(w)
		enc.SetIndent("", "  ")
		if err := enc.Encode(receipt); err != nil {
			fmt.Fprintf(os.Stderr, "tree-doctor: encode producer cleanup JSON: %v\n", err)
		}
		return
	}
	label := "entry"
	if receipt.RemovedCount != 1 {
		label = "entries"
	}
	switch receipt.Verdict {
	case treedoctor.ScratchProducerReaped:
		fmt.Fprintf(w, "reap-scratch: reaped %d %s from %s (producer %q)\n", receipt.RemovedCount, label, receipt.ResolvedTarget, receipt.Producer)
	case treedoctor.ScratchProducerAbsent:
		fmt.Fprintf(w, "reap-scratch: absent; removed 0 entries from %s (producer %q)\n", receipt.ResolvedTarget, receipt.Producer)
	default:
		fmt.Fprintf(w, "reap-scratch: %s; removed %d %s", strings.ToUpper(receipt.Verdict), receipt.RemovedCount, label)
		if receipt.ResolvedTarget != "" {
			fmt.Fprintf(w, "; resolved target %s", receipt.ResolvedTarget)
		}
		if receipt.Error != "" {
			fmt.Fprintf(w, ": %s", receipt.Error)
		}
		fmt.Fprintln(w)
	}
}

func disallowedTreeDoctorFlags(fs *flag.FlagSet, allowed ...string) []string {
	allow := make(map[string]bool, len(allowed))
	for _, name := range allowed {
		allow[name] = true
	}
	var disallowed []string
	fs.Visit(func(f *flag.Flag) {
		if !allow[f.Name] {
			disallowed = append(disallowed, "--"+f.Name)
		}
	})
	return disallowed
}

func writeGoTmpJSON(w io.Writer, report treedoctor.GoTmpReport) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(report)
}

func writeGoTmpText(w io.Writer, report treedoctor.GoTmpReport) {
	fmt.Fprintln(w, report.Summary())
	for _, entry := range report.Entries {
		fmt.Fprintf(w, "  - %s: %s, %d bytes", entry.Name, entry.Reason, entry.Bytes)
		if len(entry.ReferencedBy) > 0 {
			fmt.Fprintf(w, ", referenced by PID(s) %v", entry.ReferencedBy)
		}
		if entry.RemoveErr != "" {
			fmt.Fprintf(w, ", error: %s", entry.RemoveErr)
		}
		fmt.Fprintln(w)
	}
}

func writeRunsJSON(w io.Writer, report treedoctor.RunsReport) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(report)
}

func writeRunsText(w io.Writer, report treedoctor.RunsReport) {
	fmt.Fprintln(w, report.Summary())
	if report.Error != "" {
		fmt.Fprintf(w, "  error: %s\n", report.Error)
	}
	for _, entry := range report.Entries {
		fmt.Fprintf(w, "  - %s [%s]: %s (%s), %d files, %d bytes",
			entry.Name, entry.Kind, entry.Verdict, entry.Reason, entry.Files, entry.Bytes)
		if len(entry.ReferencedBy) > 0 {
			fmt.Fprintf(w, ", referenced by PID(s) %v", entry.ReferencedBy)
		}
		if entry.EmptyDirGone {
			fmt.Fprintf(w, ", empty run dir removed")
		}
		if entry.Error != "" {
			fmt.Fprintf(w, ", error: %s", entry.Error)
		}
		fmt.Fprintln(w)
	}
}

// renderScratchSweepText prints the gitignored-scratch reap outcome: the paths reaped (or, in
// dry-run, the paths that WOULD be reaped), or a clean-tree line when there is no scratch.
func renderScratchSweepText(w io.Writer, res treedoctor.ScratchSweepResult) {
	if len(res.Removed) == 0 {
		fmt.Fprintln(w, "sweep-scratch: no gitignored scratch to reap — tree is clean")
		return
	}
	verb := "reaped"
	if res.DryRun {
		verb = "would reap"
	}
	fmt.Fprintf(w, "sweep-scratch: %s %d gitignored path(s) (ignored-only — tracked files and real untracked WIP are untouched):\n", verb, len(res.Removed))
	for _, p := range res.Removed {
		fmt.Fprintln(w, "  - "+p)
	}
	if res.DryRun {
		fmt.Fprintln(w, "\nrun without --dry-run to reap these (git clean -Xdf).")
	}
}

func treeDoctorNeedsAction(rep treedoctor.Report) bool {
	return rep.Lock.Stale || len(rep.SweepableLockResidue()) > 0 || len(rep.PrunableWorktrees()) > 0
}

func renderTreeDoctorText(w io.Writer, rep treedoctor.Report, actions []string, apply bool) {
	if rep.Lock.Present {
		if rep.Lock.Stale {
			fmt.Fprintf(w, "commit lock: STALE — held by dead PID %d at %s\n", rep.Lock.HolderPID, rep.Lock.Path)
		} else {
			fmt.Fprintf(w, "commit lock: held by live PID %d (ok)\n", rep.Lock.HolderPID)
		}
	} else {
		fmt.Fprintln(w, "commit lock: none")
	}
	residue := 0
	for _, f := range rep.LockResidue {
		if f.Sweepable {
			residue++
			fmt.Fprintf(w, "lock residue SWEEPABLE: %s (aged %ds)\n", f.Path, f.AgeSeconds)
		} else {
			fmt.Fprintf(w, "lock residue keep:      %s (fresh — within live window)\n", f.Path)
		}
	}
	prunable := 0
	for _, wt := range rep.Worktrees {
		switch {
		case wt.IsMain:
			// don't list the main checkout
		case wt.Prunable:
			prunable++
			fmt.Fprintf(w, "worktree PRUNABLE: %s (merged, not live)\n", wt.Path)
		default:
			fmt.Fprintf(w, "worktree keep:     %s (%s)\n", wt.Path, wt.Keep)
		}
	}
	if prunable == 0 && residue == 0 && !rep.Lock.Stale {
		fmt.Fprintln(w, "tree is clean — nothing to reclaim")
	}

	renderWIPText(w, rep.WIP)

	if rep.ScratchHygiene.Exceeded && rep.ScratchHygiene.Warning != "" {
		fmt.Fprintf(w, "\nwarning: %s\n", rep.ScratchHygiene.Warning)
	}

	if len(actions) > 0 {
		verb := "planned"
		if apply {
			verb = "applied"
		}
		fmt.Fprintf(w, "\n%s actions (%d):\n", verb, len(actions))
		for _, a := range actions {
			fmt.Fprintln(w, "  - "+a)
		}
		if !apply {
			fmt.Fprintln(w, "\nrun with --apply to perform these.")
		}
	}
}

// renderWIPText prints the untracked durable-artifact inventory: the crash-loop culprits
// (build poison) and aged-unowned residue first, each surfaced for a human to LAND (commit)
// or PARK/DELETE as its typed action directs — never removed by tree-doctor itself. A short
// summary line accounts for the live/resident files that are correctly left alone.
func renderWIPText(w io.Writer, wip []treedoctor.WIPFile) {
	if len(wip) == 0 {
		return
	}
	var landOrPark, live, resident int
	for _, f := range wip {
		switch {
		case f.LandOrPark:
			landOrPark++
		case f.Live:
			live++
		default:
			resident++
		}
	}
	fmt.Fprintf(w, "\nuntracked durable WIP: %d file(s) — %d action-needed, %d live, %d resident\n",
		len(wip), landOrPark, live, resident)
	for _, f := range wip {
		if !f.LandOrPark {
			continue
		}
		reason := "aged, no live owner"
		if f.Poison {
			reason = "BUILD POISON — package won't compile"
		}
		owner := f.Owner
		if owner == "" {
			owner = "unknown"
		}
		fmt.Fprintf(w, "  %-9s %-14s %s (age %s, owner %s) — %s [%s]\n",
			strings.ToUpper(f.Class), f.Kind, f.Path, compactAge(f.AgeSeconds), owner, reason, f.Action)
	}
	if landOrPark > 0 {
		fmt.Fprintln(w, "  → follow each typed action; tree-doctor never removes untracked durable artifacts.")
	}
}

// compactAge renders a second count as a compact h/m/s string for the WIP listing.
func compactAge(sec int64) string {
	switch {
	case sec >= 3600:
		return fmt.Sprintf("%dh%dm", sec/3600, (sec%3600)/60)
	case sec >= 60:
		return fmt.Sprintf("%dm", sec/60)
	default:
		return fmt.Sprintf("%ds", sec)
	}
}

// goBuildProber returns a treedoctor build probe that reports whether a package directory
// (repo-relative, forward slashes) compiles via `go build ./<dir>/` run at repoRoot. A build
// error — the shared-trunk poison signal — returns false. Bounded by a context timeout so a
// wedged compile cannot stall the doctor.
func goBuildProber(repoRoot string) func(string) bool {
	return func(pkgDir string) bool {
		ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
		defer cancel()
		target := "./"
		if pkgDir != "" && pkgDir != "." {
			target = "./" + pkgDir + "/"
		}
		cmd := exec.CommandContext(ctx, "go", "build", target)
		cmd.Dir = repoRoot
		windowgate.ConfigureBackgroundCommand(cmd)
		return cmd.Run() == nil
	}
}

// discoverRepoRoot returns the top-level git working directory, or "" if cwd is not a repo.
func discoverRepoRoot() string {
	cmd := exec.Command("git", "rev-parse", "--show-toplevel")
	windowgate.ConfigureBackgroundCommand(cmd)
	out, err := cmd.Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(out))
}

// gitRunner adapts the os/exec git invocation to treedoctor.Runner (combined output, exit
// code; error only when git could not be executed). It is shared by treedoctor and sweep.
func gitRunner(ctx context.Context, dir string, args ...string) (string, int, error) {
	cmd := exec.CommandContext(ctx, "git", args...)
	windowgate.ConfigureBackgroundCommand(cmd)
	// GIT_OPTIONAL_LOCKS=0: sweep's burst-time reads (`git status --porcelain`,
	// the origin probes) run exactly when peers are committing, and a plain
	// status otherwise opportunistically refreshes the index under
	// .git/index.lock — colliding with the concurrent writers the sweep is
	// grouping for. Optional locks off means reads never contend; mandatory
	// write locks (the doctor's own mutations) are unaffected.
	cmd.Env = append(os.Environ(), "GIT_OPTIONAL_LOCKS=0")
	if dir != "" {
		cmd.Dir = dir
	}
	out, err := cmd.CombinedOutput()
	if err == nil {
		return string(out), 0, nil
	}
	var ee *exec.ExitError
	if asExit(err, &ee) {
		return string(out), ee.ExitCode(), nil
	}
	return "", -1, err
}

// asExit is errors.As specialized to *exec.ExitError, kept tiny so the file needs no
// extra import beyond os/exec.
func asExit(err error, target **exec.ExitError) bool {
	for err != nil {
		if ee, ok := err.(*exec.ExitError); ok {
			*target = ee
			return true
		}
		type unwrapper interface{ Unwrap() error }
		u, ok := err.(unwrapper)
		if !ok {
			return false
		}
		err = u.Unwrap()
	}
	return false
}

const (
	defaultScratchGoCacheMaxAge   = 7 * 24 * time.Hour
	defaultScratchGoCacheMaxBytes = int64(32 << 20)
)

type legacyGoTmpResult struct {
	Root           string
	Present        bool
	Candidates     int
	CandidateBytes int64
	Reaped         int
	ReclaimedBytes int64
	RootRemoved    bool
}

type scratchGoCacheResult struct {
	Root           string
	Present        bool
	FilesBefore    int
	BytesBefore    int64
	Candidates     int
	CandidateBytes int64
	Reaped         int
	ReclaimedBytes int64
	RootRemoved    bool
}

func pruneLegacyGoTmp(repoRoot string, minAge time.Duration, now time.Time, apply bool) legacyGoTmpResult {
	root := filepath.Join(repoRoot, "_scratch", "gotmp")
	res := legacyGoTmpResult{Root: root}
	info, err := os.Lstat(root)
	if err != nil || !info.IsDir() || info.Mode()&os.ModeSymlink != 0 {
		return res
	}
	res.Present = true
	if minAge <= 0 {
		minAge = treedoctor.DefaultGoTmpMinAge
	}
	if now.IsZero() {
		now = time.Now()
	}
	entries, err := os.ReadDir(root)
	if err != nil {
		return res
	}
	for _, entry := range entries {
		childPath := filepath.Join(root, entry.Name())
		childInfo, err := os.Lstat(childPath)
		if err != nil || childInfo.Mode()&os.ModeSymlink != 0 {
			continue
		}
		newest := childInfo.ModTime()
		var childBytes int64
		if childInfo.IsDir() {
			_ = filepath.WalkDir(childPath, func(p string, d os.DirEntry, walkErr error) error {
				if walkErr != nil {
					return nil
				}
				fi, err := d.Info()
				if err != nil {
					return nil
				}
				if fi.ModTime().After(newest) {
					newest = fi.ModTime()
				}
				if !d.IsDir() {
					childBytes += fi.Size()
				}
				return nil
			})
		} else {
			childBytes = childInfo.Size()
		}
		if now.Sub(newest) < minAge {
			continue
		}
		res.Candidates++
		res.CandidateBytes += childBytes
		if apply {
			if os.RemoveAll(childPath) == nil {
				res.Reaped++
				res.ReclaimedBytes += childBytes
			}
		}
	}
	if apply {
		if remaining, err := os.ReadDir(root); err == nil && len(remaining) == 0 {
			if os.Remove(root) == nil {
				res.RootRemoved = true
			}
		}
	}
	return res
}

func sweepRepoScratchGoCache(repoRoot string, now time.Time, maxAge time.Duration, maxBytes int64, apply bool) scratchGoCacheResult {
	root := filepath.Join(repoRoot, "_scratch", "gocache")
	res := scratchGoCacheResult{Root: root}
	info, err := os.Lstat(root)
	if err != nil || !info.IsDir() || info.Mode()&os.ModeSymlink != 0 {
		return res
	}
	res.Present = true
	if now.IsZero() {
		now = time.Now()
	}
	if maxAge <= 0 {
		maxAge = defaultScratchGoCacheMaxAge
	}
	if maxBytes <= 0 {
		maxBytes = defaultScratchGoCacheMaxBytes
	}
	type cacheFile struct {
		path    string
		size    int64
		modTime time.Time
	}
	var all []cacheFile
	var dirs []string
	_ = filepath.WalkDir(root, func(p string, d os.DirEntry, walkErr error) error {
		if walkErr != nil {
			return nil
		}
		if p == root {
			return nil
		}
		fi, err := os.Lstat(p)
		if err != nil {
			return nil
		}
		if fi.Mode()&os.ModeSymlink != 0 {
			if d.IsDir() {
				return filepath.SkipDir
			}
			return nil
		}
		if d.IsDir() {
			dirs = append(dirs, p)
			return nil
		}
		res.FilesBefore++
		res.BytesBefore += fi.Size()
		all = append(all, cacheFile{path: p, size: fi.Size(), modTime: fi.ModTime()})
		return nil
	})

	var candidates []cacheFile
	var survivors []cacheFile
	var survivorBytes int64
	for _, f := range all {
		if now.Sub(f.modTime) >= maxAge {
			candidates = append(candidates, f)
			continue
		}
		survivors = append(survivors, f)
		survivorBytes += f.size
	}
	if survivorBytes > maxBytes {
		sort.Slice(survivors, func(i, j int) bool {
			if !survivors[i].modTime.Equal(survivors[j].modTime) {
				return survivors[i].modTime.Before(survivors[j].modTime)
			}
			return survivors[i].path < survivors[j].path
		})
		for _, f := range survivors {
			if survivorBytes <= maxBytes {
				break
			}
			candidates = append(candidates, f)
			survivorBytes -= f.size
		}
	}
	for _, f := range candidates {
		res.Candidates++
		res.CandidateBytes += f.size
		if apply {
			if os.Remove(f.path) == nil {
				res.Reaped++
				res.ReclaimedBytes += f.size
			}
		}
	}
	if apply {
		sort.Slice(dirs, func(i, j int) bool {
			return len(dirs[i]) > len(dirs[j])
		})
		for _, d := range dirs {
			_ = os.Remove(d)
		}
		if remaining, err := os.ReadDir(root); err == nil && len(remaining) == 0 {
			if os.Remove(root) == nil {
				res.RootRemoved = true
			}
		}
	}
	return res
}

func scratchSidecarHygieneActions(repoRoot string, goTmpMinAge time.Duration, now time.Time, apply bool) []string {
	var actions []string
	legacy := pruneLegacyGoTmp(repoRoot, goTmpMinAge, now, apply)
	if legacy.Candidates > 0 || legacy.RootRemoved {
		if apply {
			actions = append(actions, fmt.Sprintf("reaped %d legacy _scratch/gotmp entry(ies) (%d bytes)", legacy.Reaped, legacy.ReclaimedBytes))
		} else {
			actions = append(actions, fmt.Sprintf("would reap %d legacy _scratch/gotmp entry(ies) (%d bytes)", legacy.Candidates, legacy.CandidateBytes))
		}
	}
	gocache := sweepRepoScratchGoCache(repoRoot, now, defaultScratchGoCacheMaxAge, defaultScratchGoCacheMaxBytes, apply)
	if gocache.Candidates > 0 || gocache.RootRemoved {
		if apply {
			actions = append(actions, fmt.Sprintf("trimmed %d stale _scratch/gocache file(s) (%d bytes)", gocache.Reaped, gocache.ReclaimedBytes))
		} else {
			actions = append(actions, fmt.Sprintf("would trim %d stale _scratch/gocache file(s) (%d bytes)", gocache.Candidates, gocache.CandidateBytes))
		}
	}
	return actions
}

func writeScratchHygieneSidecarText(w io.Writer, legacy legacyGoTmpResult, gocache scratchGoCacheResult, apply bool) {
	if legacy.Present && (legacy.Candidates > 0 || legacy.RootRemoved) {
		if apply {
			fmt.Fprintf(w, "legacy _scratch/gotmp: reaped %d entry(ies) (%d bytes)\n", legacy.Reaped, legacy.ReclaimedBytes)
		} else {
			fmt.Fprintf(w, "legacy _scratch/gotmp: %d stale entry(ies) (%d bytes) eligible for --apply\n", legacy.Candidates, legacy.CandidateBytes)
		}
	}
	if gocache.Present && (gocache.Candidates > 0 || gocache.RootRemoved) {
		if apply {
			fmt.Fprintf(w, "scratch _scratch/gocache: trimmed %d file(s) (%d bytes)\n", gocache.Reaped, gocache.ReclaimedBytes)
		} else {
			fmt.Fprintf(w, "scratch _scratch/gocache: %d stale/excess file(s) (%d bytes) eligible for --apply\n", gocache.Candidates, gocache.CandidateBytes)
		}
	}
}
