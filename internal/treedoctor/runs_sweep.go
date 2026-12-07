package treedoctor

import (
	"context"
	"encoding/json"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/procalive"
	"github.com/anthony-chaudhary/fak/pkg/scratchdir"
)

const (
	RunsSchema                 = "fak-runs-maintenance/1"
	DefaultRunsScratchMinAge   = 24 * time.Hour
	DefaultRunsMaxWalkEntries  = 200000
	runsReexecReceiptSchema    = "fak.reexec-receipt/v1"
	runsReexecPhaseTerminal    = "terminal"
	runsReexecDirName          = "reexec"
	runsScratchSubdirName      = "scratch"
	runsLandPendingReceiptName = "land-pending.json"
)

type RunsVerdict string

const (
	RunsVerdictReap              RunsVerdict = "reap"
	RunsVerdictKeepLive          RunsVerdict = "live"
	RunsVerdictKeepPreserved     RunsVerdict = "preserved"
	RunsVerdictKeepIndeterminate RunsVerdict = "indeterminate"
)

const (
	RunsReasonEligibleScratch          = "eligible-scratch"
	RunsReasonEligibleReexecTerminal   = "eligible-reexec-terminal"
	RunsReasonReclaimed                = "reclaimed"
	RunsReasonReclaimedEmptyRunDir     = "reclaimed-empty-run-dir"
	RunsReasonWorktreePresent          = "worktree-present"
	RunsReasonHolderAlive              = "holder-alive"
	RunsReasonProcessReferenced        = "process-referenced"
	RunsReasonReceiptPIDAlive          = "receipt-pid-alive"
	RunsReasonFresh                    = "fresh"
	RunsReasonInFlight                 = "in-flight"
	RunsReasonPreservedReceipts        = "preserved-receipts"
	RunsReasonNoScratch                = "no-scratch"
	RunsReasonReparsePoint             = "reparse-point"
	RunsReasonOutsideRoot              = "outside-root"
	RunsReasonWalkLimit                = "walk-limit"
	RunsReasonCanceled                 = "canceled"
	RunsReasonScanFailed               = "scan-failed"
	RunsReasonProcessEnumerationFailed = "process-enumeration-failed"
	RunsReasonMalformedReceipt         = "malformed-receipt"
)

type RunsOptions struct {
	Context        context.Context
	RepoRoot       string
	MinAge         time.Duration
	Now            time.Time
	MaxWalkEntries int
	ProcessAlive   func(int) bool
	Processes      func() ([]GoTmpProcess, error)
	WorktreeExists func(repoRoot, runName string) bool
}

type RunsEntry struct {
	Name         string      `json:"name"`
	Kind         string      `json:"kind"`
	Path         string      `json:"path"`
	TargetPath   string      `json:"target_path,omitempty"`
	Bytes        int64       `json:"bytes"`
	Files        int         `json:"files"`
	NewestAgeSec float64     `json:"newest_age_sec"`
	Verdict      RunsVerdict `json:"verdict"`
	Reason       string      `json:"reason"`
	ReferencedBy []int       `json:"referenced_by,omitempty"`
	Removed      bool        `json:"removed,omitempty"`
	EmptyDirGone bool        `json:"empty_dir_removed,omitempty"`
	Error        string      `json:"error,omitempty"`
}

type RunsReport struct {
	Schema           string      `json:"schema"`
	Root             string      `json:"root"`
	DryRun           bool        `json:"dry_run"`
	MinAgeSec        int64       `json:"min_age_sec"`
	ProcessSnapshots int         `json:"process_snapshots"`
	TotalBytes       int64       `json:"total_bytes"`
	ReapedBytes      int64       `json:"reaped_bytes"`
	ReapedFiles      int         `json:"reaped_files"`
	Reaped           []string    `json:"reaped,omitempty"`
	Entries          []RunsEntry `json:"entries"`
	Error            string      `json:"error,omitempty"`
}

func (r RunsReport) Failed() bool {
	if r.Error != "" {
		return true
	}
	for _, e := range r.Entries {
		if e.Error != "" {
			return true
		}
	}
	return false
}

func (r RunsReport) Summary() string {
	reapN := len(r.Reaped)
	verb := "reaped"
	if r.DryRun {
		verb = "would reap"
	}
	return fmt.Sprintf("runs-gc: %s %d entry(s), %d file(s), %d bytes (total scanned: %d bytes across %d entry(s))",
		verb, reapN, r.ReapedFiles, r.ReapedBytes, r.TotalBytes, len(r.Entries))
}

type runsReexecReceipt struct {
	Schema     string    `json:"schema"`
	PID        int       `json:"pid"`
	WrapperPID int       `json:"wrapper_pid"`
	ParentPID  int       `json:"parent_pid"`
	StartedAt  time.Time `json:"started_at"`
	Phase      string    `json:"phase"`
	Outcome    string    `json:"outcome"`
	UpdatedAt  time.Time `json:"updated_at"`
}

type runsLandPendingReceipt struct {
	WorktreePath string `json:"worktree_path"`
	Owner        struct {
		PID int `json:"pid"`
	} `json:"owner"`
}

func DiagnoseRuns(opts RunsOptions) RunsReport {
	return SweepRuns(opts, false)
}

func SweepRuns(opts RunsOptions, apply bool) RunsReport {
	ctx := opts.Context
	if ctx == nil {
		ctx = context.Background()
	}
	now := opts.Now
	if now.IsZero() {
		now = time.Now()
	}
	minAge := opts.MinAge
	if minAge <= 0 {
		minAge = DefaultRunsScratchMinAge
	}
	maxWalk := opts.MaxWalkEntries
	if maxWalk <= 0 {
		maxWalk = DefaultRunsMaxWalkEntries
	}
	procAlive := opts.ProcessAlive
	if procAlive == nil {
		procAlive = procalive.Alive
	}
	wtExists := opts.WorktreeExists
	if wtExists == nil {
		wtExists = defaultRunsWorktreeExists
	}

	rep := RunsReport{
		Schema:    RunsSchema,
		DryRun:    !apply,
		MinAgeSec: int64(minAge / time.Second),
		Entries:   []RunsEntry{},
	}
	if strings.TrimSpace(opts.RepoRoot) == "" {
		return rep
	}
	if err := ctx.Err(); err != nil {
		rep.Error = err.Error()
		return rep
	}

	runsDir := filepath.Join(opts.RepoRoot, ".fak", "runs")
	rep.Root = runsDir
	info, err := os.Lstat(runsDir)
	if err != nil {
		if os.IsNotExist(err) {
			return rep
		}
		rep.Error = fmt.Sprintf("inspect .fak/runs: %v", err)
		return rep
	}
	if err := refuseReparse(runsDir, info); err != nil {
		rep.Error = fmt.Sprintf(".fak/runs is a reparse point: %v", err)
		return rep
	}
	if !info.IsDir() {
		rep.Error = fmt.Sprintf(".fak/runs is not a directory: %s", runsDir)
		return rep
	}
	realRuns, err := filepath.EvalSymlinks(runsDir)
	if err != nil {
		rep.Error = fmt.Sprintf("resolve .fak/runs: %v", err)
		return rep
	}
	realRuns = filepath.Clean(realRuns)

	dirEntries, err := os.ReadDir(runsDir)
	if err != nil {
		rep.Error = fmt.Sprintf("read .fak/runs: %v", err)
		return rep
	}
	sort.Slice(dirEntries, func(i, j int) bool { return dirEntries[i].Name() < dirEntries[j].Name() })
	if len(dirEntries) == 0 {
		return rep
	}

	if err := ctx.Err(); err != nil {
		rep.Error = err.Error()
		return rep
	}
	procs, procErr := runsProcessSnapshot(opts)
	if procErr == nil {
		rep.ProcessSnapshots = 1
	}

	for _, de := range dirEntries {
		if err := ctx.Err(); err != nil {
			rep.Error = err.Error()
			return rep
		}
		name := de.Name()
		childPath := filepath.Join(runsDir, name)
		if name == runsReexecDirName {
			reexecEntries := evaluateReexecDir(ctx, realRuns, childPath, minAge, now, procAlive, apply)
			for _, e := range reexecEntries {
				recordRunsEntry(&rep, e, apply)
			}
			if err := ctx.Err(); err != nil {
				rep.Error = err.Error()
				return rep
			}
			continue
		}

		e := evaluateRunDir(ctx, opts.RepoRoot, realRuns, name, childPath, minAge, now, maxWalk, procAlive, wtExists, procs, procErr)
		if err := ctx.Err(); err != nil {
			rep.Error = err.Error()
			return rep
		}
		if apply && e.Verdict == RunsVerdictReap {
			applyRunScratchReap(ctx, &e, opts, realRuns, name, minAge, now, procAlive, wtExists, &rep)
			if err := ctx.Err(); err != nil {
				rep.Error = err.Error()
				return rep
			}
		}
		recordRunsEntry(&rep, e, apply)
	}
	return rep
}

func recordRunsEntry(rep *RunsReport, e RunsEntry, apply bool) {
	rep.TotalBytes += e.Bytes
	if e.Verdict == RunsVerdictReap {
		if !apply || e.Removed {
			target := e.TargetPath
			if target == "" {
				target = e.Path
			}
			rep.Reaped = append(rep.Reaped, target)
			rep.ReapedBytes += e.Bytes
			rep.ReapedFiles += e.Files
		}
	}
	rep.Entries = append(rep.Entries, e)
}

func runsProcessSnapshot(opts RunsOptions) ([]GoTmpProcess, error) {
	if opts.Processes != nil {
		return opts.Processes()
	}
	return listGoTmpProcesses()
}

func evaluateReexecDir(ctx context.Context, realRuns, dir string, minAge time.Duration, now time.Time, procAlive func(int) bool, apply bool) []RunsEntry {
	info, err := os.Lstat(dir)
	if err != nil || !info.IsDir() {
		return nil
	}
	if err := refuseReparse(dir, info); err != nil {
		return []RunsEntry{{
			Name:    runsReexecDirName,
			Kind:    "reexec-dir",
			Path:    dir,
			Verdict: RunsVerdictKeepIndeterminate,
			Reason:  RunsReasonReparsePoint,
		}}
	}
	if !runsPathContained(realRuns, runsReexecDirName, dir) {
		return []RunsEntry{{
			Name:    runsReexecDirName,
			Kind:    "reexec-dir",
			Path:    dir,
			Verdict: RunsVerdictKeepIndeterminate,
			Reason:  RunsReasonOutsideRoot,
		}}
	}
	items, err := os.ReadDir(dir)
	if err != nil {
		return []RunsEntry{{
			Name:    runsReexecDirName,
			Kind:    "reexec-dir",
			Path:    dir,
			Verdict: RunsVerdictKeepIndeterminate,
			Reason:  RunsReasonScanFailed,
			Error:   err.Error(),
		}}
	}
	sort.Slice(items, func(i, j int) bool { return items[i].Name() < items[j].Name() })
	var out []RunsEntry
	for _, it := range items {
		if ctx.Err() != nil {
			return out
		}
		name := it.Name()
		if !strings.HasPrefix(name, "reexec-") || !strings.HasSuffix(name, ".json") {
			continue
		}
		p := filepath.Join(dir, name)
		e := evaluateReexecFile(realRuns, name, p, minAge, now, procAlive)
		if apply && e.Verdict == RunsVerdictReap {
			if ctx.Err() != nil {
				return out
			}
			recheck := evaluateReexecFile(realRuns, name, p, minAge, now, procAlive)
			if recheck.Verdict != RunsVerdictReap {
				e = recheck
			} else if ctx.Err() != nil {
				return out
			} else if err := os.Remove(p); err != nil && !os.IsNotExist(err) {
				e.Error = err.Error()
			} else {
				e.Removed = true
				e.Reason = RunsReasonReclaimed
			}
		}
		out = append(out, e)
	}
	return out
}

func evaluateReexecFile(realRuns, name, path string, minAge time.Duration, now time.Time, procAlive func(int) bool) RunsEntry {
	e := RunsEntry{
		Name:       filepath.ToSlash(filepath.Join(runsReexecDirName, name)),
		Kind:       "reexec-receipt",
		Path:       path,
		TargetPath: path,
		Files:      1,
	}
	info, err := os.Lstat(path)
	if err != nil {
		e.Verdict = RunsVerdictKeepIndeterminate
		e.Reason = RunsReasonScanFailed
		e.Error = err.Error()
		return e
	}
	e.Bytes = info.Size()
	if err := refuseReparse(path, info); err != nil || !info.Mode().IsRegular() {
		e.Verdict = RunsVerdictKeepIndeterminate
		e.Reason = RunsReasonReparsePoint
		return e
	}
	if !runsPathContained(realRuns, filepath.Join(runsReexecDirName, name), path) {
		e.Verdict = RunsVerdictKeepIndeterminate
		e.Reason = RunsReasonOutsideRoot
		return e
	}
	data, err := os.ReadFile(path)
	if err != nil {
		e.Verdict = RunsVerdictKeepIndeterminate
		e.Reason = RunsReasonScanFailed
		e.Error = err.Error()
		return e
	}
	var rec runsReexecReceipt
	if err := json.Unmarshal(data, &rec); err != nil || rec.Schema != runsReexecReceiptSchema {
		e.Verdict = RunsVerdictKeepIndeterminate
		e.Reason = RunsReasonMalformedReceipt
		return e
	}
	if rec.Phase != runsReexecPhaseTerminal {
		e.Verdict = RunsVerdictKeepLive
		e.Reason = RunsReasonInFlight
		return e
	}
	var alivePIDs []int
	for _, pid := range []int{rec.PID, rec.WrapperPID, rec.ParentPID} {
		if pid > 0 && procAlive(pid) {
			alivePIDs = appendUniqueInt(alivePIDs, pid)
		}
	}
	if len(alivePIDs) > 0 {
		sort.Ints(alivePIDs)
		e.Verdict = RunsVerdictKeepLive
		e.Reason = RunsReasonReceiptPIDAlive
		e.ReferencedBy = alivePIDs
		return e
	}
	newest := info.ModTime()
	if rec.UpdatedAt.After(newest) {
		newest = rec.UpdatedAt
	}
	if rec.StartedAt.After(newest) {
		newest = rec.StartedAt
	}
	age := now.Sub(newest)
	if age < 0 {
		age = 0
	}
	e.NewestAgeSec = age.Seconds()
	if age < minAge {
		e.Verdict = RunsVerdictKeepLive
		e.Reason = RunsReasonFresh
		return e
	}
	e.Verdict = RunsVerdictReap
	e.Reason = RunsReasonEligibleReexecTerminal
	return e
}

func evaluateRunDir(
	ctx context.Context,
	repoRoot, realRuns, name, runPath string,
	minAge time.Duration,
	now time.Time,
	maxWalk int,
	procAlive func(int) bool,
	wtExists func(string, string) bool,
	procs []GoTmpProcess,
	procErr error,
) RunsEntry {
	e := RunsEntry{
		Name: name,
		Kind: "run-scratch",
		Path: runPath,
	}
	runInfo, err := os.Lstat(runPath)
	if err != nil {
		e.Verdict = RunsVerdictKeepIndeterminate
		e.Reason = RunsReasonScanFailed
		e.Error = err.Error()
		return e
	}
	if err := refuseReparse(runPath, runInfo); err != nil {
		e.Verdict = RunsVerdictKeepIndeterminate
		e.Reason = RunsReasonReparsePoint
		return e
	}
	if !runInfo.IsDir() {
		e.Verdict = RunsVerdictKeepPreserved
		e.Reason = RunsReasonPreservedReceipts
		e.Bytes = runInfo.Size()
		e.Files = 1
		return e
	}
	if !runsPathContained(realRuns, name, runPath) {
		e.Verdict = RunsVerdictKeepIndeterminate
		e.Reason = RunsReasonOutsideRoot
		return e
	}

	scratchPath := filepath.Join(runPath, runsScratchSubdirName)
	scratchInfo, scratchErr := os.Lstat(scratchPath)
	if scratchErr != nil {
		if os.IsNotExist(scratchErr) {
			return classifyReceiptOnlyRunDir(runPath, name, now, procAlive, e)
		}
		e.Verdict = RunsVerdictKeepIndeterminate
		e.Reason = RunsReasonScanFailed
		e.Error = scratchErr.Error()
		return e
	}
	e.TargetPath = scratchPath
	if err := refuseReparse(scratchPath, scratchInfo); err != nil || !scratchInfo.IsDir() {
		e.Verdict = RunsVerdictKeepIndeterminate
		e.Reason = RunsReasonReparsePoint
		return e
	}
	if !runsPathContained(realRuns, filepath.Join(name, runsScratchSubdirName), scratchPath) {
		e.Verdict = RunsVerdictKeepIndeterminate
		e.Reason = RunsReasonOutsideRoot
		return e
	}

	newest, totalBytes, fileCount, walkReason, walkErr := walkRunScratchTree(ctx, scratchPath, scratchInfo.ModTime(), maxWalk)
	e.Bytes = totalBytes
	e.Files = fileCount
	age := now.Sub(newest)
	if age < 0 {
		age = 0
	}
	e.NewestAgeSec = age.Seconds()
	if walkReason != "" {
		e.Verdict = RunsVerdictKeepIndeterminate
		e.Reason = walkReason
		if walkErr != nil {
			e.Error = walkErr.Error()
		}
		return e
	}

	if wtExists(repoRoot, name) {
		e.Verdict = RunsVerdictKeepLive
		e.Reason = RunsReasonWorktreePresent
		return e
	}
	if scratchdir.IsHeld(scratchPath, age) || scratchdir.IsHeld(runPath, age) {
		e.Verdict = RunsVerdictKeepLive
		e.Reason = RunsReasonHolderAlive
		return e
	}
	if pid, wtLive := checkLandPendingLive(runPath, procAlive); pid > 0 {
		e.Verdict = RunsVerdictKeepLive
		e.Reason = RunsReasonReceiptPIDAlive
		e.ReferencedBy = []int{pid}
		return e
	} else if wtLive {
		e.Verdict = RunsVerdictKeepLive
		e.Reason = RunsReasonWorktreePresent
		return e
	}
	if procErr != nil {
		e.Verdict = RunsVerdictKeepIndeterminate
		e.Reason = RunsReasonProcessEnumerationFailed
		e.Error = procErr.Error()
		return e
	}
	if refs := goTmpReferencingPIDs(procs, runPath); len(refs) > 0 {
		e.Verdict = RunsVerdictKeepLive
		e.Reason = RunsReasonProcessReferenced
		e.ReferencedBy = refs
		return e
	}
	if age < minAge {
		e.Verdict = RunsVerdictKeepLive
		e.Reason = RunsReasonFresh
		return e
	}
	e.Verdict = RunsVerdictReap
	e.Reason = RunsReasonEligibleScratch
	return e
}

func classifyReceiptOnlyRunDir(runPath, name string, now time.Time, procAlive func(int) bool, e RunsEntry) RunsEntry {
	e.Kind = "run-receipts"
	entries, err := os.ReadDir(runPath)
	if err != nil {
		e.Verdict = RunsVerdictKeepIndeterminate
		e.Reason = RunsReasonScanFailed
		e.Error = err.Error()
		return e
	}
	var newest time.Time
	for _, de := range entries {
		if info, err := de.Info(); err == nil {
			if info.ModTime().After(newest) {
				newest = info.ModTime()
			}
			if !info.IsDir() {
				e.Bytes += info.Size()
				e.Files++
			}
		}
	}
	if !newest.IsZero() {
		age := now.Sub(newest)
		if age < 0 {
			age = 0
		}
		e.NewestAgeSec = age.Seconds()
	}
	if pid, wtLive := checkLandPendingLive(runPath, procAlive); pid > 0 {
		e.Verdict = RunsVerdictKeepLive
		e.Reason = RunsReasonReceiptPIDAlive
		e.ReferencedBy = []int{pid}
		return e
	} else if wtLive {
		e.Verdict = RunsVerdictKeepLive
		e.Reason = RunsReasonWorktreePresent
		return e
	}
	e.Verdict = RunsVerdictKeepPreserved
	if len(entries) == 0 {
		e.Reason = RunsReasonNoScratch
	} else {
		e.Reason = RunsReasonPreservedReceipts
	}
	return e
}

func applyRunScratchReap(
	ctx context.Context,
	e *RunsEntry,
	opts RunsOptions,
	realRuns, name string,
	minAge time.Duration,
	now time.Time,
	procAlive func(int) bool,
	wtExists func(string, string) bool,
	rep *RunsReport,
) {
	if err := ctx.Err(); err != nil {
		e.Verdict = RunsVerdictKeepIndeterminate
		e.Reason = RunsReasonCanceled
		e.Error = err.Error()
		return
	}
	runPath := e.Path
	scratchPath := e.TargetPath
	if wtExists(opts.RepoRoot, name) {
		e.Verdict = RunsVerdictKeepLive
		e.Reason = RunsReasonWorktreePresent
		return
	}
	if scratchdir.IsHeld(scratchPath, time.Duration(e.NewestAgeSec)*time.Second) ||
		scratchdir.IsHeld(runPath, time.Duration(e.NewestAgeSec)*time.Second) {
		e.Verdict = RunsVerdictKeepLive
		e.Reason = RunsReasonHolderAlive
		return
	}
	if pid, wtLive := checkLandPendingLive(runPath, procAlive); pid > 0 {
		e.Verdict = RunsVerdictKeepLive
		e.Reason = RunsReasonReceiptPIDAlive
		e.ReferencedBy = []int{pid}
		return
	} else if wtLive {
		e.Verdict = RunsVerdictKeepLive
		e.Reason = RunsReasonWorktreePresent
		return
	}
	if !runsPathContained(realRuns, filepath.Join(name, runsScratchSubdirName), scratchPath) {
		e.Verdict = RunsVerdictKeepIndeterminate
		e.Reason = RunsReasonOutsideRoot
		return
	}
	procs, procErr := runsProcessSnapshot(opts)
	if procErr != nil {
		e.Verdict = RunsVerdictKeepIndeterminate
		e.Reason = RunsReasonProcessEnumerationFailed
		e.Error = procErr.Error()
		return
	}
	rep.ProcessSnapshots++
	if refs := goTmpReferencingPIDs(procs, runPath); len(refs) > 0 {
		e.Verdict = RunsVerdictKeepLive
		e.Reason = RunsReasonProcessReferenced
		e.ReferencedBy = refs
		return
	}
	if err := ctx.Err(); err != nil {
		e.Verdict = RunsVerdictKeepIndeterminate
		e.Reason = RunsReasonCanceled
		e.Error = err.Error()
		return
	}
	if err := scratchdir.RemoveAll(scratchPath); err != nil {
		e.Error = err.Error()
		return
	}
	e.Removed = true
	e.Reason = RunsReasonReclaimed
	if remaining, err := os.ReadDir(runPath); err == nil && len(remaining) == 0 {
		if err := os.Remove(runPath); err == nil {
			e.EmptyDirGone = true
			e.Reason = RunsReasonReclaimedEmptyRunDir
		}
	}
}

func walkRunScratchTree(ctx context.Context, scratchPath string, fallbackModTime time.Time, maxWalk int) (time.Time, int64, int, string, error) {
	var (
		newest     time.Time
		totalBytes int64
		fileCount  int
		visited    int
		stopReason string
		stopErr    error
	)
	_ = filepath.WalkDir(scratchPath, func(p string, d fs.DirEntry, walkErr error) error {
		if err := ctx.Err(); err != nil {
			stopReason = RunsReasonCanceled
			stopErr = err
			return fs.SkipAll
		}
		if walkErr != nil {
			stopReason = RunsReasonScanFailed
			stopErr = walkErr
			return fs.SkipAll
		}
		visited++
		if visited > maxWalk {
			stopReason = RunsReasonWalkLimit
			return fs.SkipAll
		}
		info, err := os.Lstat(p)
		if err != nil {
			stopReason = RunsReasonScanFailed
			stopErr = err
			return fs.SkipAll
		}
		if err := refuseReparse(p, info); err != nil {
			stopReason = RunsReasonReparsePoint
			return fs.SkipAll
		}
		if info.Mode().IsRegular() {
			fileCount++
			totalBytes += info.Size()
			if info.ModTime().After(newest) {
				newest = info.ModTime()
			}
		}
		return nil
	})
	if newest.IsZero() {
		newest = fallbackModTime
	}
	return newest, totalBytes, fileCount, stopReason, stopErr
}

func checkLandPendingLive(runPath string, procAlive func(int) bool) (int, bool) {
	data, err := os.ReadFile(filepath.Join(runPath, runsLandPendingReceiptName))
	if err != nil {
		return 0, false
	}
	var rec runsLandPendingReceipt
	if err := json.Unmarshal(data, &rec); err != nil {
		return 0, false
	}
	if rec.Owner.PID > 0 && procAlive(rec.Owner.PID) {
		return rec.Owner.PID, false
	}
	if wt := strings.TrimSpace(rec.WorktreePath); wt != "" {
		if _, err := os.Lstat(wt); err == nil {
			return 0, true
		}
	}
	return 0, false
}

func defaultRunsWorktreeExists(repoRoot, runName string) bool {
	trimmed := strings.TrimPrefix(runName, "ticket-")
	candidates := []string{
		filepath.Join(repoRoot, ".worktrees", runName),
		filepath.Join(repoRoot, ".worktrees", "ticket-"+trimmed),
	}
	if trimmed != runName && trimmed != "" {
		candidates = append(candidates, filepath.Join(repoRoot, ".worktrees", trimmed))
	}
	for _, cand := range candidates {
		if _, err := os.Lstat(cand); err == nil || !os.IsNotExist(err) {
			return true
		}
	}
	return false
}

func runsPathContained(realRuns, relExpected, target string) bool {
	realTarget, err := filepath.EvalSymlinks(target)
	if err != nil {
		return false
	}
	rel, err := filepath.Rel(realRuns, filepath.Clean(realTarget))
	if err != nil || relEscapesRoot(rel) {
		return false
	}
	return sameFilesystemPath(filepath.Join(realRuns, relExpected), realTarget)
}

func appendUniqueInt(dst []int, v int) []int {
	for _, existing := range dst {
		if existing == v {
			return dst
		}
	}
	return append(dst, v)
}
