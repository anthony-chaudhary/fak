package treedoctor

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/windowgate"
)

const (
	FleetDoctorSchema           = "worktree-doctor/2"
	DefaultMasterRef            = "origin/master"
	DefaultArchiveRetentionDays = 7
	ManagedWorkerPrefix         = "fak-worker-wt-"

	ReasonOK         = "OK"
	ReasonNeedsHuman = "REPO_NEEDS_HUMAN"
	ReasonError      = "REPO_ERROR"
	ReasonNoCoverage = "NO_SCHEDULED_DOCTOR_COVERAGE"
)

var disposableMarkers = []string{"scratchpad", "pr-work"}
var managedOwnershipMarkers = []string{"lease.json", ".owner.json"}
var coverageMarkers = []string{"worktree_doctor.py", "register_worktree_doctor.ps1", "worktree doctor"}

type WorktreeSignal struct {
	Path             string   `json:"path"`
	Branch           string   `json:"branch,omitempty"`
	Head             string   `json:"-"`
	Detached         bool     `json:"-"`
	Bare             bool     `json:"-"`
	IsPrimary        bool     `json:"is_primary"`
	Dirty            bool     `json:"dirty"`
	Untracked        int      `json:"untracked"`
	MidOp            string   `json:"mid_op,omitempty"`
	UnmergedToMaster int      `json:"unmerged_to_master"`
	Unpushed         *int     `json:"unpushed"`
	AgeSeconds       *float64 `json:"age_seconds"`
	ManagedWorker    bool     `json:"-"`
	Markers          []string `json:"-"`
}

type PruneEntry struct {
	Path   string `json:"path"`
	Branch string `json:"branch,omitempty"`
}

type BlockedEntry struct {
	Path    string   `json:"path"`
	Branch  string   `json:"branch,omitempty"`
	Reasons []string `json:"reasons"`
}

type FleetPlan struct {
	MasterRef       string         `json:"master_ref"`
	Keeper          *string        `json:"keeper"`
	Prune           []PruneEntry   `json:"prune"`
	Retained        []PruneEntry   `json:"retained"`
	Blocked         []BlockedEntry `json:"blocked"`
	PrimaryOfftrack bool           `json:"primary_offtrack"`
	NeedsHuman      bool           `json:"needs_human"`
	Converged       bool           `json:"converged"`
	Notes           []string       `json:"notes"`
}

type SweepCandidate struct {
	Path       string   `json:"path"`
	Branch     string   `json:"branch,omitempty"`
	Detached   bool     `json:"detached"`
	HasWork    bool     `json:"has_work"`
	AgeSeconds *float64 `json:"age_seconds"`
}

type ArchiveSummary struct {
	Name              string `json:"name"`
	Dir               string `json:"dir"`
	TrackedPatchBytes int    `json:"tracked_patch_bytes"`
	Untracked         int    `json:"untracked"`
}

type SweepResult struct {
	Path     string          `json:"path"`
	Removed  bool            `json:"removed"`
	DryRun   bool            `json:"dry_run,omitempty"`
	Archived *ArchiveSummary `json:"archived"`
	Error    *string         `json:"error,omitempty"`
}

type PruneResult struct {
	Path    string  `json:"path"`
	Removed bool    `json:"removed"`
	DryRun  bool    `json:"dry_run,omitempty"`
	Error   *string `json:"error"`
}

type BranchResult struct {
	Branch  string  `json:"branch"`
	Deleted bool    `json:"deleted"`
	DryRun  bool    `json:"dry_run,omitempty"`
	Error   *string `json:"error"`
}

type RepoResult struct {
	Repo              string           `json:"repo"`
	MasterRef         *string          `json:"master_ref"`
	Trunk             *string          `json:"trunk"`
	ArchiveDir        *string          `json:"archive_dir"`
	Exit              int              `json:"exit"`
	Reason            string           `json:"reason"`
	Error             string           `json:"error,omitempty"`
	PathsScanned      []string         `json:"paths_scanned"`
	Retained          []string         `json:"retained"`
	Pruned            []string         `json:"pruned"`
	Blocked           []string         `json:"blocked"`
	Plan              *FleetPlan       `json:"plan,omitempty"`
	PruneResults      []PruneResult    `json:"prune_results,omitempty"`
	Swept             []SweepResult    `json:"swept,omitempty"`
	ArchiveReaped     []string         `json:"archive_reaped,omitempty"`
	DeletableBranches []string         `json:"deletable_branches,omitempty"`
	BranchResults     []BranchResult   `json:"branch_results,omitempty"`
	RemotePruned      []string         `json:"remote_pruned,omitempty"`
	Worktrees         []WorktreeSignal `json:"worktrees,omitempty"`
}

type CoverageCandidate struct {
	Path     string
	AgentsMD *string
	Identity *string
}

type CoverageRow struct {
	Repo     string `json:"repo"`
	Declared bool   `json:"declared"`
	Covered  bool   `json:"covered"`
	Reason   string `json:"reason"`
}

type AggregateVerdict struct {
	Exit       int     `json:"exit"`
	Reason     string  `json:"reason"`
	FailedRepo *string `json:"failed_repo"`
}

type FleetDoctorPayload struct {
	Schema     string        `json:"schema"`
	Repos      []RepoResult  `json:"repos"`
	Coverage   []CoverageRow `json:"coverage"`
	Exit       int           `json:"exit"`
	Reason     string        `json:"reason"`
	FailedRepo *string       `json:"failed_repo"`
}

type FleetDoctorOptions struct {
	Repos                []string
	MasterRef            string
	JSON                 bool
	Prune                bool
	Fetch                bool
	AllowBranches        []string
	PruneBranches        bool
	SweepDisposable      bool
	DisposableRoots      []string
	FreshMinutes         float64
	KeepPaths            []string
	ArchiveDir           string
	ArchiveRetentionDays int
	CoverageScan         []string
}

type stringSliceFlag []string

func (s *stringSliceFlag) String() string { return strings.Join(*s, ",") }
func (s *stringSliceFlag) Set(v string) error {
	*s = append(*s, v)
	return nil
}

func IsManagedWorkerWorktree(sig WorktreeSignal) bool {
	if sig.IsPrimary {
		return false
	}
	if sig.ManagedWorker {
		return true
	}
	for _, m := range sig.Markers {
		for _, own := range managedOwnershipMarkers {
			if m == own {
				return true
			}
		}
	}
	return IsManagedWorkerPath(sig.Path)
}

func IsManagedWorkerPath(p string) bool {
	if p == "" {
		return false
	}
	clean := strings.TrimRight(strings.ReplaceAll(p, "\\", "/"), "/")
	for _, part := range strings.Split(clean, "/") {
		if strings.HasPrefix(part, ManagedWorkerPrefix) {
			return true
		}
	}
	for _, marker := range managedOwnershipMarkers {
		if _, err := os.Stat(filepath.Join(p, marker)); err == nil {
			return true
		}
	}
	return false
}

func runFleetGit(cwd string, args ...string) (int, string, string) {
	cmd := windowgate.Command("git", args...)
	if cwd != "" {
		cmd.Dir = cwd
	}
	var stdout, stderr strings.Builder
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	err := cmd.Run()
	rc := 0
	if err != nil {
		if exitErr, ok := err.(interface{ ExitCode() int }); ok {
			rc = exitErr.ExitCode()
		} else {
			return 127, "", err.Error()
		}
	}
	return rc, strings.TrimSpace(stdout.String()), strings.TrimSpace(stderr.String())
}

func DetectMasterRef(repo string, fallback string) string {
	if fallback == "" {
		fallback = DefaultMasterRef
	}
	rc, out, _ := runFleetGit(repo, "symbolic-ref", "--quiet", "refs/remotes/origin/HEAD")
	if rc == 0 && strings.HasPrefix(out, "refs/remotes/") {
		return strings.TrimPrefix(out, "refs/remotes/")
	}
	for _, cand := range []string{"origin/main", "origin/master"} {
		if c, _, _ := runFleetGit(repo, "rev-parse", "--verify", "--quiet", cand+"^{commit}"); c == 0 {
			return cand
		}
	}
	return fallback
}

func ParseWorktreeList(porcelain string) []WorktreeSignal {
	var out []WorktreeSignal
	var cur *WorktreeSignal
	for _, line := range strings.Split(porcelain, "\n") {
		line = strings.TrimRight(line, "\r")
		if strings.TrimSpace(line) == "" {
			if cur != nil {
				out = append(out, *cur)
				cur = nil
			}
			continue
		}
		switch {
		case strings.HasPrefix(line, "worktree "):
			if cur != nil {
				out = append(out, *cur)
			}
			cur = &WorktreeSignal{Path: strings.TrimPrefix(line, "worktree ")}
		case cur == nil:
		case strings.HasPrefix(line, "HEAD "):
			cur.Head = strings.TrimPrefix(line, "HEAD ")
		case strings.HasPrefix(line, "branch "):
			ref := strings.TrimPrefix(line, "branch ")
			if idx := strings.Index(ref, "refs/heads/"); idx >= 0 {
				cur.Branch = ref[idx+len("refs/heads/"):]
			} else {
				cur.Branch = ref
			}
		case strings.TrimSpace(line) == "detached":
			cur.Detached = true
		case strings.TrimSpace(line) == "bare":
			cur.Bare = true
		}
	}
	if cur != nil {
		out = append(out, *cur)
	}
	for i := range out {
		out[i].IsPrimary = i == 0
	}
	return out
}

func midOp(wtPath string) string {
	rc, gd, _ := runFleetGit(wtPath, "rev-parse", "--git-dir")
	if rc != 0 {
		return ""
	}
	if !filepath.IsAbs(gd) {
		gd = filepath.Join(wtPath, gd)
	}
	checks := []struct{ name, marker string }{
		{"merge", "MERGE_HEAD"},
		{"rebase", "rebase-merge"},
		{"rebase", "rebase-apply"},
		{"cherry-pick", "CHERRY_PICK_HEAD"},
		{"revert", "REVERT_HEAD"},
	}
	for _, c := range checks {
		if _, err := os.Stat(filepath.Join(gd, c.marker)); err == nil {
			return c.name
		}
	}
	return ""
}

func WorktreeAgeSeconds(wtPath string, now *time.Time) *float64 {
	tNow := time.Now()
	if now != nil {
		tNow = *now
	}
	var latest time.Time
	for _, p := range []string{wtPath, filepath.Join(wtPath, ".git")} {
		if st, err := os.Stat(p); err == nil {
			if latest.IsZero() || st.ModTime().After(latest) {
				latest = st.ModTime()
			}
		}
	}
	if latest.IsZero() {
		return nil
	}
	age := tNow.Sub(latest).Seconds()
	if age < 0 {
		age = 0
	}
	return &age
}

func gitCount(cwd string, args ...string) (int, bool) {
	rc, out, _ := runFleetGit(cwd, args...)
	if rc != 0 {
		return 0, false
	}
	n, err := strconv.Atoi(strings.TrimSpace(out))
	if err != nil {
		return 0, false
	}
	return n, true
}

func gatherSignals(wt WorktreeSignal, masterRef string) WorktreeSignal {
	sig := wt
	rc, st, _ := runFleetGit(wt.Path, "status", "--porcelain")
	tracked, untracked := 0, 0
	if rc == 0 {
		for _, ln := range strings.Split(st, "\n") {
			ln = strings.TrimRight(ln, "\r")
			if strings.HasPrefix(ln, "??") {
				untracked++
			} else if strings.TrimSpace(ln) != "" {
				tracked++
			}
		}
	}
	sig.Dirty = tracked > 0
	sig.Untracked = untracked
	sig.MidOp = midOp(wt.Path)
	if n, ok := gitCount(wt.Path, "rev-list", "--count", masterRef+"..HEAD"); ok {
		sig.UnmergedToMaster = n
	}
	if n, ok := gitCount(wt.Path, "rev-list", "--count", "@{u}..HEAD"); ok {
		sig.Unpushed = &n
	}
	sig.AgeSeconds = WorktreeAgeSeconds(wt.Path, nil)
	sig.ManagedWorker = IsManagedWorkerPath(wt.Path)
	return sig
}

func IssuesOf(sig WorktreeSignal) []string {
	var out []string
	if sig.MidOp != "" {
		out = append(out, sig.MidOp+" in progress")
	}
	if sig.Dirty {
		out = append(out, "uncommitted changes")
	}
	if sig.Untracked > 0 {
		out = append(out, fmt.Sprintf("%d untracked file(s)", sig.Untracked))
	}
	if sig.UnmergedToMaster > 0 {
		out = append(out, fmt.Sprintf("%d commit(s) not on master", sig.UnmergedToMaster))
	}
	return out
}

func IsOnMaster(sig WorktreeSignal, trunk string) bool {
	if trunk == "" {
		trunk = "master"
	}
	return sig.Branch == trunk
}

func primaryHardIssues(sig WorktreeSignal) []string {
	if sig.MidOp != "" {
		return []string{sig.MidOp + " in progress"}
	}
	return nil
}

func IsCleanMaster(sig WorktreeSignal, trunk string) bool {
	return IsOnMaster(sig, trunk) && len(IssuesOf(sig)) == 0
}

func SafeToRemove(sig WorktreeSignal) bool {
	return !sig.IsPrimary && !IsManagedWorkerWorktree(sig) && len(IssuesOf(sig)) == 0
}

func MakeFleetPlan(rawSigs []WorktreeSignal, masterRef string, allowBranches []string, trunk string) FleetPlan {
	if masterRef == "" {
		masterRef = DefaultMasterRef
	}
	if trunk == "" {
		trunk = "master"
	}
	allow := make(map[string]bool, len(allowBranches))
	for _, b := range allowBranches {
		allow[b] = true
	}
	var sigs []WorktreeSignal
	for _, s := range rawSigs {
		if !IsManagedWorkerWorktree(s) {
			sigs = append(sigs, s)
		}
	}

	var primary *WorktreeSignal
	var cleanMasters []*WorktreeSignal
	for i := range sigs {
		if sigs[i].IsPrimary && primary == nil {
			primary = &sigs[i]
		}
		if IsCleanMaster(sigs[i], trunk) {
			cleanMasters = append(cleanMasters, &sigs[i])
		}
	}

	var keeper *WorktreeSignal
	if primary != nil && IsCleanMaster(*primary, trunk) {
		keeper = primary
	} else if len(cleanMasters) > 0 {
		keeper = cleanMasters[0]
	}

	isRetained := func(s WorktreeSignal) bool {
		return !s.IsPrimary && s.Branch != "" && allow[s.Branch]
	}

	retained := []PruneEntry{}
	blocked := []BlockedEntry{}
	prune := []PruneEntry{}

	for i := range sigs {
		s := &sigs[i]
		if isRetained(*s) {
			retained = append(retained, PruneEntry{Path: s.Path, Branch: s.Branch})
			continue
		}
		iss := IssuesOf(*s)
		if !s.IsPrimary && len(iss) > 0 {
			blocked = append(blocked, BlockedEntry{Path: s.Path, Branch: s.Branch, Reasons: iss})
		}
		if s == keeper || s.IsPrimary || !SafeToRemove(*s) {
			continue
		}
		otherCleanMasters := 0
		for _, m := range cleanMasters {
			if m != s {
				otherCleanMasters++
			}
		}
		if IsCleanMaster(*s, trunk) && keeper == nil && otherCleanMasters == 0 {
			continue
		}
		prune = append(prune, PruneEntry{Path: s.Path, Branch: s.Branch})
	}

	primaryOffMaster := primary != nil && !IsOnMaster(*primary, trunk)
	var primaryStuck []string
	if primary != nil {
		primaryStuck = primaryHardIssues(*primary)
	}
	nonRetainedCount := 0
	for _, s := range sigs {
		if !isRetained(s) {
			nonRetainedCount++
		}
	}
	converged := nonRetainedCount == 1 && keeper != nil && keeper.IsPrimary
	needsHuman := len(blocked) > 0 || primaryOffMaster || len(primaryStuck) > 0

	notes := []string{}
	if primaryOffMaster {
		why := IssuesOf(*primary)
		if len(why) == 0 {
			why = []string{fmt.Sprintf("on '%s', not %s", primary.Branch, trunk)}
		}
		notes = append(notes, fmt.Sprintf("primary worktree %s is off %s: %s (resolve, then `git -C %s switch %s`)",
			primary.Path, trunk, strings.Join(why, ", "), primary.Path, trunk))
	}
	if len(primaryStuck) > 0 {
		notes = append(notes, fmt.Sprintf("primary worktree %s on %s but stuck: %s (resolve before it blocks further work)",
			primary.Path, trunk, strings.Join(primaryStuck, ", ")))
	}
	masterPositioned := false
	for _, s := range sigs {
		if IsOnMaster(s, trunk) {
			masterPositioned = true
			break
		}
	}
	if keeper == nil && !masterPositioned {
		notes = append(notes, fmt.Sprintf("no %s worktree exists yet — nothing is safe to keep/prune", trunk))
	} else if keeper == nil {
		notes = append(notes, fmt.Sprintf("primary is on %s with in-flight work (normal for the shared worktree); safe surplus worktrees are still pruned", trunk))
	}
	for _, r := range retained {
		notes = append(notes, fmt.Sprintf("retained %s (allow-listed branch '%s')", r.Path, r.Branch))
	}

	var keeperPath *string
	if keeper != nil {
		kp := keeper.Path
		keeperPath = &kp
	}

	return FleetPlan{
		MasterRef:       masterRef,
		Keeper:          keeperPath,
		Prune:           prune,
		Retained:        retained,
		Blocked:         blocked,
		PrimaryOfftrack: primaryOffMaster,
		NeedsHuman:      needsHuman,
		Converged:       converged,
		Notes:           notes,
	}
}

func DeletableBranches(local []string, protected, checkedOut, merged map[string]bool) []string {
	var out []string
	for _, b := range local {
		if merged[b] && !protected[b] && !checkedOut[b] {
			out = append(out, b)
		}
	}
	sort.Strings(out)
	return out
}

func gatherBranches(repo, masterRef string) ([]string, map[string]bool, map[string]bool) {
	rc, out, _ := runFleetGit(repo, "for-each-ref", "--format=%(refname:short)", "refs/heads")
	var local []string
	if rc == 0 {
		for _, ln := range strings.Split(out, "\n") {
			if s := strings.TrimSpace(ln); s != "" {
				local = append(local, s)
			}
		}
	}
	checkedOut := map[string]bool{}
	if rcw, outw, _ := runFleetGit(repo, "worktree", "list", "--porcelain"); rcw == 0 {
		for _, w := range ParseWorktreeList(outw) {
			if w.Branch != "" {
				checkedOut[w.Branch] = true
			}
		}
	}
	merged := map[string]bool{}
	for _, b := range local {
		if n, ok := gitCount(repo, "rev-list", "--count", masterRef+".."+b); ok && n == 0 {
			merged[b] = true
		}
	}
	return local, merged, checkedOut
}

func doPruneBranches(names []string, repo string, dryRun bool) []BranchResult {
	results := make([]BranchResult, 0, len(names))
	for _, b := range names {
		if dryRun {
			results = append(results, BranchResult{Branch: b, Deleted: false, DryRun: true})
			continue
		}
		rc, _, err := runFleetGit(repo, "branch", "-d", b)
		var errPtr *string
		if rc != 0 {
			e := err
			errPtr = &e
		}
		results = append(results, BranchResult{Branch: b, Deleted: rc == 0, Error: errPtr})
	}
	return results
}

func doPrune(plan FleetPlan, dryRun bool, repo string) []PruneResult {
	results := make([]PruneResult, 0, len(plan.Prune))
	for _, p := range plan.Prune {
		if dryRun {
			results = append(results, PruneResult{Path: p.Path, Removed: false, DryRun: true})
			continue
		}
		rc, _, err := runFleetGit(repo, "worktree", "remove", p.Path)
		var errPtr *string
		if rc != 0 {
			e := err
			errPtr = &e
		}
		results = append(results, PruneResult{Path: p.Path, Removed: rc == 0, Error: errPtr})
	}
	return results
}

func hasDisposableSegment(p string, markers []string) bool {
	norm := strings.ReplaceAll(filepath.Clean(p), "\\", "/")
	for _, part := range strings.Split(norm, "/") {
		if part == "" {
			continue
		}
		low := strings.ToLower(part)
		for _, m := range markers {
			if low == strings.ToLower(m) {
				return true
			}
		}
	}
	return false
}

func normComparePath(p string) string {
	abs, err := filepath.Abs(filepath.Clean(p))
	if err != nil {
		abs = filepath.Clean(p)
	}
	if os.PathSeparator == '\\' {
		return strings.ToLower(abs)
	}
	return abs
}

func IsDisposablePath(p string, roots []string, markers []string) bool {
	if p == "" || IsManagedWorkerPath(p) {
		return false
	}
	if len(markers) == 0 {
		markers = disposableMarkers
	}
	np := normComparePath(p)
	for _, r := range roots {
		if r == "" {
			continue
		}
		nr := normComparePath(r)
		if np == nr || strings.HasPrefix(np, nr+string(os.PathSeparator)) {
			return true
		}
	}
	return hasDisposableSegment(p, markers)
}

func SweepCandidatesList(sigs []WorktreeSignal, roots []string, markers []string, freshSeconds float64, keepPaths []string) []SweepCandidate {
	if len(markers) == 0 {
		markers = disposableMarkers
	}
	keep := map[string]bool{}
	for _, kp := range keepPaths {
		if kp != "" {
			keep[normComparePath(kp)] = true
		}
	}
	var out []SweepCandidate
	for _, s := range sigs {
		if s.IsPrimary || IsManagedWorkerWorktree(s) || s.Path == "" {
			continue
		}
		if !IsDisposablePath(s.Path, roots, markers) {
			continue
		}
		if keep[normComparePath(s.Path)] {
			continue
		}
		age := math.Inf(1)
		if s.AgeSeconds != nil {
			age = *s.AgeSeconds
		}
		if age < freshSeconds {
			continue
		}
		hasWork := s.Dirty || s.Untracked > 0 || s.MidOp != ""
		var ageOut *float64
		if !math.IsInf(age, 1) {
			a := age
			ageOut = &a
		}
		out = append(out, SweepCandidate{
			Path:       s.Path,
			Branch:     s.Branch,
			Detached:   s.Detached,
			HasWork:    hasWork,
			AgeSeconds: ageOut,
		})
	}
	return out
}

func archiveWorktree(wtPath, archiveDir string) *ArchiveSummary {
	name := filepath.Base(filepath.Clean(wtPath))
	if name == "" || name == "." || name == string(os.PathSeparator) {
		name = "wt"
	}
	dest := filepath.Join(archiveDir, name)
	_ = os.MkdirAll(dest, 0o755)
	summary := &ArchiveSummary{Name: name, Dir: dest}
	if rc, head, _ := runFleetGit(wtPath, "rev-parse", "HEAD"); rc == 0 {
		_ = os.WriteFile(filepath.Join(dest, "base-commit.txt"), []byte(head+"\n"), 0o644)
	}
	if rc, diff, _ := runFleetGit(wtPath, "diff", "HEAD"); rc == 0 && diff != "" {
		_ = os.WriteFile(filepath.Join(dest, "tracked.patch"), []byte(diff+"\n"), 0o644)
		summary.TrackedPatchBytes = len(diff)
	}
	if rc, others, _ := runFleetGit(wtPath, "ls-files", "--others", "--exclude-standard"); rc == 0 {
		for _, rel := range strings.Split(others, "\n") {
			rel = strings.TrimSpace(rel)
			if rel == "" {
				continue
			}
			dst := filepath.Join(dest, "untracked", rel)
			if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
				continue
			}
			data, err := os.ReadFile(filepath.Join(wtPath, rel))
			if err != nil {
				continue
			}
			if err := os.WriteFile(dst, data, 0o644); err == nil {
				summary.Untracked++
			}
		}
	}
	return summary
}

func doSweep(candidates []SweepCandidate, archiveDir, repo string, dryRun bool) []SweepResult {
	results := make([]SweepResult, 0, len(candidates))
	anyRemoved := false
	for _, c := range candidates {
		if dryRun {
			results = append(results, SweepResult{Path: c.Path, Removed: false, DryRun: true})
			continue
		}
		var arch *ArchiveSummary
		if c.HasWork {
			arch = archiveWorktree(c.Path, archiveDir)
		}
		rc, _, err := runFleetGit(repo, "worktree", "remove", "--force", c.Path)
		var errPtr *string
		if rc != 0 {
			e := err
			errPtr = &e
		} else {
			anyRemoved = true
		}
		results = append(results, SweepResult{Path: c.Path, Removed: rc == 0, Archived: arch, Error: errPtr})
	}
	if anyRemoved {
		_, _, _ = runFleetGit(repo, "worktree", "prune")
	}
	return results
}

func defaultArchiveDir() string {
	base := os.Getenv("LOCALAPPDATA")
	if base == "" {
		base = os.TempDir()
	}
	return filepath.Join(base, "Fleet", "watchdog", "worktree-archive", time.Now().Format("2006-01-02"))
}

func ReapStaleArchiveDays(archiveDir string, keepDays int, today *time.Time) []string {
	t := time.Now()
	if today != nil {
		t = *today
	}
	todayDate := time.Date(t.Year(), t.Month(), t.Day(), 0, 0, 0, 0, time.UTC)
	cutoff := todayDate.AddDate(0, 0, -keepDays)
	norm := filepath.Clean(archiveDir)
	base := filepath.Dir(norm)
	current := filepath.Base(norm)
	entries, err := os.ReadDir(base)
	if err != nil {
		return nil
	}
	var names []string
	for _, e := range entries {
		names = append(names, e.Name())
	}
	sort.Strings(names)
	var removed []string
	for _, name := range names {
		if name == current {
			continue
		}
		dayPath := filepath.Join(base, name)
		st, err := os.Stat(dayPath)
		if err != nil || !st.IsDir() {
			continue
		}
		day, err := time.Parse("2006-01-02", name)
		if err != nil {
			continue
		}
		if day.Before(cutoff) {
			if os.RemoveAll(dayPath) == nil {
				removed = append(removed, name)
			}
		}
	}
	return removed
}

func AgentsMDDeclaresDoctor(text string) bool {
	if text == "" {
		return false
	}
	low := strings.ToLower(text)
	for _, m := range coverageMarkers {
		if strings.Contains(low, m) {
			return true
		}
	}
	return false
}

func readAgentsMD(repo string) *string {
	data, err := os.ReadFile(filepath.Join(repo, "AGENTS.md"))
	if err != nil {
		return nil
	}
	s := string(data)
	return &s
}

func RepoIdentity(repo string) *string {
	rc, out, _ := runFleetGit(repo, "config", "--get", "remote.origin.url")
	if rc != 0 {
		return nil
	}
	u := strings.TrimSuffix(strings.TrimRight(strings.TrimSpace(out), "/"), ".git")
	u = strings.ToLower(u)
	if u == "" {
		return nil
	}
	return &u
}

func ScanCoverageRoots(dirs []string, readFn func(string) *string, identifyFn func(string) *string) []CoverageCandidate {
	if readFn == nil {
		readFn = readAgentsMD
	}
	if identifyFn == nil {
		identifyFn = RepoIdentity
	}
	seen := map[string]bool{}
	var out []CoverageCandidate
	for _, d := range dirs {
		cands := []string{d}
		if entries, err := os.ReadDir(d); err == nil {
			var names []string
			for _, e := range entries {
				names = append(names, e.Name())
			}
			sort.Strings(names)
			for _, name := range names {
				cands = append(cands, filepath.Join(d, name))
			}
		}
		for _, c := range cands {
			st, err := os.Stat(c)
			if err != nil || !st.IsDir() {
				continue
			}
			key := normComparePath(c)
			if seen[key] {
				continue
			}
			seen[key] = true
			abs, err := filepath.Abs(c)
			if err != nil {
				abs = c
			}
			txt := readFn(c)
			var id *string
			if txt != nil && AgentsMDDeclaresDoctor(*txt) {
				id = identifyFn(c)
			}
			out = append(out, CoverageCandidate{Path: abs, AgentsMD: txt, Identity: id})
		}
	}
	return out
}

func CoverageGaps(candidates []CoverageCandidate, scanned []string, scannedIdentities []string) []CoverageRow {
	have := map[string]bool{}
	for _, p := range scanned {
		have[normComparePath(p)] = true
	}
	haveIDs := map[string]bool{}
	for _, id := range scannedIdentities {
		if id != "" {
			haveIDs[id] = true
		}
	}
	type group struct {
		paths    []string
		identity string
	}
	groups := map[string]*group{}
	var groupKeys []string
	for _, cand := range candidates {
		if cand.AgentsMD == nil || !AgentsMDDeclaresDoctor(*cand.AgentsMD) {
			continue
		}
		if cand.Identity == nil {
			continue
		}
		id := *cand.Identity
		key := id
		if key == "" {
			key = normComparePath(cand.Path)
		}
		g, ok := groups[key]
		if !ok {
			g = &group{identity: id}
			groups[key] = g
			groupKeys = append(groupKeys, key)
		}
		abs, err := filepath.Abs(cand.Path)
		if err != nil {
			abs = cand.Path
		}
		g.paths = append(g.paths, abs)
	}

	rows := make([]CoverageRow, 0, len(groupKeys))
	for _, k := range groupKeys {
		g := groups[k]
		covered := (g.identity != "" && haveIDs[g.identity]) ||
			(g.identity != "" && have[normComparePath(g.identity)])
		if !covered {
			for _, p := range g.paths {
				if have[normComparePath(p)] {
					covered = true
					break
				}
			}
		}
		canonical := g.paths[0]
		for _, p := range g.paths[1:] {
			if len(p) < len(canonical) || (len(p) == len(canonical) && normComparePath(p) < normComparePath(canonical)) {
				canonical = p
			}
		}
		reason := ReasonOK
		if !covered {
			reason = ReasonNoCoverage
		}
		rows = append(rows, CoverageRow{Repo: canonical, Declared: true, Covered: covered, Reason: reason})
	}
	sort.Slice(rows, func(i, j int) bool {
		return normComparePath(rows[i].Repo) < normComparePath(rows[j].Repo)
	})
	return rows
}

func AggregateFleetResult(rows []RepoResult, coverage []CoverageRow) AggregateVerdict {
	for _, check := range []struct {
		code   int
		reason string
	}{
		{2, ReasonError},
		{1, ReasonNeedsHuman},
	} {
		for _, r := range rows {
			if r.Exit == check.code {
				repo := r.Repo
				return AggregateVerdict{Exit: check.code, Reason: check.reason, FailedRepo: &repo}
			}
		}
	}
	for _, c := range coverage {
		if !c.Covered {
			repo := c.Repo
			return AggregateVerdict{Exit: 1, Reason: ReasonNoCoverage, FailedRepo: &repo}
		}
	}
	return AggregateVerdict{Exit: 0, Reason: ReasonOK, FailedRepo: nil}
}

func collectFleet(repo, masterRef string, fetch bool) ([]WorktreeSignal, error) {
	if fetch {
		remote := "origin"
		branch := masterRef
		if strings.Contains(masterRef, "/") {
			parts := strings.SplitN(masterRef, "/", 2)
			remote, branch = parts[0], parts[1]
		}
		_, _, _ = runFleetGit(repo, "fetch", remote, branch)
	}
	rc, out, err := runFleetGit(repo, "worktree", "list", "--porcelain")
	if rc != 0 {
		if err == "" {
			err = "git worktree list failed"
		}
		return nil, fmt.Errorf("%s", err)
	}
	raw := ParseWorktreeList(out)
	sigs := make([]WorktreeSignal, 0, len(raw))
	for _, w := range raw {
		if !w.Bare {
			sigs = append(sigs, gatherSignals(w, masterRef))
		}
	}
	return sigs, nil
}

type repoCtx struct {
	sigs  []WorktreeSignal
	plan  FleetPlan
	trunk string
}

func runFleetRepo(repo string, opts FleetDoctorOptions) (RepoResult, *repoCtx) {
	absRepo, err := filepath.Abs(repo)
	if err != nil {
		absRepo = repo
	}
	res := RepoResult{
		Repo:         absRepo,
		PathsScanned: []string{},
		Retained:     []string{},
		Pruned:       []string{},
		Blocked:      []string{},
	}
	masterRef := opts.MasterRef
	if masterRef == "" {
		masterRef = DetectMasterRef(absRepo, DefaultMasterRef)
	}
	trunk := masterRef
	if strings.Contains(masterRef, "/") {
		trunk = strings.SplitN(masterRef, "/", 2)[1]
	}
	archiveDir := opts.ArchiveDir
	if archiveDir == "" {
		archiveDir = defaultArchiveDir()
	}
	res.MasterRef = &masterRef
	res.Trunk = &trunk
	res.ArchiveDir = &archiveDir

	sigs, err := collectFleet(absRepo, masterRef, opts.Fetch)
	if err != nil {
		res.Exit = 2
		res.Reason = ReasonError
		res.Error = err.Error()
		return res, nil
	}

	cands := SweepCandidatesList(sigs, opts.DisposableRoots, nil, opts.FreshMinutes*60.0, opts.KeepPaths)
	var swept []SweepResult
	if len(cands) > 0 {
		swept = doSweep(cands, archiveDir, absRepo, !opts.SweepDisposable)
		for _, r := range swept {
			if r.Removed {
				if refreshed, rErr := collectFleet(absRepo, masterRef, false); rErr == nil {
					sigs = refreshed
				}
				break
			}
		}
	}
	var archiveReaped []string
	if opts.SweepDisposable {
		archiveReaped = ReapStaleArchiveDays(archiveDir, opts.ArchiveRetentionDays, nil)
	}

	plan := MakeFleetPlan(sigs, masterRef, opts.AllowBranches, trunk)
	var pruned []PruneResult
	if len(plan.Prune) > 0 {
		pruned = doPrune(plan, !opts.Prune, absRepo)
	}

	protected := map[string]bool{"master": true, trunk: true}
	for _, b := range opts.AllowBranches {
		protected[b] = true
	}
	local, merged, checkedOut := gatherBranches(absRepo, masterRef)
	deletable := DeletableBranches(local, protected, checkedOut, merged)
	var branchResults []BranchResult
	if len(deletable) > 0 {
		branchResults = doPruneBranches(deletable, absRepo, !opts.PruneBranches)
	}
	var remotePruned []string
	if opts.PruneBranches {
		if rc, out, _ := runFleetGit(absRepo, "remote", "prune", "origin"); rc == 0 {
			for _, ln := range strings.Split(out, "\n") {
				if s := strings.TrimSpace(ln); s != "" {
					remotePruned = append(remotePruned, s)
				}
			}
		}
	}

	if plan.Converged || !plan.NeedsHuman {
		res.Exit = 0
		res.Reason = ReasonOK
	} else {
		res.Exit = 1
		res.Reason = ReasonNeedsHuman
	}
	for _, s := range sigs {
		res.PathsScanned = append(res.PathsScanned, s.Path)
	}
	for _, r := range plan.Retained {
		res.Retained = append(res.Retained, r.Path)
	}
	for _, r := range pruned {
		if r.Removed {
			res.Pruned = append(res.Pruned, r.Path)
		}
	}
	for _, b := range plan.Blocked {
		res.Blocked = append(res.Blocked, b.Path)
	}
	res.Plan = &plan
	res.PruneResults = pruned
	res.Swept = swept
	res.ArchiveReaped = archiveReaped
	res.DeletableBranches = deletable
	res.BranchResults = branchResults
	res.RemotePruned = remotePruned
	res.Worktrees = sigs
	return res, &repoCtx{sigs: sigs, plan: plan, trunk: trunk}
}

func RenderFleetText(sigs []WorktreeSignal, plan FleetPlan, trunk string) string {
	lines := []string{
		fmt.Sprintf("worktree doctor — invariant: one worktree on %s (ref %s)", trunk, plan.MasterRef),
		"",
	}
	retainedPaths := map[string]bool{}
	for _, r := range plan.Retained {
		retainedPaths[r.Path] = true
	}
	for _, s := range sigs {
		tag := "       "
		if s.IsPrimary {
			tag = "primary"
		}
		iss := IssuesOf(s)
		var state string
		switch {
		case IsManagedWorkerWorktree(s):
			state = "MANAGED WORKER (skipped)"
		case retainedPaths[s.Path]:
			if len(iss) > 0 {
				state = "RETAINED (allow-listed): " + strings.Join(iss, ", ")
			} else {
				state = "RETAINED (allow-listed): clean"
			}
		case len(iss) == 0:
			state = "CLEAN"
		case s.IsPrimary && IsOnMaster(s, trunk) && len(primaryHardIssues(s)) == 0:
			state = "IN-FLIGHT (shared worktree): " + strings.Join(iss, ", ")
		default:
			state = "BLOCKED: " + strings.Join(iss, ", ")
		}
		keep := ""
		if plan.Keeper != nil && s.Path == *plan.Keeper {
			keep = "  <- KEEP"
		}
		br := s.Branch
		if br == "" {
			br = "DETACHED"
		}
		lines = append(lines, fmt.Sprintf("  [%s] %-20s %s%s", tag, br, state, keep))
		lines = append(lines, fmt.Sprintf("          %s", s.Path))
	}
	lines = append(lines, "")
	if len(plan.Prune) > 0 {
		lines = append(lines, "SAFE TO PRUNE (clean + fully merged to master):")
		for _, p := range plan.Prune {
			lines = append(lines, fmt.Sprintf("  - %s  (%s)", p.Path, p.Branch))
		}
	} else {
		lines = append(lines, "SAFE TO PRUNE: none")
	}
	if len(plan.Blocked) > 0 {
		lines = append(lines, "", "PASSED (has work — left untouched):")
		for _, b := range plan.Blocked {
			lines = append(lines, fmt.Sprintf("  - %s  (%s): %s", b.Path, b.Branch, strings.Join(b.Reasons, ", ")))
		}
	}
	for _, n := range plan.Notes {
		lines = append(lines, "", "NOTE: "+n)
	}
	lines = append(lines, "")
	if plan.Converged {
		lines = append(lines, "CONVERGED")
	} else {
		lines = append(lines, "NOT converged toward single-master")
	}
	return strings.Join(lines, "\n")
}

func renderRepoText(res RepoResult, ctx *repoCtx, opts FleetDoctorOptions) string {
	lines := []string{fmt.Sprintf("===== %s =====", res.Repo)}
	if ctx == nil {
		lines = append(lines, fmt.Sprintf("worktree_doctor: %s", res.Error))
		lines = append(lines, fmt.Sprintf("[exit %d %s]", res.Exit, res.Reason))
		return strings.Join(lines, "\n")
	}
	lines = append(lines, RenderFleetText(ctx.sigs, ctx.plan, ctx.trunk))
	if len(res.Swept) > 0 {
		verb := "WOULD SWEEP (run with --sweep-disposable)"
		if opts.SweepDisposable {
			verb = "SWEPT"
		}
		archDir := ""
		if res.ArchiveDir != nil {
			archDir = *res.ArchiveDir
		}
		lines = append(lines, "", fmt.Sprintf("DISPOSABLE SCRATCH WORKTREES — %s (archive: %s):", verb, archDir))
		for _, r := range res.Swept {
			switch {
			case r.DryRun:
				lines = append(lines, "  - "+r.Path)
			case r.Removed:
				tag := ""
				if r.Archived != nil {
					tag = fmt.Sprintf(" [archived %dB diff, %d untracked]", r.Archived.TrackedPatchBytes, r.Archived.Untracked)
				}
				lines = append(lines, fmt.Sprintf("  - reaped %s%s", r.Path, tag))
			default:
				errStr := ""
				if r.Error != nil {
					errStr = *r.Error
				}
				lines = append(lines, fmt.Sprintf("  - FAILED %s: %s", r.Path, errStr))
			}
		}
	}
	if len(res.ArchiveReaped) > 0 {
		lines = append(lines, fmt.Sprintf("  reaped %d stale archive day(s) (> %dd): %s",
			len(res.ArchiveReaped), opts.ArchiveRetentionDays, strings.Join(res.ArchiveReaped, ", ")))
	}
	if len(res.PruneResults) > 0 {
		lines = append(lines, "")
		for _, r := range res.PruneResults {
			switch {
			case r.DryRun:
				lines = append(lines, fmt.Sprintf("  would remove %s (run with --prune)", r.Path))
			case r.Removed:
				lines = append(lines, fmt.Sprintf("  removed %s", r.Path))
			default:
				errStr := ""
				if r.Error != nil {
					errStr = *r.Error
				}
				lines = append(lines, fmt.Sprintf("  FAILED to remove %s: %s", r.Path, errStr))
			}
		}
	}
	lines = append(lines, "")
	if len(res.DeletableBranches) > 0 {
		verb := "would delete (run with --prune-branches)"
		if opts.PruneBranches {
			verb = "delete"
		}
		mref := ""
		if res.MasterRef != nil {
			mref = *res.MasterRef
		}
		lines = append(lines, fmt.Sprintf("STALE LOCAL BRANCHES (%s): merged to %s, not checked out", verb, mref))
		for _, r := range res.BranchResults {
			switch {
			case r.DryRun:
				lines = append(lines, "  - "+r.Branch)
			case r.Deleted:
				lines = append(lines, "  - deleted "+r.Branch)
			default:
				errStr := ""
				if r.Error != nil {
					errStr = *r.Error
				}
				lines = append(lines, fmt.Sprintf("  - FAILED %s: %s", r.Branch, errStr))
			}
		}
	} else {
		lines = append(lines, "STALE LOCAL BRANCHES: none")
	}
	if len(res.RemotePruned) > 0 {
		lines = append(lines, "remote-tracking refs pruned: "+strings.Join(res.RemotePruned, ", "))
	}
	lines = append(lines, fmt.Sprintf("[exit %d %s]", res.Exit, res.Reason))
	return strings.Join(lines, "\n")
}

func RunFleetDoctor(stdout, stderr io.Writer, argv []string) int {
	return runFleetDoctorWith(stdout, stderr, argv, runFleetRepo, RepoIdentity)
}

func runFleetDoctorWith(
	stdout, stderr io.Writer,
	argv []string,
	repoFn func(string, FleetDoctorOptions) (RepoResult, *repoCtx),
	idFn func(string) *string,
) int {
	fs := flag.NewFlagSet("fak worktree doctor", flag.ContinueOnError)
	fs.SetOutput(stderr)
	var repos, allowBranches, disposableRoots, keepPaths, coverageScan stringSliceFlag
	fs.Var(&repos, "repo", "repo path (repeatable; default: cwd)")
	fs.Var(&allowBranches, "allow-branch", "branch intentionally kept in its own worktree (repeatable)")
	fs.Var(&disposableRoots, "disposable-root", "extra root whose worktrees are disposable (repeatable)")
	fs.Var(&keepPaths, "keep-path", "never sweep this worktree path (repeatable)")
	fs.Var(&coverageScan, "coverage-scan", "audit DIR and its immediate subdirectories for scheduled doctor coverage (repeatable)")
	masterRef := fs.String("master-ref", "", "trunk remote ref (default: auto-detect origin/HEAD)")
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	prune := fs.Bool("prune", false, "remove the safe worktrees (else dry-run)")
	fetch := fs.Bool("fetch", false, "refresh master-ref's remote first")
	pruneBranches := fs.Bool("prune-branches", false, "also delete merged, non-checked-out local branches")
	sweepDisposable := fs.Bool("sweep-disposable", false, "archive-then-force-remove dead scratch worktrees")
	freshMinutes := fs.Float64("fresh-minutes", 180.0, "spare a scratch worktree touched within this many minutes")
	archiveDir := fs.String("archive-dir", "", "where sweep archives a dirty worktree's work before removal")
	archiveRetentionDays := fs.Int("archive-retention-days", DefaultArchiveRetentionDays, "reap sweep-archive day-directories older than N days")
	if err := fs.Parse(argv); err != nil {
		return 2
	}

	opts := FleetDoctorOptions{
		Repos:                repos,
		MasterRef:            *masterRef,
		JSON:                 *asJSON,
		Prune:                *prune,
		Fetch:                *fetch,
		AllowBranches:        allowBranches,
		PruneBranches:        *pruneBranches,
		SweepDisposable:      *sweepDisposable,
		DisposableRoots:      disposableRoots,
		FreshMinutes:         *freshMinutes,
		KeepPaths:            keepPaths,
		ArchiveDir:           *archiveDir,
		ArchiveRetentionDays: *archiveRetentionDays,
		CoverageScan:         coverageScan,
	}

	rawRepos := opts.Repos
	if len(rawRepos) == 0 {
		rawRepos = []string{"."}
	}
	seen := map[string]bool{}
	var uniqueRepos []string
	for _, r := range rawRepos {
		k := normComparePath(r)
		if !seen[k] {
			seen[k] = true
			uniqueRepos = append(uniqueRepos, r)
		}
	}

	results := make([]RepoResult, 0, len(uniqueRepos))
	ctxs := make([]*repoCtx, 0, len(uniqueRepos))
	scannedPaths := make([]string, 0, len(uniqueRepos))
	var scannedIDs []string
	for _, r := range uniqueRepos {
		res, ctx := repoFn(r, opts)
		results = append(results, res)
		ctxs = append(ctxs, ctx)
		scannedPaths = append(scannedPaths, res.Repo)
		if id := idFn(res.Repo); id != nil {
			scannedIDs = append(scannedIDs, *id)
		}
	}

	coverage := CoverageGaps(ScanCoverageRoots(opts.CoverageScan, nil, idFn), scannedPaths, scannedIDs)
	verdict := AggregateFleetResult(results, coverage)

	if opts.JSON {
		payload := FleetDoctorPayload{
			Schema:     FleetDoctorSchema,
			Repos:      results,
			Coverage:   coverage,
			Exit:       verdict.Exit,
			Reason:     verdict.Reason,
			FailedRepo: verdict.FailedRepo,
		}
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(payload)
	} else {
		for i, res := range results {
			if ctxs[i] == nil {
				fmt.Fprintf(stderr, "worktree_doctor: %s: %s\n", res.Repo, res.Error)
			}
			fmt.Fprintln(stdout, renderRepoText(res, ctxs[i], opts))
			fmt.Fprintln(stdout)
		}
		for _, c := range coverage {
			if !c.Covered {
				fmt.Fprintf(stdout, "COVERAGE: %s %s — its AGENTS.md promises a scheduled worktree doctor, but no --repo in this run maintains it\n", c.Repo, c.Reason)
			}
		}
		failed := ""
		if verdict.FailedRepo != nil {
			failed = " repo=" + *verdict.FailedRepo
		}
		fmt.Fprintf(stdout, "RESULT: exit=%d reason=%s%s\n", verdict.Exit, verdict.Reason, failed)
	}
	return verdict.Exit
}
