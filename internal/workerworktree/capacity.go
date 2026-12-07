package workerworktree

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/worktreeprune"
)

const (
	CapacityAdvisorySchema = "fak-worker-worktree-capacity/1"
	// AdvisoryCapacitySetpoint is the fail-open operator checkpoint for sanctioned
	// worker worktrees. It is deliberately not an admission limit: prepare remains
	// available when the census is unavailable or growth has not been justified.
	AdvisoryCapacitySetpoint = 50
	// ActiveWorktreeWIPCapEnv configures the active worker-worktree WIP cap
	// enforced by `fak worktree worker prepare` (0 disables enforcement).
	ActiveWorktreeWIPCapEnv = "FAK_WORKTREE_WIP_CAP"
	// DefaultActiveWorktreeWIPCap is the default active worker-worktree WIP cap.
	DefaultActiveWorktreeWIPCap = 32
	// PrepareCodeWIPCapExceeded is returned when active worker worktrees remain
	// at or above the configured WIP cap after bounded auto-reap.
	PrepareCodeWIPCapExceeded = "WIP_CAP_EXCEEDED"
)

type CapacityStatus string

const (
	CapacityWithinSetpoint      CapacityStatus = "WITHIN_SETPOINT"
	CapacityJustificationNeeded CapacityStatus = "JUSTIFICATION_REQUESTED"
	CapacityGrowthJustified     CapacityStatus = "GROWTH_JUSTIFIED"
	CapacityInventoryUnknown    CapacityStatus = "INVENTORY_UNKNOWN"
)

type CapacityCensus struct {
	Known bool
	Paths []string
}

type RetainedTree struct {
	Path         string
	ColdReapable bool
	OwnerDead    bool
	Clean        bool
}

type ContractionRecommendation struct {
	Path   string `json:"path"`
	Basis  string `json:"basis"`
	Action string `json:"action"`
}

// CapacityAdvisory is deterministic lifecycle evidence for a fail-open capacity
// decision. CurrentCount is the observed census; ProspectiveCount includes the
// operation being considered (and equals CurrentCount for list).
type CapacityAdvisory struct {
	Schema                     string                      `json:"schema"`
	Setpoint                   int                         `json:"setpoint"`
	CurrentCount               int                         `json:"current_count"`
	ProspectiveCount           int                         `json:"prospective_count"`
	InventoryKnown             bool                        `json:"inventory_known"`
	AboveSetpoint              bool                        `json:"above_setpoint"`
	Allowed                    bool                        `json:"allowed"`
	Status                     CapacityStatus              `json:"status"`
	Reason                     string                      `json:"reason"`
	Message                    string                      `json:"message"`
	ContractionRecommendations []ContractionRecommendation `json:"contraction_recommendations"`
}

// CapacityCensusFor enumerates only sanctioned worker worktrees while retaining
// whether git supplied a trustworthy inventory. Count historically returns
// (0,nil) on a git error, which is correct for its compatibility contract but
// insufficient for a fail-open warning that must distinguish unknown from empty.
func CapacityCensusFor(root string, git GitRunner) CapacityCensus {
	if git == nil {
		git = defaultGit
	}
	rc, out := run(git, root, []string{"worktree", "list", "--porcelain"})
	if rc != 0 {
		return CapacityCensus{Known: false, Paths: []string{}}
	}
	paths := make([]string, 0)
	for _, path := range parseWorktreePaths(out) {
		if IsWorkerWorktree(path) {
			paths = append(paths, path)
		}
	}
	sortCapacityPaths(paths)
	return CapacityCensus{Known: true, Paths: paths}
}

// AssessCapacity reports an advisory only. Allowed is always true, including
// unknown inventories and unjustified growth, so capacity telemetry can never
// wedge worker preparation.
func AssessCapacity(currentCount, prospectiveCount int, inventoryKnown bool, reason string, trees []RetainedTree) CapacityAdvisory {
	if currentCount < 0 {
		currentCount = 0
	}
	if prospectiveCount < currentCount {
		prospectiveCount = currentCount
	}
	reason = strings.Join(strings.Fields(reason), " ")
	out := CapacityAdvisory{
		Schema:                     CapacityAdvisorySchema,
		Setpoint:                   AdvisoryCapacitySetpoint,
		CurrentCount:               currentCount,
		ProspectiveCount:           prospectiveCount,
		InventoryKnown:             inventoryKnown,
		Allowed:                    true,
		Reason:                     reason,
		ContractionRecommendations: []ContractionRecommendation{},
	}
	if !inventoryKnown {
		out.Status = CapacityInventoryUnknown
		out.Message = "worker worktree inventory is unknown; capacity advisory failed open and the operation remains allowed"
		return out
	}

	out.AboveSetpoint = prospectiveCount > AdvisoryCapacitySetpoint
	if !out.AboveSetpoint {
		out.Status = CapacityWithinSetpoint
		out.Message = capacityWithinMessage(prospectiveCount)
		return out
	}

	out.ContractionRecommendations = safeContractionRecommendations(trees)
	if reason == "" {
		out.Status = CapacityJustificationNeeded
		out.Message = capacityJustificationMessage(prospectiveCount)
		return out
	}
	out.Status = CapacityGrowthJustified
	out.Message = capacityJustifiedMessage(prospectiveCount, reason)
	return out
}

func capacityWithinMessage(count int) string {
	return "worker worktree capacity " + strconv.Itoa(count) + " is at or below advisory setpoint " + strconv.Itoa(AdvisoryCapacitySetpoint)
}

func capacityJustificationMessage(count int) string {
	return "worker worktree capacity " + strconv.Itoa(count) + " exceeds advisory setpoint " + strconv.Itoa(AdvisoryCapacitySetpoint) + "; provide --capacity-reason to justify growth; the operation remains allowed"
}

func capacityJustifiedMessage(count int, reason string) string {
	return "worker worktree capacity " + strconv.Itoa(count) + " exceeds advisory setpoint " + strconv.Itoa(AdvisoryCapacitySetpoint) + " with recorded justification: " + reason + "; the operation remains allowed"
}

func safeContractionRecommendations(trees []RetainedTree) []ContractionRecommendation {
	out := make([]ContractionRecommendation, 0)
	seen := map[string]bool{}
	for _, tree := range trees {
		path := strings.TrimSpace(tree.Path)
		if path == "" || !tree.Clean {
			continue
		}
		recommendation := ContractionRecommendation{Path: path}
		switch {
		case tree.ColdReapable:
			recommendation.Basis = "COLD_REAPABLE"
			recommendation.Action = "fak worktree worker reap --all-cold"
		case tree.OwnerDead:
			recommendation.Basis = "OWNER_DEAD_CLEAN"
			recommendation.Action = "fak worktree worker gc --dry-run"
		default:
			continue
		}
		key := recommendation.Path + "\x00" + recommendation.Basis
		if !seen[key] {
			seen[key] = true
			out = append(out, recommendation)
		}
	}
	sort.Slice(out, func(i, j int) bool {
		left := strings.ToLower(strings.ReplaceAll(out[i].Path, "\\", "/"))
		right := strings.ToLower(strings.ReplaceAll(out[j].Path, "\\", "/"))
		if left == right {
			if out[i].Path == out[j].Path {
				return out[i].Basis < out[j].Basis
			}
			return out[i].Path < out[j].Path
		}
		return left < right
	})
	return out
}

func sortCapacityPaths(paths []string) {
	sort.Slice(paths, func(i, j int) bool {
		left := strings.ToLower(strings.ReplaceAll(paths[i], "\\", "/"))
		right := strings.ToLower(strings.ReplaceAll(paths[j], "\\", "/"))
		if left == right {
			return paths[i] < paths[j]
		}
		return left < right
	})
}

// ActiveWorktreeWIPCap returns the configured active worker-worktree WIP cap.
// A value of 0 disables enforcement.
func ActiveWorktreeWIPCap() int {
	raw := strings.TrimSpace(os.Getenv(ActiveWorktreeWIPCapEnv))
	if raw == "" {
		return DefaultActiveWorktreeWIPCap
	}
	v, err := strconv.Atoi(raw)
	if err != nil || v < 0 {
		return DefaultActiveWorktreeWIPCap
	}
	return v
}

// IsLockedInitializingOwnerLive reports whether a "locked initializing"
// registration is still owned by a live worker or ephemeral process.
func IsLockedInitializingOwnerLive(reg worktreeprune.Registration) bool {
	wt := reg.WorktreeDir()
	if wt == "" {
		return false
	}
	if IsWorkerWorktree(wt) {
		return hasLiveWorkerOwner(wt)
	}
	if isEphemeralRegistrationName(filepath.Base(wt)) {
		return ephemeralOwnerLive(filepath.Base(wt))
	}
	return false
}

// BoundedAutoReapBeforePrepare performs a time-bounded reap of dead
// "locked initializing" registrations, dead-owner worktrees, and up to
// maxColdReap clean cold worktrees before admitting a new worktree.
func BoundedAutoReapBeforePrepare(root, wtRoot string, git GitRunner, budget time.Duration, maxColdReap int) int {
	if budget <= 0 {
		budget = 10 * time.Second
	}
	ctx, cancel := context.WithTimeout(context.Background(), budget)
	defer cancel()

	boundedGit := git
	if boundedGit == nil {
		boundedGit = BoundedGitRunner(ctx)
	}

	reaped := 0
	if items, err := worktreeprune.PruneLockedInitializing(commonGitDirFor(root), worktreeprune.PruneLockedInitializingOptions{
		Now:    time.Now(),
		Grace:  DeadOwnerReapGrace,
		Apply:  true,
		IsLive: IsLockedInitializingOwnerLive,
	}); err == nil {
		for _, it := range items {
			if it.Removed {
				reaped++
			}
		}
	}

	if ctx.Err() == nil {
		sweepReport := SweepDeadWorktrees(root, wtRoot, boundedGit)
		reaped += sweepReport.Pruned
	}

	if maxColdReap > 0 && ctx.Err() == nil {
		cold := ColdReapListWithOptions(root, boundedGit, time.Now(), DefaultColdAgeFloor, hasLiveWorkerOwner, ColdReapOptions{
			Concurrency: 4,
			OwnerRoot:   root,
		})
		coldReaped := 0
		for _, item := range cold {
			if ctx.Err() != nil || coldReaped >= maxColdReap {
				break
			}
			if !item.Eligible {
				continue
			}
			if res := ForceReap(root, item.Path, boundedGit); res.Removed {
				reaped++
				coldReaped++
			}
		}
	}
	if ctx.Err() == nil {
		_, _ = PruneOrphanOwnerStamps(wtRoot, true)
	}
	return reaped
}

// CheckAndEnforceWIPCap enforces capLimit on active worker worktrees. When at
// or above capLimit (and not reusing an already-registered targetPath), it runs
// BoundedAutoReapBeforePrepare and re-checks the census before admitting.
func CheckAndEnforceWIPCap(root, wtRoot, targetPath string, git GitRunner, capLimit int, autoReapBudget time.Duration) (CapacityCensus, int, *Result) {
	census := CapacityCensusFor(root, git)
	if capLimit <= 0 || !census.Known || len(census.Paths) < capLimit {
		return census, 0, nil
	}
	if targetPath != "" {
		if live, _ := liveWorktreeRegistration(root, targetPath, git); live {
			return census, 0, nil
		}
	}
	reaped := BoundedAutoReapBeforePrepare(root, wtRoot, git, autoReapBudget, 8)
	census = CapacityCensusFor(root, git)
	if census.Known && len(census.Paths) >= capLimit {
		return census, reaped, &Result{
			OK:        false,
			Code:      PrepareCodeWIPCapExceeded,
			Path:      targetPath,
			Preserved: true,
			Reason:    fmt.Sprintf("active worker worktree count %d reached WIP cap %d (auto-reap freed %d); reap cold/done worktrees or raise --wip-cap / %s", len(census.Paths), capLimit, reaped, ActiveWorktreeWIPCapEnv),
		}
	}
	return census, reaped, nil
}
