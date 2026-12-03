package perfledger

// SweepTerminalPhase represents the four-way terminal outcome of a benchmark sweep.
type SweepTerminalPhase string

const (
	SweepPhaseSucceeded       SweepTerminalPhase = "Succeeded"
	SweepPhaseFailed          SweepTerminalPhase = "Failed"
	SweepPhasePartiallyFailed SweepTerminalPhase = "PartiallyFailed"
	SweepPhaseCancelled       SweepTerminalPhase = "Cancelled"
)

// SweepRunOutcome represents the terminal state of an individual run in a sweep.
type SweepRunOutcome string

const (
	SweepRunSucceeded SweepRunOutcome = "succeeded"
	SweepRunFailed    SweepRunOutcome = "failed"
	SweepRunCancelled SweepRunOutcome = "cancelled"
)

// SweepRollupPolicy configures failure-budget and abort behavior for
// terminal-phase rollup. MaxFailures < 0 disables the failure budget cap.
type SweepRollupPolicy struct {
	MaxFailures           int
	AbortOnBudgetExceeded bool
}

// SweepRollupResult captures the four-way terminal phase and per-bucket counts.
// Cancelled runs are tracked in their own bucket and excluded from Failed.
type SweepRollupResult struct {
	Total          int
	Succeeded      int
	Failed         int
	Cancelled      int
	BudgetExceeded bool
	ShouldAbort    bool
	Phase          SweepTerminalPhase
}

// RollupSweepTerminalPhase computes the four-way terminal phase for a slice of
// run outcomes while honoring MaxFailures and excluding cancelled runs from
// the failed count.
func RollupSweepTerminalPhase(outcomes []SweepRunOutcome, policy SweepRollupPolicy) SweepRollupResult {
	var res SweepRollupResult
	for _, o := range outcomes {
		res.Total++
		switch o {
		case SweepRunSucceeded:
			res.Succeeded++
		case SweepRunFailed:
			res.Failed++
		case SweepRunCancelled:
			res.Cancelled++
		}
	}

	if policy.MaxFailures >= 0 && res.Failed > policy.MaxFailures {
		res.BudgetExceeded = true
		res.ShouldAbort = policy.AbortOnBudgetExceeded
	}

	switch {
	case res.Total == 0:
		res.Phase = SweepPhaseSucceeded
	case res.Cancelled == res.Total:
		res.Phase = SweepPhaseCancelled
	case res.Failed == 0:
		res.Phase = SweepPhaseSucceeded
	case res.BudgetExceeded || res.Succeeded == 0:
		res.Phase = SweepPhaseFailed
	default:
		res.Phase = SweepPhasePartiallyFailed
	}

	return res
}

// SweepRollupTracker accumulates run outcomes incrementally and evaluates abort
// triggers as each run completes.
type SweepRollupTracker struct {
	policy   SweepRollupPolicy
	outcomes []SweepRunOutcome
}

// NewSweepRollupTracker creates an incremental terminal-phase rollup tracker.
func NewSweepRollupTracker(policy SweepRollupPolicy) *SweepRollupTracker {
	return &SweepRollupTracker{policy: policy}
}

// Record appends an outcome and returns the updated SweepRollupResult.
func (t *SweepRollupTracker) Record(outcome SweepRunOutcome) SweepRollupResult {
	t.outcomes = append(t.outcomes, outcome)
	return RollupSweepTerminalPhase(t.outcomes, t.policy)
}

// Result returns the current SweepRollupResult.
func (t *SweepRollupTracker) Result() SweepRollupResult {
	return RollupSweepTerminalPhase(t.outcomes, t.policy)
}
