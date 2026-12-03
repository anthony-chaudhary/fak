package perfledger

// PhaseErrorCounts captures per-phase worker and response-processing error counts.
type PhaseErrorCounts struct {
	Phase                    string
	TotalWorkerErrors        int
	SkippedContextOverflow   int
	ResponseProcessingErrors int
	ReportedWorkers          int
	ExpectedWorkers          int
}

// ErrorSplitAccounting holds the reconciled error split for a phase.
type ErrorSplitAccounting struct {
	WorkerErrors             int
	ResponseProcessingErrors int
	SkippedContextOverflow   int
	TotalErrors              int
	CompleteWorkerCounts     bool
}

// HasCompleteWorkerErrorCountsForPhase reports whether all expected workers
// reported error counts for the phase.
func HasCompleteWorkerErrorCountsForPhase(reportedWorkers, expectedWorkers int) bool {
	return expectedWorkers > 0 && reportedWorkers >= expectedWorkers
}

// SplitPhaseErrors separates worker errors (adjusted for skipped context-overflow
// counts) from response-processing errors, gating worker error attribution on
// complete per-phase worker counts.
func SplitPhaseErrors(c PhaseErrorCounts) ErrorSplitAccounting {
	skipped := max(0, c.SkippedContextOverflow)
	respErr := max(0, c.ResponseProcessingErrors)
	if !HasCompleteWorkerErrorCountsForPhase(c.ReportedWorkers, c.ExpectedWorkers) {
		return ErrorSplitAccounting{
			WorkerErrors:             0,
			ResponseProcessingErrors: respErr,
			SkippedContextOverflow:   skipped,
			TotalErrors:              respErr,
			CompleteWorkerCounts:     false,
		}
	}
	workerErr := max(0, c.TotalWorkerErrors-skipped)
	return ErrorSplitAccounting{
		WorkerErrors:             workerErr,
		ResponseProcessingErrors: respErr,
		SkippedContextOverflow:   skipped,
		TotalErrors:              workerErr + respErr,
		CompleteWorkerCounts:     true,
	}
}

// AggregatePhaseErrorSplits computes split accounting per phase and reports
// whether every phase had complete worker counts.
func AggregatePhaseErrorSplits(phases []PhaseErrorCounts) (map[string]ErrorSplitAccounting, bool) {
	out := make(map[string]ErrorSplitAccounting, len(phases))
	allComplete := len(phases) > 0
	for _, p := range phases {
		split := SplitPhaseErrors(p)
		out[p.Phase] = split
		if !split.CompleteWorkerCounts {
			allComplete = false
		}
	}
	return out, allComplete
}
