package perfledger

import "testing"

func TestWorkerVsProcessingErrorSplitComplete(t *testing.T) {
	got := SplitPhaseErrors(PhaseErrorCounts{
		Phase:                    "profiling",
		TotalWorkerErrors:        10,
		SkippedContextOverflow:   3,
		ResponseProcessingErrors: 4,
		ReportedWorkers:          8,
		ExpectedWorkers:          8,
	})
	if !got.CompleteWorkerCounts {
		t.Fatalf("expected CompleteWorkerCounts=true")
	}
	if got.WorkerErrors != 7 {
		t.Fatalf("WorkerErrors = %d, want 7", got.WorkerErrors)
	}
	if got.ResponseProcessingErrors != 4 {
		t.Fatalf("ResponseProcessingErrors = %d, want 4", got.ResponseProcessingErrors)
	}
	if got.TotalErrors != 11 {
		t.Fatalf("TotalErrors = %d, want 11", got.TotalErrors)
	}
}

func TestWorkerVsProcessingErrorSplitClampAndIncomplete(t *testing.T) {
	clamped := SplitPhaseErrors(PhaseErrorCounts{
		Phase:                    "profiling",
		TotalWorkerErrors:        2,
		SkippedContextOverflow:   5,
		ResponseProcessingErrors: 1,
		ReportedWorkers:          4,
		ExpectedWorkers:          4,
	})
	if clamped.WorkerErrors != 0 || clamped.TotalErrors != 1 {
		t.Fatalf("unexpected clamped result: %+v", clamped)
	}

	incomplete := SplitPhaseErrors(PhaseErrorCounts{
		Phase:                    "warmup",
		TotalWorkerErrors:        9,
		SkippedContextOverflow:   2,
		ResponseProcessingErrors: 3,
		ReportedWorkers:          3,
		ExpectedWorkers:          4,
	})
	if incomplete.CompleteWorkerCounts {
		t.Fatalf("expected CompleteWorkerCounts=false when reported < expected")
	}
	if incomplete.WorkerErrors != 0 || incomplete.TotalErrors != 3 {
		t.Fatalf("unexpected incomplete result: %+v", incomplete)
	}
}

func TestWorkerVsProcessingErrorSplitAggregate(t *testing.T) {
	byPhase, allComplete := AggregatePhaseErrorSplits([]PhaseErrorCounts{
		{Phase: "warmup", TotalWorkerErrors: 2, SkippedContextOverflow: 1, ResponseProcessingErrors: 0, ReportedWorkers: 2, ExpectedWorkers: 2},
		{Phase: "profiling", TotalWorkerErrors: 5, SkippedContextOverflow: 0, ResponseProcessingErrors: 2, ReportedWorkers: 1, ExpectedWorkers: 2},
	})
	if allComplete {
		t.Fatalf("expected allComplete=false")
	}
	if byPhase["warmup"].WorkerErrors != 1 || !byPhase["warmup"].CompleteWorkerCounts {
		t.Fatalf("unexpected warmup split: %+v", byPhase["warmup"])
	}
	if byPhase["profiling"].CompleteWorkerCounts || byPhase["profiling"].TotalErrors != 2 {
		t.Fatalf("unexpected profiling split: %+v", byPhase["profiling"])
	}
}
