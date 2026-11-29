package ggufload

import "testing"

func TestGGMLRecheckWave2PlanGraphEncodeSplit(t *testing.T) {
	t.Parallel()
	if got := PlanGraphEncodeSplit(0, 4, false); got != (EncodeSplitPlan{}) {
		t.Fatalf("empty graph got %+v", got)
	}

	// Small graph (<= 64 nodes) runs entirely on main thread.
	got := PlanGraphEncodeSplit(40, 4, false)
	if got.MainNodes != 40 || got.WorkerNodes != 0 || got.PreEnqueuedCount != 4 || got.SequentialCommits != 0 {
		t.Fatalf("small graph got %+v", got)
	}

	// Large graph with abort callback caps pre-enqueued buffers at 2.
	got = PlanGraphEncodeSplit(1000, 6, true)
	if got.MainNodes != 100 || got.WorkerNodes != 900 || got.PreEnqueuedCount != 2 || got.SequentialCommits != 4 {
		t.Fatalf("large graph with abort got %+v", got)
	}
}
