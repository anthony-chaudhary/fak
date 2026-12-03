package gateway

import (
	"reflect"
	"testing"
)

func TestAIPerf20261127_7InferCrossStreamPredecessorsAndBarrier(t *testing.T) {
	events := []TraceEventSpan{
		{ID: "a1", StreamID: "stream-a", StartNS: 0, EndNS: 100},
		{ID: "a2", StreamID: "stream-a", StartNS: 110, EndNS: 200},
		{ID: "b1", StreamID: "stream-b", StartNS: 50, EndNS: 150},
		{ID: "c1", StreamID: "stream-c", StartNS: 220, EndNS: 300},
	}

	deps := InferCrossStreamPredecessors(events)
	if len(deps["a1"]) != 0 {
		t.Fatalf("expected a1 to have no cross-stream predecessors, got %v", deps["a1"])
	}
	// b1 starts at 50, before a1 ends (100), so no cross-stream predecessor.
	if len(deps["b1"]) != 0 {
		t.Fatalf("expected b1 to have no cross-stream predecessors, got %v", deps["b1"])
	}
	// a2 starts at 110, after a1 (same stream) and before b1 ends (150), so no cross-stream predecessor.
	if len(deps["a2"]) != 0 {
		t.Fatalf("expected a2 to have no cross-stream predecessors, got %v", deps["a2"])
	}
	// c1 starts at 220: latest on stream-a is a2 (200), latest on stream-b is b1 (150).
	wantC1 := []string{"a2", "b1"}
	if !reflect.DeepEqual(deps["c1"], wantC1) {
		t.Fatalf("expected c1 predecessors %v, got %v", wantC1, deps["c1"])
	}

	coord := NewReplayBarrierCoordinator(deps)
	if !coord.IsReady("a1") || !coord.IsReady("b1") || !coord.IsReady("a2") {
		t.Fatalf("expected root events to be ready")
	}
	if coord.IsReady("c1") {
		t.Fatalf("expected c1 to be blocked before a2 and b1 complete")
	}

	if unblocked := coord.MarkCompleted("a1"); len(unblocked) != 0 {
		t.Fatalf("expected no unblocked events after a1, got %v", unblocked)
	}
	if unblocked := coord.MarkCompleted("a2"); len(unblocked) != 0 {
		t.Fatalf("expected c1 still blocked after only a2, got %v", unblocked)
	}
	if unblocked := coord.MarkCompleted("b1"); !reflect.DeepEqual(unblocked, []string{"c1"}) {
		t.Fatalf("expected c1 unblocked after b1, got %v", unblocked)
	}
	if coord.AllCompleted() {
		t.Fatalf("expected AllCompleted false before c1 completes")
	}
	coord.MarkCompleted("c1")
	if !coord.AllCompleted() {
		t.Fatalf("expected AllCompleted true after c1 completes")
	}
}
