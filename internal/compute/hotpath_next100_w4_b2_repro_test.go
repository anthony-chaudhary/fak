package compute

import (
	"math"
	"sync/atomic"
	"testing"
)

func TestHotPathNext100Bug35_NUMADecodePoolPanicDeadlock(t *testing.T) {
	sched := ScheduleDecodeNUMA([]NUMANodeTopology{
		{NodeID: 0, CPUs: []int{0}},
		{NodeID: 1, CPUs: []int{1}},
	}, 2)
	if !sched.Eligible {
		t.Fatalf("unexpected ineligible schedule: %s", sched.Reason)
	}
	pool, err := NewNUMADecodePool(sched)
	if err != nil {
		t.Fatalf("NewNUMADecodePool: %v", err)
	}
	defer func() {
		if closeErr := pool.Close(); closeErr != nil {
			t.Errorf("Close: %v", closeErr)
		}
	}()

	_ = pool.Dispatch(8, func(nodeID, lo, hi int) {
		panic("boom")
	})

	var ran atomic.Int64
	if err := pool.Dispatch(2, func(nodeID, lo, hi int) {
		ran.Add(int64(hi - lo))
	}); err != nil {
		t.Fatalf("subsequent Dispatch: %v", err)
	}
	if ran.Load() != 2 {
		t.Fatalf("subsequent Dispatch ran %d rows, want 2", ran.Load())
	}
}

func TestHotPathNext100Bug36_DeepSelectSignedZeroParity(t *testing.T) {
	items := []Candidate{
		{Value: math.Copysign(0, -1), Position: 0},
		{Value: 0.0, Position: 1},
	}
	ref := append([]Candidate(nil), items...)
	sortCandidates(ref)

	got := DeepSelectTopk(items, 1, 1, 0)
	if len(got) != 1 {
		t.Fatalf("len(got) = %d, want 1", len(got))
	}
	if got[0].Position != ref[0].Position {
		t.Fatalf("DeepSelectTopk selected position %d, want %d", got[0].Position, ref[0].Position)
	}
}

func TestHotPathNext100Bug37_DSASparseAttendZeroSel(t *testing.T) {
	q := make([]float32, 2*4)
	out := dsaSparseAttendHost(q, nil, nil, 0, 2, 4, 4, 0.5)
	if len(out) != len(q) {
		t.Fatalf("len(out) = %d, want 8", len(out))
	}
	for i, v := range out {
		if v != 0 {
			t.Fatalf("out[%d] = %v, want 0", i, v)
		}
	}
}
