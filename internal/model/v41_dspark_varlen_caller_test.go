package model

import (
	"errors"
	"testing"
)

// fak-test:runtime fast est=1ms
func TestSessionV41DSparkVarlenE2E(t *testing.T) {
	t.Parallel()

	sess := &Session{}
	if _, err := sess.scheduleDSparkVarlen(nil); !errors.Is(err, ErrV41DSparkVarlenNoProfile) {
		t.Fatalf("scheduleDSparkVarlen(unattached) = %v, want ErrV41DSparkVarlenNoProfile", err)
	}

	curve := []V41DSparkPerfPoint{
		{GraphSize: 4, BaselineMS: 100},
		{GraphSize: 8, BaselineMS: 200},
	}
	policy, err := NewV41DSparkVarlenPolicy(curve)
	if err != nil {
		t.Fatalf("NewV41DSparkVarlenPolicy: %v", err)
	}
	for i := 0; i < 10; i++ {
		if err := policy.UpdateRuntime(2, 4, 102.0, 1.5); err != nil {
			t.Fatalf("UpdateRuntime(4): %v", err)
		}
		if err := policy.UpdateRuntime(2, 8, 204.0, 1.5); err != nil {
			t.Fatalf("UpdateRuntime(8): %v", err)
		}
	}

	sess.setDSparkVarlen(policy)
	if sess.dsparkVarlenScheduler() != policy {
		t.Fatalf("dsparkVarlenScheduler() = %p, want %p", sess.dsparkVarlenScheduler(), policy)
	}

	reqs := []V41DSparkVarlenRequest{
		{
			DraftCount:      3,
			HasDraftInfo:    true,
			ScheduleCnt:     2,
			ProcessCnt:      2,
			AcceptRates:     []float64{0.95, 0.90, 0.85},
			PrevAcceptRates: []float64{0.90, 0.85, 0.80},
		},
		{
			DraftCount:      3,
			HasDraftInfo:    true,
			ScheduleCnt:     2,
			ProcessCnt:      2,
			AcceptRates:     []float64{0.20, 0.10, 0.05},
			PrevAcceptRates: []float64{0.20, 0.10, 0.05},
		},
	}
	seqlens, err := sess.scheduleDSparkVarlen(reqs)
	if err != nil {
		t.Fatalf("scheduleDSparkVarlen: %v", err)
	}
	if len(seqlens) != 2 {
		t.Fatalf("len(seqlens) = %d, want 2", len(seqlens))
	}
	if seqlens[0] <= seqlens[1] {
		t.Fatalf("seqlens = %v, want high-confidence req[0] > low-confidence req[1]", seqlens)
	}
}
