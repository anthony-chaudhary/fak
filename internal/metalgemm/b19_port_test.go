package metalgemm

import (
	"context"
	"errors"
	"testing"
	"time"
)

type stubAllocatorRetirer struct {
	residuals []int64
	calls     int
}

func (s *stubAllocatorRetirer) CacheBytesAfterDrain(_ context.Context) (int64, error) {
	idx := s.calls
	if idx >= len(s.residuals) {
		idx = len(s.residuals) - 1
	}
	s.calls++
	return s.residuals[idx], nil
}

func TestB19PhaseCloseBoundedDrainSettles(t *testing.T) {
	retirer := &stubAllocatorRetirer{
		residuals: []int64{3800 * 1024, 240 * 1024, 0},
	}
	policy := PhaseDrainPolicy{
		MaxDrainWait:         100 * time.Millisecond,
		PollInterval:         time.Millisecond,
		AllowedResidualBytes: 0,
		TimedWindowActive:    false,
	}

	receipt, err := ClosePhaseWithDrain(context.Background(), retirer, policy)
	if err != nil {
		t.Fatalf("ClosePhaseWithDrain failed: %v", err)
	}
	if !receipt.Settled || !receipt.OutsideWindow || receipt.ResidualBytes != 0 || receipt.Attempts != 3 {
		t.Fatalf("unexpected settled receipt: %+v", receipt)
	}
}

func TestB19PhaseCloseFailsClosedOnResidualAndTimedWindow(t *testing.T) {
	retirer := &stubAllocatorRetirer{
		residuals: []int64{240 * 1024},
	}

	// Refuse if called while timed window is active.
	activePolicy := DefaultPhaseDrainPolicy()
	activePolicy.TimedWindowActive = true
	if _, err := ClosePhaseWithDrain(context.Background(), retirer, activePolicy); !errors.Is(err, ErrTimedWindowActive) {
		t.Fatalf("expected ErrTimedWindowActive, got %v", err)
	}

	// Fail closed when residual does not drain within MaxDrainWait.
	tightPolicy := PhaseDrainPolicy{
		MaxDrainWait:         15 * time.Millisecond,
		PollInterval:         3 * time.Millisecond,
		AllowedResidualBytes: 0,
		TimedWindowActive:    false,
	}
	receipt, err := ClosePhaseWithDrain(context.Background(), retirer, tightPolicy)
	var resErr ErrAllocatorResidual
	if !errors.As(err, &resErr) {
		t.Fatalf("expected ErrAllocatorResidual, got %v", err)
	}
	if receipt.Settled || resErr.ResidualBytes != 240*1024 {
		t.Fatalf("unexpected residual failure state: receipt=%+v err=%+v", receipt, resErr)
	}
}
