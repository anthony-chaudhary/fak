package model

import (
	"errors"
	"testing"
)

type stubDFlashHeadRunner struct {
	blockSize int
	highConf  bool
	stepsSeen int
}

func (r *stubDFlashHeadRunner) DenoiseStep(in DFlashHeadStepInput) (DFlashHeadStepOutput, error) {
	r.stepsSeen++
	tokens := make([]uint32, r.blockSize)
	conf := make([]float32, r.blockSize)
	for i := 0; i < r.blockSize; i++ {
		tokens[i] = uint32(100 + i)
		if r.highConf {
			conf[i] = 0.99
		} else {
			// Highest confidence at later positions so top-k selection is exercised.
			conf[i] = float32(i+1) / float32(r.blockSize+1)
		}
	}
	return DFlashHeadStepOutput{
		PredictedTokens: tokens,
		Confidences:     conf,
	}, nil
}

func TestModelOptimizer17_DFlashDiffusionHeadLinearSchedule(t *testing.T) {
	runner := &stubDFlashHeadRunner{blockSize: 4}
	head, err := NewDFlashDiffusionHead(DFlashDiffusionHeadConfig{
		BlockSize:      4,
		DiffusionSteps: 2,
		MaskTokenID:    999,
		TargetLayerIDs: []int{3, 7},
		Schedule:       DFlashScheduleLinear,
		ContextWindow:  16,
	}, runner)
	if err != nil {
		t.Fatalf("NewDFlashDiffusionHead: %v", err)
	}

	if got := head.UnmaskTargetCount(0); got != 2 {
		t.Fatalf("UnmaskTargetCount(0) = %d, want 2", got)
	}
	if got := head.UnmaskTargetCount(1); got != 4 {
		t.Fatalf("UnmaskTargetCount(1) = %d, want 4", got)
	}

	draft, stats, err := head.DraftBlock(10, [][]float32{{1, 2}, {3, 4}})
	if err != nil {
		t.Fatalf("DraftBlock: %v", err)
	}
	if stats.StepsExecuted != 2 || stats.EarlyStopped {
		t.Fatalf("unexpected stats: %+v", stats)
	}
	want := []uint32{100, 101, 102, 103}
	for i := range want {
		if draft[i] != want[i] {
			t.Fatalf("draft[%d] = %d, want %d", i, draft[i], want[i])
		}
	}
	if err := head.Commit(3); err != nil {
		t.Fatalf("Commit: %v", err)
	}
	if head.CommittedLen() != 3 || head.ContextLen() != 3 {
		t.Fatalf("committed=%d context=%d, want 3/3", head.CommittedLen(), head.ContextLen())
	}
}

func TestModelOptimizer17_DFlashConfidenceEarlyStopAndValidation(t *testing.T) {
	runner := &stubDFlashHeadRunner{blockSize: 4, highConf: true}
	head, err := NewDFlashDiffusionHead(DFlashDiffusionHeadConfig{
		BlockSize:           4,
		DiffusionSteps:      4,
		MaskTokenID:         999,
		TargetLayerIDs:      []int{1},
		Schedule:            DFlashScheduleCosine,
		ConfidenceThreshold: 0.9,
		ContextWindow:       8,
	}, runner)
	if err != nil {
		t.Fatalf("NewDFlashDiffusionHead: %v", err)
	}

	_, stats, err := head.DraftBlock(5, [][]float32{{1}})
	if err != nil {
		t.Fatalf("DraftBlock: %v", err)
	}
	if !stats.EarlyStopped || stats.StepsExecuted != 1 {
		t.Fatalf("expected early stop at step 1, got %+v", stats)
	}

	if _, err := NewDFlashDiffusionHead(DFlashDiffusionHeadConfig{
		BlockSize:      4,
		DiffusionSteps: 2,
		TargetLayerIDs: []int{1},
		Schedule:       DFlashScheduleOneStep,
		ContextWindow:  8,
	}, runner); !errors.Is(err, ErrDFlashHeadConfig) {
		t.Fatalf("expected ErrDFlashHeadConfig for one_step with steps=2, got %v", err)
	}
}
