package model

import (
	"errors"
	"testing"
)

type stubEagle3Runner struct {
	hiddenSize int
	vocabSize  int
	stepsSeen  []Eagle3StepInput
}

func (r *stubEagle3Runner) Step(in Eagle3StepInput) (Eagle3StepOutput, error) {
	r.stepsSeen = append(r.stepsSeen, in)
	nextHidden := make([]float32, r.hiddenSize)
	for i := range nextHidden {
		nextHidden[i] = float32(in.StepIndex + 1)
	}
	logits := make([]float32, r.vocabSize)
	// Deterministically pick index (in.StepIndex + 1) % r.vocabSize.
	pick := (in.StepIndex + 1) % r.vocabSize
	logits[pick] = 10.0
	return Eagle3StepOutput{
		NextHidden: nextHidden,
		Logits:     logits,
	}, nil
}

func TestModelOptimizer16_Eagle3OnlineDrafterProposeAndCommit(t *testing.T) {
	runner := &stubEagle3Runner{hiddenSize: 4, vocabSize: 3}
	drafter, err := NewEagle3OnlineDrafter(Eagle3DrafterConfig{
		DraftSteps:     3,
		HiddenSize:     4,
		AuxLayerIDs:    []int{2, 10, 20},
		VocabSize:      8,
		DraftVocabSize: 3,
		DraftToTarget:  []int{5, 6, 7},
		ContextWindow:  16,
	}, runner)
	if err != nil {
		t.Fatalf("NewEagle3OnlineDrafter: %v", err)
	}

	aux := [][]float32{
		{1, 1, 1, 1},
		{2, 2, 2, 2},
		{3, 3, 3, 3},
	}
	draft, err := drafter.ProposeRound(42, aux)
	if err != nil {
		t.Fatalf("ProposeRound: %v", err)
	}
	// Step 0 picks draft 1 -> target 6; step 1 picks draft 2 -> target 7; step 2 picks draft 0 -> target 5.
	want := []uint32{6, 7, 5}
	for i := range want {
		if draft[i] != want[i] {
			t.Fatalf("draft[%d] = %d, want %d", i, draft[i], want[i])
		}
	}
	if len(runner.stepsSeen) != 3 {
		t.Fatalf("stepsSeen = %d, want 3", len(runner.stepsSeen))
	}
	if runner.stepsSeen[0].TokenID != 42 || len(runner.stepsSeen[0].AuxTaps) != 3 {
		t.Fatalf("unexpected step 0 input: %+v", runner.stepsSeen[0])
	}
	if runner.stepsSeen[1].TokenID != 6 || len(runner.stepsSeen[1].AuxTaps) != 0 || len(runner.stepsSeen[1].PrevHidden) != 4 {
		t.Fatalf("unexpected step 1 input: %+v", runner.stepsSeen[1])
	}

	if err := drafter.Commit(2); err != nil {
		t.Fatalf("Commit: %v", err)
	}
	if drafter.CommittedLen() != 2 || drafter.ContextLen() != 2 {
		t.Fatalf("committed=%d context=%d, want 2/2", drafter.CommittedLen(), drafter.ContextLen())
	}
	if len(drafter.LastDraft()) != 0 {
		t.Fatalf("expected LastDraft cleared after Commit, got %v", drafter.LastDraft())
	}
}

func TestModelOptimizer16_Eagle3ValidationAndErrors(t *testing.T) {
	runner := &stubEagle3Runner{hiddenSize: 4, vocabSize: 5}
	if _, err := NewEagle3OnlineDrafter(Eagle3DrafterConfig{
		DraftSteps:    2,
		HiddenSize:    4,
		AuxLayerIDs:   []int{1, 1},
		VocabSize:     5,
		ContextWindow: 8,
	}, runner); !errors.Is(err, ErrEagle3Config) {
		t.Fatalf("expected ErrEagle3Config on duplicate aux layer, got %v", err)
	}

	drafter, err := NewEagle3OnlineDrafter(Eagle3DrafterConfig{
		DraftSteps:    2,
		HiddenSize:    4,
		AuxLayerIDs:   []int{0, 4},
		VocabSize:     5,
		ContextWindow: 8,
	}, runner)
	if err != nil {
		t.Fatalf("NewEagle3OnlineDrafter: %v", err)
	}

	if _, err := drafter.ProposeRound(1, [][]float32{{1, 2, 3, 4}}); !errors.Is(err, ErrEagle3AuxTapMismatch) {
		t.Fatalf("expected ErrEagle3AuxTapMismatch, got %v", err)
	}
	if err := drafter.Commit(-1); !errors.Is(err, ErrEagle3CommitInvalid) {
		t.Fatalf("expected ErrEagle3CommitInvalid, got %v", err)
	}
}
