package model

import (
	"errors"
	"slices"
	"testing"
)

type stubDFlash2SharedHead struct {
	embedCalls   int
	projectCalls int
}

func (s *stubDFlash2SharedHead) EmbedTokens(tokens []uint32) [][]float32 {
	s.embedCalls++
	out := make([][]float32, len(tokens))
	for i, tok := range tokens {
		out[i] = []float32{float32(tok), float32(i)}
	}
	return out
}

func (s *stubDFlash2SharedHead) ProjectLogits(hidden []float32) []float32 {
	s.projectCalls++
	// Return 4-vocab logits peaking at token index int(hidden[0]) % 4.
	logits := []float32{-1, -1, -1, -1}
	idx := int(hidden[0]) % 4
	if idx < 0 {
		idx = 0
	}
	logits[idx] = 10.0
	return logits
}

type stubDFlash2Runner struct {
	forwardCalls int
	lastInput    DFlash2BlockForwardInput
	depth        int
}

func (r *stubDFlash2Runner) ForwardBlock(in DFlash2BlockForwardInput) (DFlash2BlockForwardOutput, error) {
	r.forwardCalls++
	r.lastInput = in
	hidden := make([][]float32, r.depth)
	for i := 0; i < r.depth; i++ {
		// Derive draft token from anchor (BlockEmbeddings[0][0]) + step + tap sum.
		tapBias := float32(0)
		if len(in.ConcatTaps) > 0 {
			tapBias = in.ConcatTaps[0]
		}
		hidden[i] = []float32{in.BlockEmbeddings[0][0] + float32(i+1) + tapBias}
	}
	return DFlash2BlockForwardOutput{DraftHidden: hidden}, nil
}

func TestDFlash2BlockDrafter_OneForwardSharedHeadNoRollback(t *testing.T) {
	head := &stubDFlash2SharedHead{}
	runner := &stubDFlash2Runner{depth: 3}
	drafter, err := NewDFlash2BlockDrafter(DFlash2BlockDrafterConfig{
		Depth:          3,
		MaskTokenID:    99,
		TargetLayerIDs: []int{5, 19},
		ContextWindow:  4,
	}, head, runner)
	if err != nil {
		t.Fatalf("NewDFlash2BlockDrafter: %v", err)
	}

	// Round 1: propose 3 tokens from anchor=1, contextKVLen starts at 0.
	taps := [][]float32{{0.0, 1.0}, {2.0}}
	draft, err := drafter.Propose(1, taps)
	if err != nil {
		t.Fatalf("Propose 1: %v", err)
	}
	if runner.forwardCalls != 1 || head.embedCalls != 1 || head.projectCalls != 3 {
		t.Fatalf("call counts = (fwd=%d, emb=%d, proj=%d), want (1, 1, 3)", runner.forwardCalls, head.embedCalls, head.projectCalls)
	}
	if !slices.Equal(runner.lastInput.ConcatTaps, []float32{0.0, 1.0, 2.0}) {
		t.Fatalf("ConcatTaps = %v, want [0 1 2]", runner.lastInput.ConcatTaps)
	}
	wantDraft := []uint32{2, 3, 0}
	if !slices.Equal(draft, wantDraft) {
		t.Fatalf("draft = %v, want %v", draft, wantDraft)
	}
	// Block K/V is ephemeral: Propose must NOT advance contextKVLen.
	if drafter.ContextKVLen() != 0 {
		t.Fatalf("ContextKVLen after Propose = %d, want 0", drafter.ContextKVLen())
	}

	// Partial acceptance (2 of 3 accepted): Commit absorbs only 2, no rollback needed.
	if err := drafter.Commit(2); err != nil {
		t.Fatalf("Commit(2): %v", err)
	}
	if drafter.ContextKVLen() != 2 || drafter.CommittedLen() != 2 {
		t.Fatalf("after Commit(2): kv=%d committed=%d, want (2, 2)", drafter.ContextKVLen(), drafter.CommittedLen())
	}

	// Commit 4 more: contextKVLen trims to ContextWindow=4 while CommittedLen=6.
	if err := drafter.Commit(4); err != nil {
		t.Fatalf("Commit(4): %v", err)
	}
	if drafter.ContextKVLen() != 4 || drafter.CommittedLen() != 6 {
		t.Fatalf("after Commit(4): kv=%d committed=%d, want (4, 6)", drafter.ContextKVLen(), drafter.CommittedLen())
	}
}

func TestDFlash2BlockDrafter_Validation(t *testing.T) {
	head := &stubDFlash2SharedHead{}
	runner := &stubDFlash2Runner{depth: 2}
	if _, err := NewDFlash2BlockDrafter(DFlash2BlockDrafterConfig{Depth: 0, ContextWindow: 4, TargetLayerIDs: []int{1}}, head, runner); !errors.Is(err, ErrDFlash2DrafterConfig) {
		t.Fatalf("expected ErrDFlash2DrafterConfig, got %v", err)
	}
	drafter, _ := NewDFlash2BlockDrafter(DFlash2BlockDrafterConfig{
		Depth:          2,
		MaskTokenID:    99,
		TargetLayerIDs: []int{5, 19},
		ContextWindow:  8,
	}, head, runner)
	if _, err := drafter.Propose(1, [][]float32{{1.0}}); !errors.Is(err, ErrDFlash2DrafterTapMismatch) {
		t.Fatalf("expected ErrDFlash2DrafterTapMismatch, got %v", err)
	}
	if err := drafter.Commit(-1); !errors.Is(err, ErrDFlash2DrafterCommitInvalid) {
		t.Fatalf("expected ErrDFlash2DrafterCommitInvalid, got %v", err)
	}
}
