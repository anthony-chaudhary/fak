package model

import (
	"context"
	"testing"
)

func TestHotPathNext100Bug20_StaleLastLogitsAfterEvict(t *testing.T) {
	ctx := context.Background()
	cfg := cfgV(48, 2, 4, 2, 16, 96)
	m := NewSynthetic(cfg)
	session := m.NewSession()
	verifier := NewSessionDraftVerifier(session)

	if _, err := verifier.Verify(ctx, []int{1, 2, 3, 4}, DraftProposal{}); err != nil {
		t.Fatalf("first verify error: %v", err)
	}
	if session.Cache.Len() != 4 {
		t.Fatalf("expected cache len 4, got %d", session.Cache.Len())
	}

	ref := m.NewSession()
	refLogits := ref.Prefill([]int{1, 2})
	correctArgmax := argmaxF32(refLogits)

	res, err := verifier.Verify(ctx, []int{1, 2}, NewLinearProposal([]int{correctArgmax}, nil))
	if err != nil {
		t.Fatalf("second verify error: %v", err)
	}
	if res.NumAccepted != 1 {
		t.Fatalf("expected 1 accepted token, got %d", res.NumAccepted)
	}
}
