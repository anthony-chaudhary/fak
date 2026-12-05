// fak-test:runtime fast est=1s lane=default
package model

import (
	"context"
	"testing"
)

func TestQwen38MTPDraftVerifierImplementsDraftVerifier(t *testing.T) {
	var _ DraftVerifier = (*Qwen38MTPDraftVerifier)(nil)

	if _, err := NewQwen38MTPDraftVerifier(nil, nil); err == nil {
		t.Fatal("expected error for nil session")
	}

	var nilVerifier *Qwen38MTPDraftVerifier
	if _, err := nilVerifier.Verify(context.Background(), nil, DraftProposal{Tokens: []int{1}}); err == nil {
		t.Fatal("expected error for nil verifier")
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	v := &Qwen38MTPDraftVerifier{}
	if _, err := v.Verify(ctx, nil, DraftProposal{Tokens: []int{1}}); err == nil {
		t.Fatal("expected error for canceled context")
	}
}
