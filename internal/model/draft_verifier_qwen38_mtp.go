package model

import (
	"context"
	"errors"
)

type Qwen38MTPDraftVerifier struct {
	Inner          *Qwen38BatchedVerifier
	BoundaryLogits []float32
	LastReceipt    *Qwen38MTPBatchedReceipt
}

var _ DraftVerifier = (*Qwen38MTPDraftVerifier)(nil)

func NewQwen38MTPDraftVerifier(target *Session, boundaryLogits []float32) (*Qwen38MTPDraftVerifier, error) {
	inner, err := NewQwen38BatchedVerifier(target)
	if err != nil {
		return nil, err
	}
	return &Qwen38MTPDraftVerifier{
		Inner:          inner,
		BoundaryLogits: append([]float32(nil), boundaryLogits...),
	}, nil
}

func (v *Qwen38MTPDraftVerifier) Verify(ctx context.Context, _ []int, proposal DraftProposal) (VerificationResult, error) {
	if err := ctx.Err(); err != nil {
		return VerificationResult{}, err
	}
	if v == nil || v.Inner == nil {
		return VerificationResult{}, errors.New("model: nil qwen38 mtp draft verifier")
	}
	rec, err := v.Inner.VerifyBlock(proposal.Tokens, v.BoundaryLogits)
	if err != nil {
		return VerificationResult{}, err
	}
	v.LastReceipt = rec
	v.BoundaryLogits = append([]float32(nil), rec.AcceptedLogits...)
	correction := rec.BonusToken
	if correction < 0 && len(rec.AcceptedLogits) > 0 {
		correction = argmaxF32(rec.AcceptedLogits)
	}
	return VerificationResult{
		AcceptedTokens:     append([]int(nil), rec.AcceptedTokens...),
		CorrectionToken:    correction,
		NumAccepted:        rec.AcceptedCount,
		RollbackKVCount:    rec.RejectedCount,
		LastAcceptedLogits: append([]float32(nil), rec.AcceptedLogits...),
	}, nil
}
