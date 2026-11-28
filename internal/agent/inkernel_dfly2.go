// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/model"
)

var (
	// ErrDFly2InvalidCapture indicates missing, out-of-bounds, or shape-mismatched
	// target KV or top-k index capture inputs for a DFly2 decode step.
	ErrDFly2InvalidCapture = errors.New("dfly2: invalid target capture")
)

// DFly2TargetCapture holds the read-only target-side state captured for one
// decode step. DFly2 allocates zero standalone draft KV cache; draft layers
// attend directly over the borrowed target KV views at the captured top-k
// positions.
type DFly2TargetCapture struct {
	KVByLayer       map[int]model.DFly2TargetKVView
	TopKByLayer     map[int][]int32
	TargetHiddens   [][]float32
	PrevFinalHidden []float32
	PrevTokenIDs    []int
	CtxDocIDs       []int32
}

// DFly2VerifyFunc verifies a proposed block of draft tokens against the target
// model and returns the target's greedy/sampled tokens at each verified slot
// (length up to len(draftTokens)+1 when including the bonus token).
type DFly2VerifyFunc func(ctx context.Context, draftTokens []int) (targetTokens []int, err error)

// DFly2StepResult records the outcome of one DFly2 drafter step.
type DFly2StepResult struct {
	Bypassed          bool
	Fallback          bool
	FallbackReason    string
	DraftTokens       []int
	TargetTokens      []int
	AcceptedPrefixLen int
	BonusToken        int
	HasBonusToken     bool
	ConfidenceScores  []float32
}

// DFly2AcceptanceStats summarizes DFly2 speculative acceptance and bypass
// counters across decode steps.
type DFly2AcceptanceStats struct {
	Steps             int64
	PrefillBypasses   int64
	Fallbacks         int64
	ProposedTokens    int64
	AcceptedTokens    int64
	AcceptanceRate    float64 // AcceptedTokens / ProposedTokens
	MeanAcceptedDraft float64 // AcceptedTokens / Steps
	Tau               float64 // 1 + MeanAcceptedDraft (mean tokens per verify step)
	MeanExpectedTau   float64 // Mean expected tau (1 + sum survival_i) from confidence scores
	MeanDPACEWeighted float64 // Mean D-PACE weighted acceptance across verified steps
}

// DFly2DrafterRuntime wraps a stateless *model.DFly2Reference and *model.DFly2Config
// for in-kernel speculative decoding with paired target KV/index capture,
// PD-disaggregation prefill bypass, and fail-closed fallback accounting.
// It holds zero standalone draft KV cache state.
type DFly2DrafterRuntime struct {
	mu               sync.Mutex
	cfg              *model.DFly2Config
	ref              *model.DFly2Reference
	causal           bool
	steps            int64
	prefillBypasses  int64
	fallbacks        int64
	proposedTokens   int64
	acceptedTokens   int64
	expectedTauSum   float64
	expectedTauSteps int64
	dpaceWeightedSum float64
}

// NewDFly2DrafterRuntime constructs a DFly2 drafter runtime over cfg and ref.
func NewDFly2DrafterRuntime(cfg *model.DFly2Config, ref *model.DFly2Reference, causal bool) (*DFly2DrafterRuntime, error) {
	if cfg == nil || ref == nil {
		return nil, errors.New("dfly2: config and reference runner required")
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	return &DFly2DrafterRuntime{
		cfg:    cfg,
		ref:    ref,
		causal: causal,
	}, nil
}

// Config returns the bound DFly2 configuration.
func (r *DFly2DrafterRuntime) Config() *model.DFly2Config {
	if r == nil {
		return nil
	}
	return r.cfg
}

// PairedKVLayers returns the deduplicated target layer IDs required by
// TargetKVLayerFor across all draft layers.
func (r *DFly2DrafterRuntime) PairedKVLayers() []int {
	if r == nil || r.cfg == nil {
		return nil
	}
	seen := make(map[int]struct{}, r.cfg.NumHiddenLayers)
	out := make([]int, 0, r.cfg.NumHiddenLayers)
	for i := 0; i < r.cfg.NumHiddenLayers; i++ {
		if layer, ok := r.cfg.TargetKVLayerFor(i); ok {
			if _, dup := seen[layer]; !dup {
				seen[layer] = struct{}{}
				out = append(out, layer)
			}
		}
	}
	return out
}

// PairedIndexLayers returns the deduplicated target indexer layer IDs required
// by TargetIndexLayerFor across all draft layers.
func (r *DFly2DrafterRuntime) PairedIndexLayers() []int {
	if r == nil || r.cfg == nil {
		return nil
	}
	seen := make(map[int]struct{}, r.cfg.NumHiddenLayers)
	out := make([]int, 0, r.cfg.NumHiddenLayers)
	for i := 0; i < r.cfg.NumHiddenLayers; i++ {
		if layer, ok := r.cfg.TargetIndexLayerFor(i); ok {
			if _, dup := seen[layer]; !dup {
				seen[layer] = struct{}{}
				out = append(out, layer)
			}
		}
	}
	return out
}

// BuildTargetContext resolves and validates paired target KV views and top-k
// indices for every draft layer without allocating any standalone draft KV cache.
func (r *DFly2DrafterRuntime) BuildTargetContext(anchorPos int, capture DFly2TargetCapture) (model.DFly2TargetContext, error) {
	if r == nil || r.cfg == nil {
		return model.DFly2TargetContext{}, errors.New("dfly2: runtime not initialized")
	}
	if anchorPos < 0 {
		return model.DFly2TargetContext{}, fmt.Errorf("%w: negative anchorPos %d", ErrDFly2InvalidCapture, anchorPos)
	}
	numLayers := r.cfg.NumHiddenLayers
	targetKVs := make([]model.DFly2TargetKVView, numLayers)
	targetTopK := make([][]int32, numLayers)

	for i := 0; i < numLayers; i++ {
		kvLayer, hasKV := r.cfg.TargetKVLayerFor(i)
		if !hasKV {
			kvLayer = i
		}
		view, ok := capture.KVByLayer[kvLayer]
		if !ok {
			return model.DFly2TargetContext{}, fmt.Errorf("%w: missing target KV view for draft layer %d (target layer %d)", ErrDFly2InvalidCapture, i, kvLayer)
		}
		if err := view.Validate(); err != nil {
			return model.DFly2TargetContext{}, fmt.Errorf("%w: draft layer %d target KV %d: %v", ErrDFly2InvalidCapture, i, kvLayer, err)
		}
		if anchorPos > view.SeqLen {
			return model.DFly2TargetContext{}, fmt.Errorf("%w: anchorPos %d exceeds target KV seqlen %d at draft layer %d", ErrDFly2InvalidCapture, anchorPos, view.SeqLen, i)
		}
		targetKVs[i] = view

		if idxLayer, hasIdx := r.cfg.TargetIndexLayerFor(i); hasIdx {
			topK, ok := capture.TopKByLayer[idxLayer]
			if !ok {
				return model.DFly2TargetContext{}, fmt.Errorf("%w: missing target top-k indices for draft layer %d (target indexer layer %d)", ErrDFly2InvalidCapture, i, idxLayer)
			}
			limit := len(topK)
			if r.cfg.TargetIndexTopK != nil && *r.cfg.TargetIndexTopK > 0 && limit > *r.cfg.TargetIndexTopK {
				limit = *r.cfg.TargetIndexTopK
			}
			for slot := 0; slot < limit; slot++ {
				idx := int(topK[slot])
				if idx < -1 || idx >= view.SeqLen {
					return model.DFly2TargetContext{}, fmt.Errorf("%w: top-k index %d out of bounds [-1,%d) at draft layer %d slot %d", ErrDFly2InvalidCapture, idx, view.SeqLen, i, slot)
				}
			}
			targetTopK[i] = topK
		}
	}

	if len(capture.PrevFinalHidden) > 0 && len(capture.PrevFinalHidden) != r.cfg.HiddenSize {
		return model.DFly2TargetContext{}, fmt.Errorf("%w: prev_final_hidden length %d, want %d", ErrDFly2InvalidCapture, len(capture.PrevFinalHidden), r.cfg.HiddenSize)
	}
	blockSize := r.cfg.EffectiveBlockSize()
	if len(capture.PrevTokenIDs) > 0 && len(capture.PrevTokenIDs) != blockSize {
		return model.DFly2TargetContext{}, fmt.Errorf("%w: prev_token_ids length %d, want %d", ErrDFly2InvalidCapture, len(capture.PrevTokenIDs), blockSize)
	}

	return model.DFly2TargetContext{
		TargetHiddens:   capture.TargetHiddens,
		TargetKVs:       targetKVs,
		TargetTopK:      targetTopK,
		PrevFinalHidden: capture.PrevFinalHidden,
		PrevTokenIDs:    capture.PrevTokenIDs,
		CtxDocIDs:       capture.CtxDocIDs,
	}, nil
}

// Step proposes a draft block of EffectiveBlockSize() tokens and optionally
// verifies it against verify. When isPrefill is true (PD-disaggregation prefill
// phase), the drafter is bypassed cleanly without running ForwardBlock or verify.
// On invalid target capture, index out-of-bounds, or shape mismatch, Step fails
// closed and returns Fallback=true so the caller can fall back to standard decode.
func (r *DFly2DrafterRuntime) Step(
	ctx context.Context,
	isPrefill bool,
	anchorToken int,
	anchorPos int,
	capture DFly2TargetCapture,
	verify DFly2VerifyFunc,
) (DFly2StepResult, error) {
	if r == nil || r.cfg == nil || r.ref == nil {
		return DFly2StepResult{}, errors.New("dfly2: runtime not initialized")
	}
	if ctx == nil {
		return DFly2StepResult{}, errors.New("dfly2: context required")
	}
	if err := ctx.Err(); err != nil {
		return DFly2StepResult{}, err
	}

	if isPrefill {
		r.mu.Lock()
		r.prefillBypasses++
		r.mu.Unlock()
		return DFly2StepResult{Bypassed: true}, nil
	}

	targetCtx, err := r.BuildTargetContext(anchorPos, capture)
	if err != nil {
		return r.recordFallback(err), nil
	}

	out, err := r.ref.ForwardBlock(ctx, anchorToken, anchorPos, targetCtx, r.causal)
	if err != nil {
		if ctx.Err() != nil {
			return DFly2StepResult{}, ctx.Err()
		}
		return r.recordFallback(err), nil
	}

	wantBlock := r.cfg.EffectiveBlockSize()
	if out == nil || len(out.DraftTokens) != wantBlock {
		got := 0
		if out != nil {
			got = len(out.DraftTokens)
		}
		return r.recordFallback(fmt.Errorf("%w: proposed %d tokens, want %d", ErrDFly2InvalidCapture, got, wantBlock)), nil
	}

	draftTokens := slices.Clone(out.DraftTokens)
	conf := slices.Clone(out.ConfidenceScores)
	if verify == nil {
		return DFly2StepResult{
			DraftTokens:      draftTokens,
			ConfidenceScores: conf,
		}, nil
	}

	targetTokens, err := verify(ctx, draftTokens)
	if err != nil {
		return DFly2StepResult{}, err
	}

	accepted := AcceptedPrefixLen(draftTokens, targetTokens)
	dpaceWeighted := DFly2DPACEWeightedAcceptance(accepted, wantBlock, defaultDFly2DPACEGamma)
	var expectedTau float64
	hasExpectedTau := false
	if len(conf) > 0 {
		probs := make([]float64, len(conf))
		for i, c := range conf {
			p := float64(c)
			if p < 0 {
				p = 0
			} else if p > 1 {
				p = 1
			}
			probs[i] = p
		}
		if tau, _, tauErr := DFly2OPDExpectedAcceptLength(probs); tauErr == nil {
			expectedTau = tau
			hasExpectedTau = true
		}
	}

	var bonusToken int
	var hasBonus bool
	if len(targetTokens) > accepted {
		bonusToken = targetTokens[accepted]
		hasBonus = true
	}

	r.mu.Lock()
	r.steps++
	r.proposedTokens += int64(len(draftTokens))
	r.acceptedTokens += int64(accepted)
	r.dpaceWeightedSum += dpaceWeighted
	if hasExpectedTau {
		r.expectedTauSum += expectedTau
		r.expectedTauSteps++
	}
	r.mu.Unlock()

	return DFly2StepResult{
		DraftTokens:       draftTokens,
		TargetTokens:      slices.Clone(targetTokens),
		AcceptedPrefixLen: accepted,
		BonusToken:        bonusToken,
		HasBonusToken:     hasBonus,
		ConfidenceScores:  conf,
	}, nil
}

func (r *DFly2DrafterRuntime) recordFallback(err error) DFly2StepResult {
	r.mu.Lock()
	r.fallbacks++
	r.mu.Unlock()
	return DFly2StepResult{
		Fallback:       true,
		FallbackReason: err.Error(),
	}
}

// AcceptedPrefixLen returns the exact longest matching prefix length between
// draftTokens and targetTokens.
func AcceptedPrefixLen(draftTokens, targetTokens []int) int {
	n := min(len(draftTokens), len(targetTokens))
	accepted := 0
	for i := 0; i < n; i++ {
		if draftTokens[i] != targetTokens[i] {
			break
		}
		accepted++
	}
	return accepted
}

// Stats returns a snapshot of the runtime's speculative acceptance counters.
func (r *DFly2DrafterRuntime) Stats() DFly2AcceptanceStats {
	if r == nil {
		return DFly2AcceptanceStats{}
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	stats := DFly2AcceptanceStats{
		Steps:           r.steps,
		PrefillBypasses: r.prefillBypasses,
		Fallbacks:       r.fallbacks,
		ProposedTokens:  r.proposedTokens,
		AcceptedTokens:  r.acceptedTokens,
	}
	if r.proposedTokens > 0 {
		stats.AcceptanceRate = float64(r.acceptedTokens) / float64(r.proposedTokens)
	}
	if r.steps > 0 {
		stats.MeanAcceptedDraft = float64(r.acceptedTokens) / float64(r.steps)
		stats.Tau = 1.0 + stats.MeanAcceptedDraft
		stats.MeanDPACEWeighted = r.dpaceWeightedSum / float64(r.steps)
	}
	if r.expectedTauSteps > 0 {
		stats.MeanExpectedTau = r.expectedTauSum / float64(r.expectedTauSteps)
	}
	return stats
}
