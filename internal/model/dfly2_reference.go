// SPDX-License-Identifier: Apache-2.0
// DFly2 draft block forward pass with shared target KV and top-k indices.

package model

import (
	"context"
	"errors"
	"fmt"
	"math"
)

// DFly2LayerWeights holds the weights for one DFly2 draft transformer layer.
// When KV Share is active, draft layers reuse the target's KV cache directly
// for context tokens and only project ephemeral K/V for the current block.
type DFly2LayerWeights struct {
	InputNorm    []float32 // [HiddenSize]
	QProj        []float32 // [Heads*HeadDim, HiddenSize]
	QNorm        []float32 // optional [HeadDim]
	KProj        []float32 // [KVHeads*HeadDim, HiddenSize]
	KNorm        []float32 // optional [HeadDim]
	VProj        []float32 // [KVHeads*HeadDim, HiddenSize]
	OProj        []float32 // [HiddenSize, Heads*HeadDim]
	Sink         []float32 // optional [Heads]
	PostAttnNorm []float32 // [HiddenSize]
	GateProj     []float32 // [IntermediateSize, HiddenSize]
	UpProj       []float32 // [IntermediateSize, HiddenSize]
	DownProj     []float32 // [HiddenSize, IntermediateSize]
	DSV41        *DFly2DSV41AttentionWeights
	GLM53        *DFly2GLM53AttentionWeights
	Hy4          *DFly2Hy4AttentionWeights
	MHCAttn      *DFly2MHCWeights
	MHCMLP       *DFly2MHCWeights
}

// DFly2MTPFusionWeights holds the target MTP input-fusion projection and
// per-channel gates (slot0 / slot1 / broadcast).
type DFly2MTPFusionWeights struct {
	Mode     string    // "slot0", "slot1", or "broadcast"
	ENorm    []float32 // [HiddenSize]
	HNorm    []float32 // [HiddenSize]
	EHProj   []float32 // [HiddenSize, 2*HiddenSize]
	Gate     []float32 // [HiddenSize]
	MaskGate []float32 // [HiddenSize] when Mode == "broadcast"
}

// DFly2HiddenCorrectionWeights holds the TreeFlash pre-LM-head correction MLP.
type DFly2HiddenCorrectionWeights struct {
	IntermediateSize int
	HiddenNorm       []float32 // [HiddenSize]
	EmbedNorm        []float32 // [HiddenSize]
	GateProj         []float32 // [IntermediateSize, 2*HiddenSize]
	UpProj           []float32 // [IntermediateSize, 2*HiddenSize]
	DownProj         []float32 // [HiddenSize, IntermediateSize]
}

// DFly2ConfidenceHeadWeights holds the per-position acceptance-rate predictor.
type DFly2ConfidenceHeadWeights struct {
	Weight []float32 // [HiddenSize]
	Bias   float32
}

// DFly2Weights holds all draft model weights and borrowed target embedding /
// LM-head tables. ContextProj and ContextNorm are nil when KV Share is active.
type DFly2Weights struct {
	EmbedTokens         []float32 // [VocabSize, HiddenSize] (borrowed from target)
	LMHead              []float32 // [VocabSize, HiddenSize] (borrowed from target)
	ContextProj         []float32 // optional [HiddenSize, NumTargetLayers*TargetHiddenSize]
	ContextNorm         []float32 // optional [HiddenSize]
	MTPFusion           *DFly2MTPFusionWeights
	Layers              []DFly2LayerWeights
	FinalNorm           []float32 // [HiddenSize]
	HiddenCorrection    *DFly2HiddenCorrectionWeights
	AttentiveCorrection *DFly2AttentiveCorrectionWeights
	ConfidenceHead      *DFly2ConfidenceHeadWeights
}

// DFly2TargetContext carries the target-side inputs for one draft block pass.
// TargetKVs is borrowed read-only from the target KV cache (zero draft KV
// allocation). TargetTopK supplies the target indexer's top-k positions per
// draft layer (or a single shared list when len(TargetTopK) == 1).
type DFly2TargetContext struct {
	TargetHiddens           [][]float32         // optional [NumTargetLayers][CtxLen*TargetHiddenSize]
	ContextHiddens          [][]float32         // optional [NumHiddenLayers][CtxLen*HiddenSize]
	TargetKVs               []DFly2TargetKVView // [NumHiddenLayers] or [1] shared
	TargetTopK              [][]int32           // [NumHiddenLayers][K] or [1][K] shared
	AttentiveCorrectionKV   *DFly2TargetKVView  // optional latent KV view for AttentiveCorrection
	AttentiveCorrectionTopK []int32             // optional top-k positions for AttentiveCorrection
	PrevFinalHidden         []float32           // optional [HiddenSize] for MTPFusion
	PrevTokenIDs            []int               // optional [BlockSize] for HiddenCorrection / AttentiveCorrection
	PrevStreams             []float32           // optional [BlockSize, HCMult, HiddenSize] for mHC
	CtxDocIDs               []int32             // optional [CtxLen]
}

// DFly2BlockOutput holds the outputs of one DFly2 draft block forward pass.
type DFly2BlockOutput struct {
	HiddenStates     []float32 // [BlockSize, HiddenSize]
	Logits           []float32 // [BlockSize, VocabSize]
	DraftTokens      []int     // [BlockSize] greedy argmax tokens
	ConfidenceScores []float32 // optional [BlockSize] acceptance logits
}

// DFly2Reference executes the DFly2 draft block forward pass with zero
// standalone draft KV cache. All state is passed per block; nothing is cached
// across proposals.
type DFly2Reference struct {
	cfg     *DFly2Config
	weights *DFly2Weights
}

// NewDFly2Reference validates cfg and weights and returns a stateless DFly2
// reference runner.
func NewDFly2Reference(cfg *DFly2Config, weights *DFly2Weights) (*DFly2Reference, error) {
	if cfg == nil || weights == nil {
		return nil, errors.New("dfly2: config and weights required")
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if len(weights.Layers) != cfg.NumHiddenLayers {
		return nil, fmt.Errorf("dfly2: layer weights count %d, want %d", len(weights.Layers), cfg.NumHiddenLayers)
	}
	if len(weights.EmbedTokens) != cfg.VocabSize*cfg.HiddenSize {
		return nil, fmt.Errorf("dfly2: embed_tokens length %d, want %d", len(weights.EmbedTokens), cfg.VocabSize*cfg.HiddenSize)
	}
	if len(weights.LMHead) != cfg.VocabSize*cfg.HiddenSize {
		return nil, fmt.Errorf("dfly2: lm_head length %d, want %d", len(weights.LMHead), cfg.VocabSize*cfg.HiddenSize)
	}
	if len(weights.FinalNorm) != cfg.HiddenSize {
		return nil, fmt.Errorf("dfly2: final_norm length %d, want %d", len(weights.FinalNorm), cfg.HiddenSize)
	}
	return &DFly2Reference{cfg: cfg, weights: weights}, nil
}

func dfly2Linear(x, w []float32, rows, in, out int) ([]float32, error) {
	if len(x) != rows*in {
		return nil, fmt.Errorf("dfly2: linear input length %d, want %d", len(x), rows*in)
	}
	if len(w) != out*in {
		return nil, fmt.Errorf("dfly2: linear weight length %d, want %d", len(w), out*in)
	}
	y := make([]float32, rows*out)
	for r := 0; r < rows; r++ {
		xRow := x[r*in : (r+1)*in]
		for o := 0; o < out; o++ {
			wRow := w[o*in : (o+1)*in]
			var sum float32
			for k := 0; k < in; k++ {
				sum += float32(xRow[k] * wRow[k])
			}
			y[r*out+o] = sum
		}
	}
	return y, nil
}

func dfly2RMSNorm(x, weight []float32, rows, width int, eps float32) ([]float32, error) {
	if len(x) != rows*width {
		return nil, fmt.Errorf("dfly2: norm input length %d, want %d", len(x), rows*width)
	}
	if len(weight) != width {
		return nil, fmt.Errorf("dfly2: norm weight length %d, want %d", len(weight), width)
	}
	y := make([]float32, len(x))
	for r := 0; r < rows; r++ {
		lo := r * width
		rmsnormInto(y[lo:lo+width], x[lo:lo+width], weight, eps)
	}
	return y, nil
}

func dfly2RoPE(x []float32, rows, heads, dim, firstPos int, theta float64) {
	if theta <= 0 || dim < 2 {
		return
	}
	stride, half := heads*dim, dim/2
	for r := 0; r < rows; r++ {
		pos := float64(firstPos + r)
		for h := 0; h < heads; h++ {
			base := r*stride + h*dim
			for j := 0; j < half; j++ {
				angle := pos / math.Pow(theta, float64(2*j)/float64(dim))
				c, s := float32(math.Cos(angle)), float32(math.Sin(angle))
				u, v := x[base+j], x[base+j+half]
				x[base+j] = u*c - v*s
				x[base+j+half] = u*s + v*c
			}
		}
	}
}

// FuseContextHidden projects and normalizes concatenated target layer hidden
// states when KV Share is not active.
func (r *DFly2Reference) FuseContextHidden(targetHiddens [][]float32) ([]float32, error) {
	if r.weights.ContextProj == nil || r.weights.ContextNorm == nil {
		return nil, errors.New("dfly2: context_proj/context_norm not configured (KV share active)")
	}
	if len(targetHiddens) != r.cfg.NumTargetLayers {
		return nil, fmt.Errorf("dfly2: target hidden count %d, want %d", len(targetHiddens), r.cfg.NumTargetLayers)
	}
	tDim := r.cfg.TargetHiddenSize
	if tDim <= 0 {
		tDim = r.cfg.HiddenSize
	}
	if len(targetHiddens) == 0 || len(targetHiddens[0])%tDim != 0 {
		return nil, errors.New("dfly2: invalid target hidden shape")
	}
	seqLen := len(targetHiddens[0]) / tDim
	inWidth := r.cfg.NumTargetLayers * tDim
	concat := make([]float32, seqLen*inWidth)
	for t, h := range targetHiddens {
		if len(h) != seqLen*tDim {
			return nil, fmt.Errorf("dfly2: target hidden[%d] length %d, want %d", t, len(h), seqLen*tDim)
		}
		for s := 0; s < seqLen; s++ {
			copy(concat[s*inWidth+t*tDim:s*inWidth+(t+1)*tDim], h[s*tDim:(s+1)*tDim])
		}
	}
	proj, err := dfly2Linear(concat, r.weights.ContextProj, seqLen, inWidth, r.cfg.HiddenSize)
	if err != nil {
		return nil, err
	}
	return dfly2RMSNorm(proj, r.weights.ContextNorm, seqLen, r.cfg.HiddenSize, float32(r.cfg.RMSNormEps))
}

// FuseMTPInput computes the gated MTP input fusion residual [blockSize, HiddenSize]
// matching AngelSpec's MTPFusion.forward.
func (r *DFly2Reference) FuseMTPInput(anchorEmbed, prevHidden []float32, blockSize int) ([]float32, error) {
	m := r.weights.MTPFusion
	if m == nil {
		return nil, errors.New("dfly2: mtp_fusion weights not configured")
	}
	h := r.cfg.HiddenSize
	if len(anchorEmbed) != h || len(prevHidden) != h || blockSize <= 0 {
		return nil, errors.New("dfly2: invalid mtp_fusion input geometry")
	}
	eps := float32(r.cfg.RMSNormEps)
	eNorm, err := dfly2RMSNorm(anchorEmbed, m.ENorm, 1, h, eps)
	if err != nil {
		return nil, err
	}
	hNorm, err := dfly2RMSNorm(prevHidden, m.HNorm, 1, h, eps)
	if err != nil {
		return nil, err
	}
	cat := append(eNorm, hNorm...)
	fused, err := dfly2Linear(cat, m.EHProj, 1, 2*h, h)
	if err != nil {
		return nil, err
	}
	out := make([]float32, blockSize*h)
	switch m.Mode {
	case "slot0", "":
		for d := 0; d < h; d++ {
			out[d] = m.Gate[d] * fused[d]
		}
	case "slot1":
		if blockSize > 1 {
			for d := 0; d < h; d++ {
				out[h+d] = m.Gate[d] * fused[d]
			}
		}
	case "broadcast":
		for d := 0; d < h; d++ {
			out[d] = m.Gate[d] * fused[d]
		}
		for s := 1; s < blockSize; s++ {
			for d := 0; d < h; d++ {
				out[s*h+d] = m.MaskGate[d] * fused[d]
			}
		}
	default:
		return nil, fmt.Errorf("dfly2: unknown mtp_fusion mode %q", m.Mode)
	}
	return out, nil
}

func (r *DFly2Reference) buildBlockInputs(anchorToken, blockSize, h, hcMult int, targetCtx DFly2TargetContext) ([]float32, []float32, error) {
	x := make([]float32, blockSize*h)
	copy(x[:h], r.weights.EmbedTokens[anchorToken*h:(anchorToken+1)*h])
	maskRow := r.weights.EmbedTokens[r.cfg.MaskTokenID*h : (r.cfg.MaskTokenID+1)*h]
	for s := 1; s < blockSize; s++ {
		copy(x[s*h:(s+1)*h], maskRow)
	}
	if r.weights.MTPFusion != nil && len(targetCtx.PrevFinalHidden) == h {
		delta, err := r.FuseMTPInput(x[:h], targetCtx.PrevFinalHidden, blockSize)
		if err != nil {
			return nil, nil, err
		}
		for i := range x {
			x[i] += delta[i]
		}
	}
	var streams []float32
	if hcMult > 1 {
		if len(targetCtx.PrevStreams) == blockSize*hcMult*h {
			streams = append([]float32(nil), targetCtx.PrevStreams...)
		} else {
			streams = make([]float32, blockSize*hcMult*h)
			for s := 0; s < blockSize; s++ {
				for k := 0; k < hcMult; k++ {
					copy(streams[(s*hcMult+k)*h:(s*hcMult+k+1)*h], x[s*h:(s+1)*h])
				}
			}
		}
	}
	return x, streams, nil
}

func (r *DFly2Reference) forwardBlockLayers(
	ctx context.Context,
	targetCtx DFly2TargetContext,
	draftPositions []int,
	blockSize, h, heads, kvHeads, headDim, inter, anchorPos, topKCap, hcMult int,
	eps float32,
	theta float64,
	scale float32,
	causal bool,
	x, streams []float32,
) ([]float32, []float32, error) {
	for layerIdx, lw := range r.weights.Layers {
		if err := ctx.Err(); err != nil {
			return nil, nil, err
		}
		kvView := targetCtx.TargetKVs[0]
		if layerIdx < len(targetCtx.TargetKVs) {
			kvView = targetCtx.TargetKVs[layerIdx]
		}
		var topK []int32
		if len(targetCtx.TargetTopK) == 1 {
			topK = targetCtx.TargetTopK[0]
		} else if layerIdx < len(targetCtx.TargetTopK) {
			topK = targetCtx.TargetTopK[layerIdx]
		}
		localWin, _ := r.cfg.ContextWindowFor(layerIdx)
		sparseIdx, err := BuildDFly2SparseKVIndices(topK, DFly2IndexShareOptions{
			AnchorPos: anchorPos, CtxLen: kvView.SeqLen, BlockSize: blockSize,
			TopK: topKCap, LocalWindow: localWin, Causal: causal, CtxDocIDs: targetCtx.CtxDocIDs,
		})
		if err != nil {
			return nil, nil, err
		}
		var ctxHidden []float32
		if len(targetCtx.ContextHiddens) == 1 {
			ctxHidden = targetCtx.ContextHiddens[0]
		} else if layerIdx < len(targetCtx.ContextHiddens) {
			ctxHidden = targetCtx.ContextHiddens[layerIdx]
		}
		attnSublayer := func(in []float32) ([]float32, error) {
			normed, err := dfly2RMSNorm(in, lw.InputNorm, blockSize, h, eps)
			if err != nil {
				return nil, err
			}
			return r.forwardLayerAttention(lw, kvView, ctxHidden, normed, draftPositions, blockSize, h, heads, kvHeads, headDim, anchorPos, eps, theta, scale, sparseIdx)
		}
		if hcMult > 1 && lw.MHCAttn != nil {
			streams, err = DFly2MHCStep(streams, blockSize, h, *lw.MHCAttn, attnSublayer)
			if err != nil {
				return nil, nil, err
			}
		} else {
			projOut, err := attnSublayer(x)
			if err != nil {
				return nil, nil, err
			}
			for i := range x {
				x[i] += projOut[i]
			}
		}
		mlpSublayer := func(in []float32) ([]float32, error) {
			postNorm, err := dfly2RMSNorm(in, lw.PostAttnNorm, blockSize, h, eps)
			if err != nil {
				return nil, err
			}
			gate, err := dfly2Linear(postNorm, lw.GateProj, blockSize, h, inter)
			if err != nil {
				return nil, err
			}
			up, err := dfly2Linear(postNorm, lw.UpProj, blockSize, h, inter)
			if err != nil {
				return nil, err
			}
			for i := range gate {
				silu := gate[i] / (1.0 + float32(math.Exp(float64(-gate[i]))))
				gate[i] = silu * up[i]
			}
			return dfly2Linear(gate, lw.DownProj, blockSize, inter, h)
		}
		if hcMult > 1 && lw.MHCMLP != nil {
			streams, err = DFly2MHCStep(streams, blockSize, h, *lw.MHCMLP, mlpSublayer)
			if err != nil {
				return nil, nil, err
			}
		} else {
			down, err := mlpSublayer(x)
			if err != nil {
				return nil, nil, err
			}
			for i := range x {
				x[i] += down[i]
			}
		}
	}
	if hcMult > 1 && len(streams) == blockSize*hcMult*h {
		invHC := float32(1.0 / float64(hcMult))
		for s := 0; s < blockSize; s++ {
			for d := 0; d < h; d++ {
				var sum float32
				for k := 0; k < hcMult; k++ {
					sum += streams[(s*hcMult+k)*h+d]
				}
				x[s*h+d] = sum * invHC
			}
		}
	}
	return x, streams, nil
}

func (r *DFly2Reference) applyBlockCorrections(hidden []float32, targetCtx DFly2TargetContext, draftPositions []int, blockSize, h, anchorPos, topKCap int, eps float32, causal bool) error {
	if (r.weights.HiddenCorrection == nil && !(r.cfg.AttentiveCorrection && r.weights.AttentiveCorrection != nil)) || len(targetCtx.PrevTokenIDs) != blockSize {
		return nil
	}
	prevEmb := make([]float32, blockSize*h)
	for s, tid := range targetCtx.PrevTokenIDs {
		if tid < 0 || tid >= r.cfg.VocabSize {
			return fmt.Errorf("dfly2: prev token %d out of range [0,%d)", tid, r.cfg.VocabSize)
		}
		copy(prevEmb[s*h:(s+1)*h], r.weights.EmbedTokens[tid*h:(tid+1)*h])
	}
	var hNorm, eNorm []float32
	var err error
	if r.weights.HiddenCorrection != nil {
		hc := r.weights.HiddenCorrection
		hNorm, err = dfly2RMSNorm(hidden, hc.HiddenNorm, blockSize, h, eps)
		if err != nil {
			return err
		}
		eNorm, err = dfly2RMSNorm(prevEmb, hc.EmbedNorm, blockSize, h, eps)
		if err != nil {
			return err
		}
		cat := make([]float32, blockSize*2*h)
		for s := 0; s < blockSize; s++ {
			copy(cat[s*2*h:s*2*h+h], hNorm[s*h:(s+1)*h])
			copy(cat[s*2*h+h:(s+1)*2*h], eNorm[s*h:(s+1)*h])
		}
		hcGate, err := dfly2Linear(cat, hc.GateProj, blockSize, 2*h, hc.IntermediateSize)
		if err != nil {
			return err
		}
		hcUp, err := dfly2Linear(cat, hc.UpProj, blockSize, 2*h, hc.IntermediateSize)
		if err != nil {
			return err
		}
		for i := range hcGate {
			silu := hcGate[i] / (1.0 + float32(math.Exp(float64(-hcGate[i]))))
			hcGate[i] = silu * hcUp[i]
		}
		hcDelta, err := dfly2Linear(hcGate, hc.DownProj, blockSize, hc.IntermediateSize, h)
		if err != nil {
			return err
		}
		for i := range hidden {
			hidden[i] += hcDelta[i]
		}
	} else {
		ac := r.weights.AttentiveCorrection
		hNormW := ac.HiddenNorm
		if len(hNormW) == 0 {
			hNormW = onesSlice(h)
		}
		eNormW := ac.EmbedNorm
		if len(eNormW) == 0 {
			eNormW = onesSlice(h)
		}
		hNorm, err = dfly2RMSNorm(hidden, hNormW, blockSize, h, eps)
		if err != nil {
			return err
		}
		eNorm, err = dfly2RMSNorm(prevEmb, eNormW, blockSize, h, eps)
		if err != nil {
			return err
		}
	}
	if r.cfg.AttentiveCorrection && r.weights.AttentiveCorrection != nil {
		acKV := targetCtx.TargetKVs[0]
		if targetCtx.AttentiveCorrectionKV != nil {
			acKV = *targetCtx.AttentiveCorrectionKV
		}
		var acTopK []int32
		if targetCtx.AttentiveCorrectionTopK != nil {
			acTopK = targetCtx.AttentiveCorrectionTopK
		} else if len(targetCtx.TargetTopK) > 0 {
			acTopK = targetCtx.TargetTopK[0]
		}
		acSparseIdx, err := BuildDFly2SparseKVIndices(acTopK, DFly2IndexShareOptions{
			AnchorPos: anchorPos, CtxLen: acKV.SeqLen, BlockSize: blockSize,
			TopK: topKCap, Causal: causal, CtxDocIDs: targetCtx.CtxDocIDs,
		})
		if err != nil {
			return err
		}
		acCtxIdx := make([][]int32, blockSize)
		for s, row := range acSparseIdx {
			acCtxIdx[s] = row[:len(row)-blockSize]
		}
		acDelta, _, err := ApplyDFly2AttentiveCorrection(hNorm, eNorm, draftPositions, acKV.Latents, acKV.SeqLen, acCtxIdx, blockSize, r.weights.AttentiveCorrection)
		if err != nil {
			return err
		}
		for i := range hidden {
			hidden[i] += acDelta[i]
		}
	}
	return nil
}

func (r *DFly2Reference) selectBlockDraftTokens(logits, hidden []float32, blockSize, h int) ([]int, []float32, error) {
	draftTokens := make([]int, blockSize)
	for s := 0; s < blockSize; s++ {
		row := logits[s*r.cfg.VocabSize : (s+1)*r.cfg.VocabSize]
		bestTok := 0
		bestVal := float32(math.Inf(-1))
		for tok, val := range row {
			if !finite32(val) {
				return nil, nil, fmt.Errorf("dfly2: non-finite logit at slot %d token %d", s, tok)
			}
			if tok == 0 || val > bestVal {
				bestTok, bestVal = tok, val
			}
		}
		draftTokens[s] = bestTok
	}
	var conf []float32
	if r.weights.ConfidenceHead != nil {
		ch := r.weights.ConfidenceHead
		if len(ch.Weight) != h {
			return nil, nil, fmt.Errorf("dfly2: confidence head weight length %d, want %d", len(ch.Weight), h)
		}
		conf = make([]float32, blockSize)
		for s := 0; s < blockSize; s++ {
			sum := ch.Bias
			for d := 0; d < h; d++ {
				sum += float32(hidden[s*h+d] * ch.Weight[d])
			}
			conf[s] = sum
		}
	}
	return draftTokens, conf, nil
}

// ForwardBlock runs one DFly2 draft block forward pass over shared target KV
// at the target indexer's top-k positions plus the current block's tokens.
func (r *DFly2Reference) ForwardBlock(
	ctx context.Context,
	anchorToken int,
	anchorPos int,
	targetCtx DFly2TargetContext,
	causal bool,
) (*DFly2BlockOutput, error) {
	if ctx == nil {
		return nil, errors.New("dfly2: context required")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if anchorToken < 0 || anchorToken >= r.cfg.VocabSize {
		return nil, fmt.Errorf("dfly2: anchor token %d out of range [0,%d)", anchorToken, r.cfg.VocabSize)
	}
	if len(targetCtx.TargetKVs) == 0 {
		return nil, errors.New("dfly2: target KV views required")
	}
	blockSize := r.cfg.EffectiveBlockSize()
	h := r.cfg.HiddenSize
	heads := r.cfg.NumAttentionHeads
	kvHeads := r.cfg.NumKeyValueHeads
	if kvHeads <= 0 {
		kvHeads = heads
	}
	headDim := r.cfg.HeadDim
	if headDim <= 0 {
		headDim = h / heads
	}
	inter := r.cfg.IntermediateSize
	if inter <= 0 {
		inter = r.cfg.MoEIntermediateSize
	}
	eps := float32(r.cfg.RMSNormEps)
	theta := r.cfg.EffectiveRopeTheta()
	topKCap := 0
	if r.cfg.TargetIndexTopK != nil {
		topKCap = *r.cfg.TargetIndexTopK
	}
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	draftPositions := make([]int, blockSize)
	for s := 0; s < blockSize; s++ {
		draftPositions[s] = anchorPos + s
	}
	hcMult := r.cfg.HCMult
	if hcMult <= 0 {
		hcMult = 1
	}

	x, streams, err := r.buildBlockInputs(anchorToken, blockSize, h, hcMult, targetCtx)
	if err != nil {
		return nil, err
	}
	x, streams, err = r.forwardBlockLayers(ctx, targetCtx, draftPositions, blockSize, h, heads, kvHeads, headDim, inter, anchorPos, topKCap, hcMult, eps, theta, scale, causal, x, streams)
	if err != nil {
		return nil, err
	}
	hidden, err := dfly2RMSNorm(x, r.weights.FinalNorm, blockSize, h, eps)
	if err != nil {
		return nil, err
	}
	if err := r.applyBlockCorrections(hidden, targetCtx, draftPositions, blockSize, h, anchorPos, topKCap, eps, causal); err != nil {
		return nil, err
	}
	logits, err := dfly2Linear(hidden, r.weights.LMHead, blockSize, h, r.cfg.VocabSize)
	if err != nil {
		return nil, err
	}
	draftTokens, conf, err := r.selectBlockDraftTokens(logits, hidden, blockSize, h)
	if err != nil {
		return nil, err
	}
	return &DFly2BlockOutput{
		HiddenStates:     hidden,
		Logits:           logits,
		DraftTokens:      draftTokens,
		ConfidenceScores: conf,
	}, nil
}

func (r *DFly2Reference) forwardLayerAttention(
	lw DFly2LayerWeights,
	kvView DFly2TargetKVView,
	ctxHidden []float32,
	normed []float32,
	draftPositions []int,
	blockSize, h, heads, kvHeads, headDim, anchorPos int,
	eps float32,
	theta float64,
	scale float32,
	sparseIdx [][]int32,
) ([]float32, error) {
	var ctxLatent []float32
	if kvView.IsLatent {
		ctxLatent = kvView.Latents
	}
	ctxPositions := make([]int, kvView.SeqLen)
	for i := range ctxPositions {
		ctxPositions[i] = i
	}

	switch r.cfg.AttentionType {
	case "dsv41_mla":
		if lw.DSV41 != nil {
			dsvHeadDim := kvView.Width
			if dsvHeadDim <= 0 {
				dsvHeadDim = r.cfg.KVLoraRank + r.cfg.QKRopeHeadDim
			}
			if dsvHeadDim <= 0 {
				dsvHeadDim = headDim
			}
			attn, err := NewDFly2DSV41Attention(DFly2DSV41AttentionConfig{
				HiddenSize:    h,
				NumHeads:      heads,
				HeadDim:       dsvHeadDim,
				QKRopeHeadDim: r.cfg.QKRopeHeadDim,
				QLoraRank:     r.cfg.QLoraRank,
				OGroups:       r.cfg.OGroups,
				OLoraRank:     r.cfg.OLoraRank,
				RMSNormEps:    eps,
				YaRN: DFly2YaRNRoPEConfig{
					RopeTheta:      theta,
					RopeFactor:     r.cfg.RopeFactor,
					OriginalSeqLen: r.cfg.OriginalSeqLen,
				},
			}, *lw.DSV41)
			if err != nil {
				return nil, err
			}
			return attn.Forward(normed, ctxHidden, draftPositions, ctxPositions, sparseIdx, ctxLatent)
		}
	case "glm53_mla":
		if lw.GLM53 != nil {
			attn, err := NewDFly2GLM53Attention(DFly2GLM53AttentionConfig{
				HiddenSize:    h,
				NumHeads:      heads,
				QLoraRank:     r.cfg.QLoraRank,
				KVLoraRank:    r.cfg.KVLoraRank,
				QKNopeHeadDim: r.cfg.QKNopeHeadDim,
				VHeadDim:      r.cfg.VHeadDim,
				RMSNormEps:    eps,
			}, *lw.GLM53)
			if err != nil {
				return nil, err
			}
			return attn.Forward(normed, ctxHidden, blockSize, kvView.SeqLen, sparseIdx, ctxLatent)
		}
	case "mla":
		if lw.Hy4 != nil {
			var mropeSec []int
			var mropeInterleaved bool
			if r.cfg.RopeParameters != nil {
				mropeSec = r.cfg.RopeParameters.MRopeSection
				mropeInterleaved = r.cfg.RopeParameters.MRopeInterleaved
			}
			attn, err := NewDFly2Hy4Attention(DFly2Hy4AttentionConfig{
				HiddenSize:       h,
				NumHeads:         heads,
				QLoraRank:        r.cfg.QLoraRank,
				KVLoraRank:       r.cfg.KVLoraRank,
				QKNopeHeadDim:    r.cfg.QKNopeHeadDim,
				QKRopeHeadDim:    r.cfg.QKRopeHeadDim,
				VHeadDim:         r.cfg.VHeadDim,
				RMSNormEps:       eps,
				GatedMLA:         r.cfg.GatedMLA,
				GatingType:       r.cfg.GatingType,
				LearnableSink:    r.cfg.LearnableSink,
				AttnPostProjNorm: r.cfg.AttnPostProjNorm,
				RopeTheta:        theta,
				MRopeSection:     mropeSec,
				MRopeInterleaved: mropeInterleaved,
			}, *lw.Hy4)
			if err != nil {
				return nil, err
			}
			return attn.Forward(normed, ctxHidden, draftPositions, ctxPositions, [3][]int{}, [3][]int{}, blockSize, kvView.SeqLen, sparseIdx, ctxLatent)
		}
	}

	q, err := dfly2Linear(normed, lw.QProj, blockSize, h, heads*headDim)
	if err != nil {
		return nil, err
	}
	if lw.QNorm != nil {
		q, err = dfly2RMSNorm(q, lw.QNorm, blockSize*heads, headDim, eps)
		if err != nil {
			return nil, err
		}
	}
	dfly2RoPE(q, blockSize, heads, headDim, anchorPos, theta)

	// Ephemeral draft K/V for the current block only — never cached.
	draftK, err := dfly2Linear(normed, lw.KProj, blockSize, h, kvHeads*headDim)
	if err != nil {
		return nil, err
	}
	if lw.KNorm != nil {
		draftK, err = dfly2RMSNorm(draftK, lw.KNorm, blockSize*kvHeads, headDim, eps)
		if err != nil {
			return nil, err
		}
	}
	dfly2RoPE(draftK, blockSize, kvHeads, headDim, anchorPos, theta)

	var draftV []float32
	if !kvView.IsLatent {
		draftV, err = dfly2Linear(normed, lw.VProj, blockSize, h, kvHeads*headDim)
		if err != nil {
			return nil, err
		}
	}

	attnOut, err := DFly2SharedSparseAttention(q, draftK, draftV, kvView, sparseIdx, DFly2AttentionOptions{
		BlockSize: blockSize,
		Heads:     heads,
		KVHeads:   kvHeads,
		HeadDim:   headDim,
		Scale:     scale,
		Sink:      lw.Sink,
	})
	if err != nil {
		return nil, err
	}
	return dfly2Linear(attnOut, lw.OProj, blockSize, heads*headDim, h)
}

func onesSlice(n int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = 1
	}
	return out
}
