// SPDX-License-Identifier: Apache-2.0
// MLA attention variants (YaRN RoPE latent MQA, NoPE absorbed MLA, gated MLA
// with optional mRoPE) for DFly2 drafter layers.

package model

import (
	"errors"
	"fmt"
	"math"
)

const (
	dfly2DefaultDSV41RopeTheta      = 160000.0
	dfly2DefaultDSV41RopeFactor     = 16.0
	dfly2DefaultDSV41OriginalSeqLen = 65536
	dfly2DefaultDSV41BetaFast       = 32.0
	dfly2DefaultDSV41BetaSlow       = 1.0
	dfly2DefaultQKRopeHeadDim       = 64
)

// DFly2YaRNRoPEConfig configures YaRN inverse frequencies on trailing rotary
// channels. When OriginalSeqLen <= 0, standard RoPE frequencies are used.
type DFly2YaRNRoPEConfig struct {
	RopeTheta      float64
	RopeFactor     float64
	OriginalSeqLen int
	BetaFast       float64
	BetaSlow       float64
}

func (c DFly2YaRNRoPEConfig) withDefaults() DFly2YaRNRoPEConfig {
	if c.RopeTheta == 0 {
		c.RopeTheta = dfly2DefaultDSV41RopeTheta
	}
	if c.RopeFactor == 0 {
		c.RopeFactor = dfly2DefaultDSV41RopeFactor
	}
	if c.BetaFast == 0 {
		c.BetaFast = dfly2DefaultDSV41BetaFast
	}
	if c.BetaSlow == 0 {
		c.BetaSlow = dfly2DefaultDSV41BetaSlow
	}
	return c
}

// DFly2YaRNInvFreq computes the ropeDim/2 inverse frequencies for YaRN RoPE
// (or plain RoPE when OriginalSeqLen <= 0).
func DFly2YaRNInvFreq(ropeDim int, cfg DFly2YaRNRoPEConfig) ([]float32, error) {
	if ropeDim <= 0 || ropeDim%2 != 0 {
		return nil, fmt.Errorf("dfly2: rope_dim must be positive and even, got %d", ropeDim)
	}
	cfg = cfg.withDefaults()
	if cfg.RopeTheta <= 0 || math.IsNaN(cfg.RopeTheta) || math.IsInf(cfg.RopeTheta, 0) {
		return nil, fmt.Errorf("dfly2: rope_theta must be positive and finite, got %g", cfg.RopeTheta)
	}
	if cfg.RopeFactor <= 0 || math.IsNaN(cfg.RopeFactor) || math.IsInf(cfg.RopeFactor, 0) {
		return nil, fmt.Errorf("dfly2: rope_factor must be positive and finite, got %g", cfg.RopeFactor)
	}

	half := ropeDim / 2
	invFreq := make([]float32, half)
	for i := 0; i < half; i++ {
		posFreq := math.Pow(cfg.RopeTheta, float64(2*i)/float64(ropeDim))
		extrapolation := float32(1.0 / posFreq)
		if cfg.OriginalSeqLen <= 0 {
			invFreq[i] = extrapolation
			continue
		}
		interpolation := float32(1.0 / (cfg.RopeFactor * posFreq))
		pairTurning := func(rotations float64) float64 {
			return float64(ropeDim) * math.Log(float64(cfg.OriginalSeqLen)/(rotations*2*math.Pi)) / (2 * math.Log(cfg.RopeTheta))
		}
		low := math.Max(math.Floor(pairTurning(cfg.BetaFast)), 0)
		high := math.Min(math.Ceil(pairTurning(cfg.BetaSlow)), float64(ropeDim-1))
		if low == high {
			high += 0.001
		}
		ramp := (float64(i) - low) / (high - low)
		if ramp < 0 {
			ramp = 0
		} else if ramp > 1 {
			ramp = 1
		}
		keep := float32(1.0 - ramp)
		invFreq[i] = interpolation*(1.0-keep) + extrapolation*keep
	}
	return invFreq, nil
}

// DFly2YaRNCosSin computes fp32 (cos, sin) tables of shape [len(positions), ropeDim/2].
func DFly2YaRNCosSin(positions []int, ropeDim int, cfg DFly2YaRNRoPEConfig) ([]float32, []float32, error) {
	invFreq, err := DFly2YaRNInvFreq(ropeDim, cfg)
	if err != nil {
		return nil, nil, err
	}
	half := ropeDim / 2
	cos := make([]float32, len(positions)*half)
	sin := make([]float32, len(positions)*half)
	for p, pos := range positions {
		base := p * half
		pf := float32(pos)
		for i := 0; i < half; i++ {
			angle := float64(pf * invFreq[i])
			cos[base+i] = float32(math.Cos(angle))
			sin[base+i] = float32(math.Sin(angle))
		}
	}
	return cos, sin, nil
}

// DFly2ApplyTrailingRoPE rotates the trailing ropeDim channels of x in place
// using adjacent (real, imag) pairs. cos and sin are [rows, ropeDim/2].
// When inverse is true, the conjugate rotation (-sin) is applied.
func DFly2ApplyTrailingRoPE(x []float32, rows, heads, headDim, ropeDim int, cos, sin []float32, inverse bool) error {
	if rows < 0 || heads <= 0 || headDim <= 0 || ropeDim <= 0 || ropeDim%2 != 0 || ropeDim > headDim {
		return fmt.Errorf("dfly2: invalid trailing RoPE geometry rows=%d heads=%d headDim=%d ropeDim=%d", rows, heads, headDim, ropeDim)
	}
	if len(x) != rows*heads*headDim {
		return fmt.Errorf("dfly2: trailing RoPE tensor length %d, want %d", len(x), rows*heads*headDim)
	}
	half := ropeDim / 2
	if len(cos) != rows*half || len(sin) != rows*half {
		return fmt.Errorf("dfly2: trailing RoPE cos/sin length (%d,%d), want %d", len(cos), len(sin), rows*half)
	}
	ropeStart := headDim - ropeDim
	for r := 0; r < rows; r++ {
		csBase := r * half
		for h := 0; h < heads; h++ {
			vec := x[(r*heads+h)*headDim+ropeStart:]
			for i := 0; i < half; i++ {
				c := cos[csBase+i]
				s := sin[csBase+i]
				if inverse {
					s = -s
				}
				re := vec[2*i]
				im := vec[2*i+1]
				vec[2*i] = re*c - im*s
				vec[2*i+1] = re*s + im*c
			}
		}
	}
	return nil
}

// DFly2DSV41AttentionConfig holds geometry and RoPE parameters for DFly2DSV41Attention.
type DFly2DSV41AttentionConfig struct {
	HiddenSize    int
	NumHeads      int
	HeadDim       int
	QKRopeHeadDim int
	QLoraRank     int
	OGroups       int
	OLoraRank     int
	RMSNormEps    float32
	YaRN          DFly2YaRNRoPEConfig
}

// DFly2DSV41AttentionWeights holds the projection and norm weights for DFly2DSV41Attention.
type DFly2DSV41AttentionWeights struct {
	WqA      []float32 // [QLoraRank, HiddenSize]
	QNorm    []float32 // [QLoraRank]
	WqB      []float32 // [NumHeads*HeadDim, QLoraRank]
	Wkv      []float32 // [HeadDim, HiddenSize]
	KVNorm   []float32 // [HeadDim]
	AttnSink []float32 // optional [NumHeads]
	WoA      []float32 // [OGroups*OLoraRank, (NumHeads*HeadDim)/OGroups]
	WoB      []float32 // [HiddenSize, OGroups*OLoraRank]
}

// DFly2DSV41Attention implements absorbed 512-wide latent MQA with YaRN RoPE,
// per-head sinks, and grouped inverse-RoPE output projection.
type DFly2DSV41Attention struct {
	cfg     DFly2DSV41AttentionConfig
	weights DFly2DSV41AttentionWeights
}

// NewDFly2DSV41Attention validates geometry and weight shapes for DFly2DSV41Attention.
func NewDFly2DSV41Attention(cfg DFly2DSV41AttentionConfig, weights DFly2DSV41AttentionWeights) (*DFly2DSV41Attention, error) {
	if cfg.HiddenSize <= 0 || cfg.NumHeads <= 0 || cfg.HeadDim <= 0 || cfg.QLoraRank <= 0 || cfg.OGroups <= 0 || cfg.OLoraRank <= 0 {
		return nil, fmt.Errorf("dfly2: invalid DSV41 attention geometry")
	}
	if cfg.QKRopeHeadDim <= 0 || cfg.QKRopeHeadDim%2 != 0 || cfg.QKRopeHeadDim > cfg.HeadDim {
		return nil, fmt.Errorf("dfly2: invalid DSV41 qk_rope_head_dim %d", cfg.QKRopeHeadDim)
	}
	if (cfg.NumHeads*cfg.HeadDim)%cfg.OGroups != 0 {
		return nil, fmt.Errorf("dfly2: NumHeads*HeadDim (%d) must be divisible by OGroups (%d)", cfg.NumHeads*cfg.HeadDim, cfg.OGroups)
	}
	if cfg.RMSNormEps <= 0 {
		cfg.RMSNormEps = 1e-6
	}
	groupIn := (cfg.NumHeads * cfg.HeadDim) / cfg.OGroups
	if len(weights.WqA) != cfg.QLoraRank*cfg.HiddenSize ||
		len(weights.QNorm) != cfg.QLoraRank ||
		len(weights.WqB) != cfg.NumHeads*cfg.HeadDim*cfg.QLoraRank ||
		len(weights.Wkv) != cfg.HeadDim*cfg.HiddenSize ||
		len(weights.KVNorm) != cfg.HeadDim ||
		len(weights.WoA) != cfg.OGroups*cfg.OLoraRank*groupIn ||
		len(weights.WoB) != cfg.HiddenSize*cfg.OGroups*cfg.OLoraRank {
		return nil, errors.New("dfly2: DSV41 attention weight shape mismatch")
	}
	if weights.AttnSink != nil && len(weights.AttnSink) != cfg.NumHeads {
		return nil, fmt.Errorf("dfly2: DSV41 attn_sink length %d, want %d", len(weights.AttnSink), cfg.NumHeads)
	}
	return &DFly2DSV41Attention{cfg: cfg, weights: weights}, nil
}

// ProjectLatent projects hidden states into normalized and YaRN-rotated latents [rows, HeadDim].
func (a *DFly2DSV41Attention) ProjectLatent(hidden []float32, positions []int) ([]float32, error) {
	rows := len(positions)
	if len(hidden) != rows*a.cfg.HiddenSize {
		return nil, fmt.Errorf("dfly2: hidden length %d, want %d", len(hidden), rows*a.cfg.HiddenSize)
	}
	kv, err := dfly2Linear(hidden, a.weights.Wkv, rows, a.cfg.HiddenSize, a.cfg.HeadDim)
	if err != nil {
		return nil, err
	}
	latent, err := dfly2RMSNorm(kv, a.weights.KVNorm, rows, a.cfg.HeadDim, a.cfg.RMSNormEps)
	if err != nil {
		return nil, err
	}
	cos, sin, err := DFly2YaRNCosSin(positions, a.cfg.QKRopeHeadDim, a.cfg.YaRN)
	if err != nil {
		return nil, err
	}
	if err := DFly2ApplyTrailingRoPE(latent, rows, 1, a.cfg.HeadDim, a.cfg.QKRopeHeadDim, cos, sin, false); err != nil {
		return nil, err
	}
	return latent, nil
}

// Forward runs one draft-block pass of DFly2DSV41Attention over context ++ draft latents.
// If contextLatent is non-nil, it is used directly as the pre-projected [ctxLen, HeadDim]
// context latents (KV Share). If sparseKVIndices is nil, every key in [0, ctxLen+draftLen) is attended.
func (a *DFly2DSV41Attention) Forward(
	draftHidden []float32,
	contextHidden []float32,
	draftPositions []int,
	contextPositions []int,
	sparseKVIndices [][]int32,
	contextLatent []float32,
) ([]float32, error) {
	draftLen := len(draftPositions)
	if draftLen == 0 {
		return nil, errors.New("dfly2: empty draft positions")
	}
	if len(draftHidden) != draftLen*a.cfg.HiddenSize {
		return nil, fmt.Errorf("dfly2: draftHidden length %d, want %d", len(draftHidden), draftLen*a.cfg.HiddenSize)
	}

	var ctxLen int
	var ctxLatent []float32
	var err error
	if contextLatent != nil {
		if len(contextLatent)%a.cfg.HeadDim != 0 {
			return nil, fmt.Errorf("dfly2: contextLatent length %d not divisible by HeadDim %d", len(contextLatent), a.cfg.HeadDim)
		}
		ctxLen = len(contextLatent) / a.cfg.HeadDim
		ctxLatent = contextLatent
	} else {
		ctxLen = len(contextPositions)
		ctxLatent, err = a.ProjectLatent(contextHidden, contextPositions)
		if err != nil {
			return nil, err
		}
	}

	draftLatent, err := a.ProjectLatent(draftHidden, draftPositions)
	if err != nil {
		return nil, err
	}

	qa, err := dfly2Linear(draftHidden, a.weights.WqA, draftLen, a.cfg.HiddenSize, a.cfg.QLoraRank)
	if err != nil {
		return nil, err
	}
	qNorm, err := dfly2RMSNorm(qa, a.weights.QNorm, draftLen, a.cfg.QLoraRank, a.cfg.RMSNormEps)
	if err != nil {
		return nil, err
	}
	q, err := dfly2Linear(qNorm, a.weights.WqB, draftLen, a.cfg.QLoraRank, a.cfg.NumHeads*a.cfg.HeadDim)
	if err != nil {
		return nil, err
	}
	draftCos, draftSin, err := DFly2YaRNCosSin(draftPositions, a.cfg.QKRopeHeadDim, a.cfg.YaRN)
	if err != nil {
		return nil, err
	}
	if err := DFly2ApplyTrailingRoPE(q, draftLen, a.cfg.NumHeads, a.cfg.HeadDim, a.cfg.QKRopeHeadDim, draftCos, draftSin, false); err != nil {
		return nil, err
	}

	indices := sparseKVIndices
	if indices == nil {
		indices = dfly2DenseIndices(draftLen, ctxLen+draftLen)
	}

	attnOut, err := DFly2SharedSparseAttention(
		q,
		draftLatent,
		nil,
		DFly2TargetKVView{
			SeqLen:   ctxLen,
			Width:    a.cfg.HeadDim,
			IsLatent: true,
			Latents:  ctxLatent,
		},
		indices,
		DFly2AttentionOptions{
			BlockSize: draftLen,
			Heads:     a.cfg.NumHeads,
			KVHeads:   1,
			HeadDim:   a.cfg.HeadDim,
			Scale:     float32(1.0 / math.Sqrt(float64(a.cfg.HeadDim))),
			Sink:      a.weights.AttnSink,
		},
	)
	if err != nil {
		return nil, err
	}

	if err := DFly2ApplyTrailingRoPE(attnOut, draftLen, a.cfg.NumHeads, a.cfg.HeadDim, a.cfg.QKRopeHeadDim, draftCos, draftSin, true); err != nil {
		return nil, err
	}

	groupIn := (a.cfg.NumHeads * a.cfg.HeadDim) / a.cfg.OGroups
	mid := make([]float32, draftLen*a.cfg.OGroups*a.cfg.OLoraRank)
	for l := 0; l < draftLen; l++ {
		for g := 0; g < a.cfg.OGroups; g++ {
			inSlice := attnOut[(l*a.cfg.OGroups+g)*groupIn : (l*a.cfg.OGroups+g+1)*groupIn]
			wGroupBase := g * a.cfg.OLoraRank * groupIn
			outBase := (l*a.cfg.OGroups + g) * a.cfg.OLoraRank
			for r := 0; r < a.cfg.OLoraRank; r++ {
				wRow := a.weights.WoA[wGroupBase+r*groupIn : wGroupBase+(r+1)*groupIn]
				var sum float32
				for d := 0; d < groupIn; d++ {
					sum += inSlice[d] * wRow[d]
				}
				mid[outBase+r] = sum
			}
		}
	}
	return dfly2Linear(mid, a.weights.WoB, draftLen, a.cfg.OGroups*a.cfg.OLoraRank, a.cfg.HiddenSize)
}

// DFly2GLM53AttentionConfig holds geometry for NoPE absorbed MLA (GLM-5.3).
type DFly2GLM53AttentionConfig struct {
	HiddenSize    int
	NumHeads      int
	QLoraRank     int
	KVLoraRank    int
	QKNopeHeadDim int
	VHeadDim      int
	RMSNormEps    float32
}

// DFly2GLM53AttentionWeights holds projection and norm weights for DFly2GLM53Attention.
type DFly2GLM53AttentionWeights struct {
	QAProj         []float32 // [QLoraRank, HiddenSize]
	QALayerNorm    []float32 // [QLoraRank]
	QBProj         []float32 // [NumHeads*QKNopeHeadDim, QLoraRank]
	KVAProjWithMQA []float32 // [KVLoraRank, HiddenSize]
	KVALayerNorm   []float32 // [KVLoraRank]
	KVBProj        []float32 // [NumHeads*(QKNopeHeadDim+VHeadDim), KVLoraRank]
	OProj          []float32 // [HiddenSize, NumHeads*VHeadDim]
}

// DFly2GLM53Attention implements NoPE absorbed MLA over a KVLoraRank-wide latent.
type DFly2GLM53Attention struct {
	cfg     DFly2GLM53AttentionConfig
	weights DFly2GLM53AttentionWeights
}

// NewDFly2GLM53Attention validates geometry and weight shapes for DFly2GLM53Attention.
func NewDFly2GLM53Attention(cfg DFly2GLM53AttentionConfig, weights DFly2GLM53AttentionWeights) (*DFly2GLM53Attention, error) {
	if cfg.HiddenSize <= 0 || cfg.NumHeads <= 0 || cfg.QLoraRank <= 0 || cfg.KVLoraRank <= 0 || cfg.QKNopeHeadDim <= 0 || cfg.VHeadDim <= 0 {
		return nil, errors.New("dfly2: invalid GLM53 attention geometry")
	}
	if cfg.RMSNormEps <= 0 {
		cfg.RMSNormEps = 1e-6
	}
	if len(weights.QAProj) != cfg.QLoraRank*cfg.HiddenSize ||
		len(weights.QALayerNorm) != cfg.QLoraRank ||
		len(weights.QBProj) != cfg.NumHeads*cfg.QKNopeHeadDim*cfg.QLoraRank ||
		len(weights.KVAProjWithMQA) != cfg.KVLoraRank*cfg.HiddenSize ||
		len(weights.KVALayerNorm) != cfg.KVLoraRank ||
		len(weights.KVBProj) != cfg.NumHeads*(cfg.QKNopeHeadDim+cfg.VHeadDim)*cfg.KVLoraRank ||
		len(weights.OProj) != cfg.HiddenSize*cfg.NumHeads*cfg.VHeadDim {
		return nil, errors.New("dfly2: GLM53 attention weight shape mismatch")
	}
	return &DFly2GLM53Attention{cfg: cfg, weights: weights}, nil
}

// ProjectLatent projects hidden states into normalized NoPE latents [rows, KVLoraRank].
func (a *DFly2GLM53Attention) ProjectLatent(hidden []float32, rows int) ([]float32, error) {
	if len(hidden) != rows*a.cfg.HiddenSize {
		return nil, fmt.Errorf("dfly2: hidden length %d, want %d", len(hidden), rows*a.cfg.HiddenSize)
	}
	kv, err := dfly2Linear(hidden, a.weights.KVAProjWithMQA, rows, a.cfg.HiddenSize, a.cfg.KVLoraRank)
	if err != nil {
		return nil, err
	}
	return dfly2RMSNorm(kv, a.weights.KVALayerNorm, rows, a.cfg.KVLoraRank, a.cfg.RMSNormEps)
}

// Forward runs one draft-block pass of DFly2GLM53Attention in absorbed latent form.
func (a *DFly2GLM53Attention) Forward(
	draftHidden []float32,
	contextHidden []float32,
	draftLen int,
	ctxLen int,
	sparseKVIndices [][]int32,
	contextLatent []float32,
) ([]float32, error) {
	if draftLen <= 0 || ctxLen < 0 {
		return nil, fmt.Errorf("dfly2: invalid GLM53 sequence lengths draft=%d ctx=%d", draftLen, ctxLen)
	}
	if len(draftHidden) != draftLen*a.cfg.HiddenSize {
		return nil, fmt.Errorf("dfly2: draftHidden length %d, want %d", len(draftHidden), draftLen*a.cfg.HiddenSize)
	}
	var ctxLatent []float32
	var err error
	if contextLatent != nil {
		if len(contextLatent) != ctxLen*a.cfg.KVLoraRank {
			return nil, fmt.Errorf("dfly2: contextLatent length %d, want %d", len(contextLatent), ctxLen*a.cfg.KVLoraRank)
		}
		ctxLatent = contextLatent
	} else {
		ctxLatent, err = a.ProjectLatent(contextHidden, ctxLen)
		if err != nil {
			return nil, err
		}
	}
	draftLatent, err := a.ProjectLatent(draftHidden, draftLen)
	if err != nil {
		return nil, err
	}

	qa, err := dfly2Linear(draftHidden, a.weights.QAProj, draftLen, a.cfg.HiddenSize, a.cfg.QLoraRank)
	if err != nil {
		return nil, err
	}
	qaNorm, err := dfly2RMSNorm(qa, a.weights.QALayerNorm, draftLen, a.cfg.QLoraRank, a.cfg.RMSNormEps)
	if err != nil {
		return nil, err
	}
	q, err := dfly2Linear(qaNorm, a.weights.QBProj, draftLen, a.cfg.QLoraRank, a.cfg.NumHeads*a.cfg.QKNopeHeadDim)
	if err != nil {
		return nil, err
	}

	// Absorb w_uk [NumHeads, QKNopeHeadDim, KVLoraRank] into q -> qLatent [draftLen, NumHeads, KVLoraRank].
	qLatent := make([]float32, draftLen*a.cfg.NumHeads*a.cfg.KVLoraRank)
	kvbHeadStride := (a.cfg.QKNopeHeadDim + a.cfg.VHeadDim) * a.cfg.KVLoraRank
	for s := 0; s < draftLen; s++ {
		for h := 0; h < a.cfg.NumHeads; h++ {
			qVec := q[(s*a.cfg.NumHeads+h)*a.cfg.QKNopeHeadDim : (s*a.cfg.NumHeads+h+1)*a.cfg.QKNopeHeadDim]
			wUK := a.weights.KVBProj[h*kvbHeadStride : h*kvbHeadStride+a.cfg.QKNopeHeadDim*a.cfg.KVLoraRank]
			dst := qLatent[(s*a.cfg.NumHeads+h)*a.cfg.KVLoraRank : (s*a.cfg.NumHeads+h+1)*a.cfg.KVLoraRank]
			for d := 0; d < a.cfg.QKNopeHeadDim; d++ {
				qd := qVec[d]
				wRow := wUK[d*a.cfg.KVLoraRank : (d+1)*a.cfg.KVLoraRank]
				for c := 0; c < a.cfg.KVLoraRank; c++ {
					dst[c] += qd * wRow[c]
				}
			}
		}
	}

	indices := sparseKVIndices
	if indices == nil {
		indices = dfly2DenseIndices(draftLen, ctxLen+draftLen)
	}
	latentOut, err := DFly2SharedSparseAttention(
		qLatent,
		draftLatent,
		nil,
		DFly2TargetKVView{
			SeqLen:   ctxLen,
			Width:    a.cfg.KVLoraRank,
			IsLatent: true,
			Latents:  ctxLatent,
		},
		indices,
		DFly2AttentionOptions{
			BlockSize: draftLen,
			Heads:     a.cfg.NumHeads,
			KVHeads:   1,
			HeadDim:   a.cfg.KVLoraRank,
			Scale:     float32(1.0 / math.Sqrt(float64(a.cfg.QKNopeHeadDim))),
		},
	)
	if err != nil {
		return nil, err
	}

	// Project latentOut [draftLen, NumHeads, KVLoraRank] through w_uv -> [draftLen, NumHeads*VHeadDim].
	vOut := make([]float32, draftLen*a.cfg.NumHeads*a.cfg.VHeadDim)
	for s := 0; s < draftLen; s++ {
		for h := 0; h < a.cfg.NumHeads; h++ {
			latVec := latentOut[(s*a.cfg.NumHeads+h)*a.cfg.KVLoraRank : (s*a.cfg.NumHeads+h+1)*a.cfg.KVLoraRank]
			wUV := a.weights.KVBProj[h*kvbHeadStride+a.cfg.QKNopeHeadDim*a.cfg.KVLoraRank : (h+1)*kvbHeadStride]
			dst := vOut[(s*a.cfg.NumHeads+h)*a.cfg.VHeadDim : (s*a.cfg.NumHeads+h+1)*a.cfg.VHeadDim]
			for v := 0; v < a.cfg.VHeadDim; v++ {
				wRow := wUV[v*a.cfg.KVLoraRank : (v+1)*a.cfg.KVLoraRank]
				var sum float32
				for c := 0; c < a.cfg.KVLoraRank; c++ {
					sum += latVec[c] * wRow[c]
				}
				dst[v] = sum
			}
		}
	}
	return dfly2Linear(vOut, a.weights.OProj, draftLen, a.cfg.NumHeads*a.cfg.VHeadDim, a.cfg.HiddenSize)
}

// DFly2Hy4AttentionConfig holds geometry, gating, sink, and RoPE/mRoPE settings for DFly2Hy4Attention.
type DFly2Hy4AttentionConfig struct {
	HiddenSize       int
	NumHeads         int
	QLoraRank        int // 0 disables LoRA Q and uses QProj directly
	KVLoraRank       int
	QKNopeHeadDim    int
	QKRopeHeadDim    int
	VHeadDim         int
	RMSNormEps       float32
	GatedMLA         bool
	GatingType       string // "elementwise" (default) or "headwise"
	LearnableSink    bool
	AttnPostProjNorm bool
	RopeTheta        float64
	MRopeSection     []int // optional 3-element section summing to QKRopeHeadDim/2
	MRopeInterleaved bool
}

// DFly2Hy4AttentionWeights holds weights for DFly2Hy4Attention.
type DFly2Hy4AttentionWeights struct {
	QAProj             []float32 // [QLoraRank, HiddenSize] when QLoraRank > 0
	QALayerNorm        []float32 // [QLoraRank] when QLoraRank > 0
	QBProj             []float32 // [NumHeads*(QKNopeHeadDim+QKRopeHeadDim), QLoraRank] when QLoraRank > 0
	QProj              []float32 // [NumHeads*(QKNopeHeadDim+QKRopeHeadDim), HiddenSize] when QLoraRank == 0
	KVAProjWithMQA     []float32 // [KVLoraRank+QKRopeHeadDim, HiddenSize]
	KVALayerNorm       []float32 // [KVLoraRank]
	KVBProj            []float32 // [NumHeads*(QKNopeHeadDim+VHeadDim), KVLoraRank]
	OProj              []float32 // [HiddenSize, NumHeads*VHeadDim]
	LinearGate         []float32 // optional [NumHeads*gateSize, HiddenSize]
	LearnableSinkParam []float32 // optional [NumHeads]
	PostProjNorm       []float32 // optional [HiddenSize]
}

// DFly2Hy4Attention implements gated MLA with optional learnable sink,
// post-projection RMSNorm, and 1D RoPE or 3D M-RoPE.
type DFly2Hy4Attention struct {
	cfg     DFly2Hy4AttentionConfig
	weights DFly2Hy4AttentionWeights
}

// NewDFly2Hy4Attention validates geometry, RoPE/mRoPE config, and weights for DFly2Hy4Attention.
func NewDFly2Hy4Attention(cfg DFly2Hy4AttentionConfig, weights DFly2Hy4AttentionWeights) (*DFly2Hy4Attention, error) {
	if cfg.HiddenSize <= 0 || cfg.NumHeads <= 0 || cfg.KVLoraRank <= 0 || cfg.QKNopeHeadDim <= 0 || cfg.QKRopeHeadDim <= 0 || cfg.QKRopeHeadDim%2 != 0 || cfg.VHeadDim <= 0 {
		return nil, errors.New("dfly2: invalid Hy4 attention geometry")
	}
	if cfg.RMSNormEps <= 0 {
		cfg.RMSNormEps = 1e-6
	}
	if cfg.RopeTheta == 0 {
		cfg.RopeTheta = 10000.0
	}
	if cfg.RopeTheta <= 0 || math.IsNaN(cfg.RopeTheta) || math.IsInf(cfg.RopeTheta, 0) {
		return nil, fmt.Errorf("dfly2: invalid Hy4 rope_theta %g", cfg.RopeTheta)
	}
	if len(cfg.MRopeSection) > 0 {
		if len(cfg.MRopeSection) != 3 {
			return nil, fmt.Errorf("dfly2: mrope_section must have 3 elements, got %d", len(cfg.MRopeSection))
		}
		sum := 0
		for _, s := range cfg.MRopeSection {
			if s < 0 {
				return nil, fmt.Errorf("dfly2: negative mrope_section entry %d", s)
			}
			sum += s
		}
		if sum*2 != cfg.QKRopeHeadDim {
			return nil, fmt.Errorf("dfly2: mrope_section sum*2=%d != qk_rope_head_dim=%d", sum*2, cfg.QKRopeHeadDim)
		}
	}

	qkHeadDim := cfg.QKNopeHeadDim + cfg.QKRopeHeadDim
	if cfg.QLoraRank > 0 {
		if len(weights.QAProj) != cfg.QLoraRank*cfg.HiddenSize ||
			len(weights.QALayerNorm) != cfg.QLoraRank ||
			len(weights.QBProj) != cfg.NumHeads*qkHeadDim*cfg.QLoraRank {
			return nil, errors.New("dfly2: Hy4 LoRA Q weight shape mismatch")
		}
	} else if len(weights.QProj) != cfg.NumHeads*qkHeadDim*cfg.HiddenSize {
		return nil, errors.New("dfly2: Hy4 QProj weight shape mismatch")
	}
	if len(weights.KVAProjWithMQA) != (cfg.KVLoraRank+cfg.QKRopeHeadDim)*cfg.HiddenSize ||
		len(weights.KVALayerNorm) != cfg.KVLoraRank ||
		len(weights.KVBProj) != cfg.NumHeads*(cfg.QKNopeHeadDim+cfg.VHeadDim)*cfg.KVLoraRank ||
		len(weights.OProj) != cfg.HiddenSize*cfg.NumHeads*cfg.VHeadDim {
		return nil, errors.New("dfly2: Hy4 KV/O weight shape mismatch")
	}
	if cfg.GatedMLA {
		gateSize := cfg.VHeadDim
		if cfg.GatingType == "headwise" {
			gateSize = 1
		}
		if len(weights.LinearGate) != cfg.NumHeads*gateSize*cfg.HiddenSize {
			return nil, errors.New("dfly2: Hy4 linear_gate weight shape mismatch")
		}
	}
	if cfg.LearnableSink && len(weights.LearnableSinkParam) != cfg.NumHeads {
		return nil, errors.New("dfly2: Hy4 learnable_sink_param shape mismatch")
	}
	if cfg.AttnPostProjNorm && len(weights.PostProjNorm) != cfg.HiddenSize {
		return nil, errors.New("dfly2: Hy4 post_proj_norm shape mismatch")
	}
	return &DFly2Hy4Attention{cfg: cfg, weights: weights}, nil
}

// hy4CosSin returns [rows, ropeDim] cos and sin tables in split layout.
// pos1D is [rows] for 1D RoPE; pos3D is [3][rows] (t, h, w) when MRoPE is active.
func (a *DFly2Hy4Attention) hy4CosSin(pos1D []int, pos3D [3][]int, rows int) ([]float32, []float32, error) {
	half := a.cfg.QKRopeHeadDim / 2
	invFreq := make([]float32, half)
	for i := 0; i < half; i++ {
		invFreq[i] = float32(1.0 / math.Pow(a.cfg.RopeTheta, float64(2*i)/float64(a.cfg.QKRopeHeadDim)))
	}
	cos := make([]float32, rows*a.cfg.QKRopeHeadDim)
	sin := make([]float32, rows*a.cfg.QKRopeHeadDim)

	useMRope := len(a.cfg.MRopeSection) == 3
	if useMRope {
		for axis := 0; axis < 3; axis++ {
			if len(pos3D[axis]) != rows {
				return nil, nil, fmt.Errorf("dfly2: mrope axis %d length %d, want %d", axis, len(pos3D[axis]), rows)
			}
		}
	} else if len(pos1D) != rows {
		return nil, nil, fmt.Errorf("dfly2: position_ids length %d, want %d", len(pos1D), rows)
	}

	for r := 0; r < rows; r++ {
		base := r * a.cfg.QKRopeHeadDim
		for i := 0; i < half; i++ {
			var pos int
			if !useMRope {
				pos = pos1D[r]
			} else if a.cfg.MRopeInterleaved {
				axis := 0
				if i%3 == 1 && i < 3*a.cfg.MRopeSection[1] {
					axis = 1
				} else if i%3 == 2 && i < 3*a.cfg.MRopeSection[2] {
					axis = 2
				}
				pos = pos3D[axis][r]
			} else {
				axis := 0
				if i >= a.cfg.MRopeSection[0]+a.cfg.MRopeSection[1] {
					axis = 2
				} else if i >= a.cfg.MRopeSection[0] {
					axis = 1
				}
				pos = pos3D[axis][r]
			}
			angle := float64(float32(pos) * invFreq[i])
			c := float32(math.Cos(angle))
			s := float32(math.Sin(angle))
			cos[base+i] = c
			cos[base+half+i] = c
			sin[base+i] = s
			sin[base+half+i] = s
		}
	}
	return cos, sin, nil
}

// hy4ApplyInterleavedSplitRoPE permutes interleaved pairs [re0, im0, ...] to
// split layout [re0, ..., im0, ...] and applies split-half RoPE in place.
func hy4ApplyInterleavedSplitRoPE(vec []float32, ropeDim int, cos, sin []float32) {
	half := ropeDim / 2
	split := make([]float32, ropeDim)
	for i := 0; i < half; i++ {
		split[i] = vec[2*i]
		split[half+i] = vec[2*i+1]
	}
	for i := 0; i < half; i++ {
		x1 := split[i]
		x2 := split[half+i]
		vec[i] = x1*cos[i] + (-x2)*sin[i]
		vec[half+i] = x2*cos[half+i] + x1*sin[half+i]
	}
}

// ProjectLatent projects hidden states into [rows, KVLoraRank + QKRopeHeadDim] latents.
func (a *DFly2Hy4Attention) ProjectLatent(hidden []float32, pos1D []int, pos3D [3][]int, rows int) ([]float32, error) {
	if len(hidden) != rows*a.cfg.HiddenSize {
		return nil, fmt.Errorf("dfly2: hidden length %d, want %d", len(hidden), rows*a.cfg.HiddenSize)
	}
	cos, sin, err := a.hy4CosSin(pos1D, pos3D, rows)
	if err != nil {
		return nil, err
	}
	kvWidth := a.cfg.KVLoraRank + a.cfg.QKRopeHeadDim
	kv, err := dfly2Linear(hidden, a.weights.KVAProjWithMQA, rows, a.cfg.HiddenSize, kvWidth)
	if err != nil {
		return nil, err
	}
	latentRaw := make([]float32, rows*a.cfg.KVLoraRank)
	kPE := make([]float32, rows*a.cfg.QKRopeHeadDim)
	for r := 0; r < rows; r++ {
		copy(latentRaw[r*a.cfg.KVLoraRank:(r+1)*a.cfg.KVLoraRank], kv[r*kvWidth:r*kvWidth+a.cfg.KVLoraRank])
		copy(kPE[r*a.cfg.QKRopeHeadDim:(r+1)*a.cfg.QKRopeHeadDim], kv[r*kvWidth+a.cfg.KVLoraRank:(r+1)*kvWidth])
		hy4ApplyInterleavedSplitRoPE(
			kPE[r*a.cfg.QKRopeHeadDim:(r+1)*a.cfg.QKRopeHeadDim],
			a.cfg.QKRopeHeadDim,
			cos[r*a.cfg.QKRopeHeadDim:(r+1)*a.cfg.QKRopeHeadDim],
			sin[r*a.cfg.QKRopeHeadDim:(r+1)*a.cfg.QKRopeHeadDim],
		)
	}
	latentNorm, err := dfly2RMSNorm(latentRaw, a.weights.KVALayerNorm, rows, a.cfg.KVLoraRank, a.cfg.RMSNormEps)
	if err != nil {
		return nil, err
	}
	out := make([]float32, rows*kvWidth)
	for r := 0; r < rows; r++ {
		copy(out[r*kvWidth:r*kvWidth+a.cfg.KVLoraRank], latentNorm[r*a.cfg.KVLoraRank:(r+1)*a.cfg.KVLoraRank])
		copy(out[r*kvWidth+a.cfg.KVLoraRank:(r+1)*kvWidth], kPE[r*a.cfg.QKRopeHeadDim:(r+1)*a.cfg.QKRopeHeadDim])
	}
	return out, nil
}

// Forward runs one draft-block pass of DFly2Hy4Attention in absorbed latent form.
// For 1D RoPE pass draftPos1D/ctxPos1D; for 3D M-RoPE pass draftPos3D/ctxPos3D.
func (a *DFly2Hy4Attention) Forward(
	draftHidden []float32,
	contextHidden []float32,
	draftPos1D []int,
	ctxPos1D []int,
	draftPos3D [3][]int,
	ctxPos3D [3][]int,
	draftLen int,
	ctxLen int,
	sparseKVIndices [][]int32,
	contextLatent []float32,
) ([]float32, error) {
	if draftLen <= 0 || ctxLen < 0 {
		return nil, fmt.Errorf("dfly2: invalid Hy4 sequence lengths draft=%d ctx=%d", draftLen, ctxLen)
	}
	if len(draftHidden) != draftLen*a.cfg.HiddenSize {
		return nil, fmt.Errorf("dfly2: draftHidden length %d, want %d", len(draftHidden), draftLen*a.cfg.HiddenSize)
	}
	kvWidth := a.cfg.KVLoraRank + a.cfg.QKRopeHeadDim
	var ctxLatent []float32
	var err error
	if contextLatent != nil {
		if len(contextLatent) != ctxLen*kvWidth {
			return nil, fmt.Errorf("dfly2: contextLatent length %d, want %d", len(contextLatent), ctxLen*kvWidth)
		}
		ctxLatent = contextLatent
	} else {
		ctxLatent, err = a.ProjectLatent(contextHidden, ctxPos1D, ctxPos3D, ctxLen)
		if err != nil {
			return nil, err
		}
	}
	draftLatent, err := a.ProjectLatent(draftHidden, draftPos1D, draftPos3D, draftLen)
	if err != nil {
		return nil, err
	}

	cosQ, sinQ, err := a.hy4CosSin(draftPos1D, draftPos3D, draftLen)
	if err != nil {
		return nil, err
	}

	qkHeadDim := a.cfg.QKNopeHeadDim + a.cfg.QKRopeHeadDim
	var q []float32
	if a.cfg.QLoraRank > 0 {
		qa, err := dfly2Linear(draftHidden, a.weights.QAProj, draftLen, a.cfg.HiddenSize, a.cfg.QLoraRank)
		if err != nil {
			return nil, err
		}
		qResid, err := dfly2RMSNorm(qa, a.weights.QALayerNorm, draftLen, a.cfg.QLoraRank, a.cfg.RMSNormEps)
		if err != nil {
			return nil, err
		}
		q, err = dfly2Linear(qResid, a.weights.QBProj, draftLen, a.cfg.QLoraRank, a.cfg.NumHeads*qkHeadDim)
		if err != nil {
			return nil, err
		}
	} else {
		q, err = dfly2Linear(draftHidden, a.weights.QProj, draftLen, a.cfg.HiddenSize, a.cfg.NumHeads*qkHeadDim)
		if err != nil {
			return nil, err
		}
	}

	// Absorb w_kc into q_nope and concatenate split-rotated q_pe.
	qAbsorbed := make([]float32, draftLen*a.cfg.NumHeads*kvWidth)
	kvbHeadStride := (a.cfg.QKNopeHeadDim + a.cfg.VHeadDim) * a.cfg.KVLoraRank
	for s := 0; s < draftLen; s++ {
		cosRow := cosQ[s*a.cfg.QKRopeHeadDim : (s+1)*a.cfg.QKRopeHeadDim]
		sinRow := sinQ[s*a.cfg.QKRopeHeadDim : (s+1)*a.cfg.QKRopeHeadDim]
		for h := 0; h < a.cfg.NumHeads; h++ {
			qBase := (s*a.cfg.NumHeads + h) * qkHeadDim
			qNope := q[qBase : qBase+a.cfg.QKNopeHeadDim]
			qPE := make([]float32, a.cfg.QKRopeHeadDim)
			copy(qPE, q[qBase+a.cfg.QKNopeHeadDim:qBase+qkHeadDim])
			hy4ApplyInterleavedSplitRoPE(qPE, a.cfg.QKRopeHeadDim, cosRow, sinRow)

			wKC := a.weights.KVBProj[h*kvbHeadStride : h*kvbHeadStride+a.cfg.QKNopeHeadDim*a.cfg.KVLoraRank]
			dstBase := (s*a.cfg.NumHeads + h) * kvWidth
			dstNope := qAbsorbed[dstBase : dstBase+a.cfg.KVLoraRank]
			for d := 0; d < a.cfg.QKNopeHeadDim; d++ {
				qd := qNope[d]
				wRow := wKC[d*a.cfg.KVLoraRank : (d+1)*a.cfg.KVLoraRank]
				for c := 0; c < a.cfg.KVLoraRank; c++ {
					dstNope[c] += qd * wRow[c]
				}
			}
			copy(qAbsorbed[dstBase+a.cfg.KVLoraRank:dstBase+kvWidth], qPE)
		}
	}

	indices := sparseKVIndices
	if indices == nil {
		indices = dfly2DenseIndices(draftLen, ctxLen+draftLen)
	}
	var sink []float32
	if a.cfg.LearnableSink {
		sink = a.weights.LearnableSinkParam
	}
	latentOut, err := DFly2SharedSparseAttention(
		qAbsorbed,
		draftLatent,
		nil,
		DFly2TargetKVView{
			SeqLen:   ctxLen,
			Width:    kvWidth,
			IsLatent: true,
			Latents:  ctxLatent,
		},
		indices,
		DFly2AttentionOptions{
			BlockSize: draftLen,
			Heads:     a.cfg.NumHeads,
			KVHeads:   1,
			HeadDim:   kvWidth,
			Scale:     float32(1.0 / math.Sqrt(float64(qkHeadDim))),
			Sink:      sink,
		},
	)
	if err != nil {
		return nil, err
	}

	attnOut := make([]float32, draftLen*a.cfg.NumHeads*a.cfg.VHeadDim)
	for s := 0; s < draftLen; s++ {
		for h := 0; h < a.cfg.NumHeads; h++ {
			latBase := (s*a.cfg.NumHeads + h) * kvWidth
			latVec := latentOut[latBase : latBase+a.cfg.KVLoraRank]
			wVC := a.weights.KVBProj[h*kvbHeadStride+a.cfg.QKNopeHeadDim*a.cfg.KVLoraRank : (h+1)*kvbHeadStride]
			dst := attnOut[(s*a.cfg.NumHeads+h)*a.cfg.VHeadDim : (s*a.cfg.NumHeads+h+1)*a.cfg.VHeadDim]
			for v := 0; v < a.cfg.VHeadDim; v++ {
				wRow := wVC[v*a.cfg.KVLoraRank : (v+1)*a.cfg.KVLoraRank]
				var sum float32
				for c := 0; c < a.cfg.KVLoraRank; c++ {
					sum += latVec[c] * wRow[c]
				}
				dst[v] = sum
			}
		}
	}

	if a.cfg.GatedMLA {
		gateSize := a.cfg.VHeadDim
		if a.cfg.GatingType == "headwise" {
			gateSize = 1
		}
		gate, err := dfly2Linear(draftHidden, a.weights.LinearGate, draftLen, a.cfg.HiddenSize, a.cfg.NumHeads*gateSize)
		if err != nil {
			return nil, err
		}
		for s := 0; s < draftLen; s++ {
			for h := 0; h < a.cfg.NumHeads; h++ {
				oSlice := attnOut[(s*a.cfg.NumHeads+h)*a.cfg.VHeadDim : (s*a.cfg.NumHeads+h+1)*a.cfg.VHeadDim]
				gBase := (s*a.cfg.NumHeads + h) * gateSize
				if gateSize == 1 {
					g := sigmoid32(gate[gBase])
					for v := 0; v < a.cfg.VHeadDim; v++ {
						oSlice[v] *= g
					}
				} else {
					for v := 0; v < a.cfg.VHeadDim; v++ {
						oSlice[v] *= sigmoid32(gate[gBase+v])
					}
				}
			}
		}
	}

	out, err := dfly2Linear(attnOut, a.weights.OProj, draftLen, a.cfg.NumHeads*a.cfg.VHeadDim, a.cfg.HiddenSize)
	if err != nil {
		return nil, err
	}
	if a.cfg.AttnPostProjNorm {
		return dfly2RMSNorm(out, a.weights.PostProjNorm, draftLen, a.cfg.HiddenSize, a.cfg.RMSNormEps)
	}
	return out, nil
}

func dfly2DenseIndices(draftLen, totalKV int) [][]int32 {
	rows := make([][]int32, draftLen)
	shared := make([]int32, totalKV)
	for i := 0; i < totalKV; i++ {
		shared[i] = int32(i)
	}
	for q := 0; q < draftLen; q++ {
		rows[q] = shared
	}
	return rows
}
