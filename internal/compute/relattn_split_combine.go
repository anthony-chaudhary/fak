package compute

import (
	"fmt"
	"math"
)

// RelAttnSplitConfig describes the geometry and split count for a single-pass
// relative-attention decode dispatch that folds score, exp, and output into
// split-attend blocks followed by a last-block online-softmax combine.
type RelAttnSplitConfig struct {
	Heads     int
	KVHeads   int
	HeadDim   int
	RelLen    int
	Extent    int
	Window    int
	Cap       int
	NumSplits int
	Scale     float32
}

// Validate checks that the relative-attention split configuration is well-formed.
func (c RelAttnSplitConfig) Validate() error {
	if c.Heads <= 0 || c.KVHeads <= 0 || c.Heads%c.KVHeads != 0 {
		return fmt.Errorf("compute: invalid head counts heads=%d kvHeads=%d", c.Heads, c.KVHeads)
	}
	if c.HeadDim <= 0 || c.RelLen <= 0 || c.Cap <= 0 {
		return fmt.Errorf("compute: invalid dimensions headDim=%d relLen=%d cap=%d", c.HeadDim, c.RelLen, c.Cap)
	}
	if c.NumSplits <= 0 {
		return fmt.Errorf("compute: numSplits=%d must be > 0", c.NumSplits)
	}
	return nil
}

// RelAttnPartial holds the per-split online-softmax state produced by a
// single split-attend block before the last-block combine step.
type RelAttnPartial struct {
	Max    float64
	SumExp float64
	Acc    []float32
}

// RelAttnDispatchPlan records the host/Vulkan dispatch shape chosen for a
// relative-attention decode step.
type RelAttnDispatchPlan struct {
	Launches             int
	EffectiveSplits      int
	UsedLastBlockCombine bool
}

// relAttnKeySpan returns the first key position and active key count for metaPos.
func relAttnKeySpan(metaPos, window, cap int) (first, count int) {
	if metaPos < 0 {
		return 0, 0
	}
	n := metaPos + 1
	if window > 0 && n > window {
		n = window
	}
	if n > cap {
		n = cap
	}
	return metaPos + 1 - n, n
}

// ComputeSplitPartial evaluates one split [j0, j1) of relative-attention for a
// single query head, returning its local online-softmax (Max, SumExp, Acc).
func ComputeSplitPartial(
	qHead, rHead []float32,
	sink float32,
	relBias, kCache, vCache []float32,
	metaPos, kvh, splitIdx, activeSplits int,
	cfg RelAttnSplitConfig,
) RelAttnPartial {
	first, n := relAttnKeySpan(metaPos, cfg.Window, cfg.Cap)
	acc := make([]float32, cfg.HeadDim)
	if n == 0 || activeSplits <= 0 {
		return RelAttnPartial{Max: math.Inf(-1), SumExp: 0, Acc: acc}
	}

	per := (n + activeSplits - 1) / activeSplits
	j0 := splitIdx * per
	j1 := min(n, j0+per)
	if j0 >= j1 {
		return RelAttnPartial{Max: math.Inf(-1), SumExp: 0, Acc: acc}
	}

	pos := first + n - 1
	kvDim := cfg.KVHeads * cfg.HeadDim
	mx := math.Inf(-1)
	l := 0.0
	localAcc := make([]float64, cfg.HeadDim)

	for j := j0; j < j1; j++ {
		p := first + j
		dist := pos - p
		slot := p % cfg.Cap
		kRow := kCache[slot*kvDim+kvh*cfg.HeadDim : slot*kvDim+(kvh+1)*cfg.HeadDim]
		vRow := vCache[slot*kvDim+kvh*cfg.HeadDim : slot*kvDim+(kvh+1)*cfg.HeadDim]

		var dot float32
		for i := 0; i < cfg.HeadDim; i++ {
			dot += qHead[i] * kRow[i]
		}
		bias := -sink
		if dist < cfg.Extent {
			rb := relBias[dist*cfg.RelLen : (dist+1)*cfg.RelLen]
			var rd float32
			for i := 0; i < cfg.RelLen; i++ {
				rd += rb[i] * rHead[i]
			}
			bias += rd
		}
		s := float64(dot*cfg.Scale + bias)
		if s > mx {
			rescale := math.Exp(mx - s)
			l = l*rescale + 1.0
			for d := 0; d < cfg.HeadDim; d++ {
				localAcc[d] = localAcc[d]*rescale + float64(vRow[d])
			}
			mx = s
		} else {
			w := math.Exp(s - mx)
			l += w
			for d := 0; d < cfg.HeadDim; d++ {
				localAcc[d] += w * float64(vRow[d])
			}
		}
	}

	for d := 0; d < cfg.HeadDim; d++ {
		acc[d] = float32(localAcc[d])
	}
	return RelAttnPartial{Max: mx, SumExp: l, Acc: acc}
}

// CombineLastBlock merges per-split online-softmax partials into the final
// head output vector of length headDim.
func CombineLastBlock(partials []RelAttnPartial, headDim int) []float32 {
	out := make([]float32, headDim)
	mx := math.Inf(-1)
	for _, p := range partials {
		if p.SumExp > 0 && p.Max > mx {
			mx = p.Max
		}
	}
	if math.IsInf(mx, -1) {
		return out
	}

	totalL := 0.0
	combined := make([]float64, headDim)
	for _, p := range partials {
		if p.SumExp <= 0 {
			continue
		}
		w := math.Exp(p.Max - mx)
		totalL += w * p.SumExp
		for d := 0; d < headDim; d++ {
			combined[d] += w * float64(p.Acc[d])
		}
	}
	if totalL == 0 {
		return out
	}
	invL := 1.0 / totalL
	for d := 0; d < headDim; d++ {
		out[d] = float32(combined[d] * invL)
	}
	return out
}

// DispatchRelAttnSinglePass folds the split-attend score/exp/output stages into
// one logical dispatch using per-split online softmax and a last-block combine.
func DispatchRelAttnSinglePass(
	q, r, sinks, relBias, kCache, vCache []float32,
	metaPos int,
	cfg RelAttnSplitConfig,
) ([]float32, RelAttnDispatchPlan, error) {
	if err := cfg.Validate(); err != nil {
		return nil, RelAttnDispatchPlan{}, err
	}
	_, n := relAttnKeySpan(metaPos, cfg.Window, cfg.Cap)
	activeSplits := cfg.NumSplits
	if n > 0 && activeSplits > n {
		activeSplits = n
	}
	if activeSplits < 1 {
		activeSplits = 1
	}

	out := make([]float32, cfg.Heads*cfg.HeadDim)
	groupSize := cfg.Heads / cfg.KVHeads
	partials := make([]RelAttnPartial, activeSplits)

	for h := 0; h < cfg.Heads; h++ {
		kvh := h / groupSize
		qHead := q[h*cfg.HeadDim : (h+1)*cfg.HeadDim]
		rHead := r[h*cfg.RelLen : (h+1)*cfg.RelLen]
		for s := 0; s < activeSplits; s++ {
			partials[s] = ComputeSplitPartial(
				qHead, rHead, sinks[h], relBias, kCache, vCache,
				metaPos, kvh, s, activeSplits, cfg,
			)
		}
		headOut := CombineLastBlock(partials, cfg.HeadDim)
		copy(out[h*cfg.HeadDim:(h+1)*cfg.HeadDim], headOut)
	}

	return out, RelAttnDispatchPlan{
		Launches:             1,
		EffectiveSplits:      activeSplits,
		UsedLastBlockCombine: activeSplits > 1,
	}, nil
}

// RelAttnReference computes exact single-pass relative attention without splitting,
// used as the numerical oracle for split-combine verification.
func RelAttnReference(
	q, r, sinks, relBias, kCache, vCache []float32,
	metaPos int,
	cfg RelAttnSplitConfig,
) ([]float32, error) {
	refCfg := cfg
	refCfg.NumSplits = 1
	out, _, err := DispatchRelAttnSinglePass(q, r, sinks, relBias, kCache, vCache, metaPos, refCfg)
	return out, err
}
