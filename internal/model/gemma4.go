package model

import (
	"math"
	"os"
)

func gemma4SkipRopeFreqs() bool { return os.Getenv("FAK_GEMMA4_NO_ROPEFREQS") == "1" }
func gemma4ScaleSqrt() bool     { return os.Getenv("FAK_GEMMA4_SCALE_SQRT") == "1" }

func (c Config) isGemma4() bool {
	return c.archFamilyHas("gemma4")
}

func (c Config) headDimForLayer(l int) int {
	if l >= 0 && l < len(c.HeadDimPerLayer) && c.HeadDimPerLayer[l] > 0 {
		return c.HeadDimPerLayer[l]
	}
	return c.HeadDim
}

// numKVHeadsForLayer returns layer l's kv-head count, honoring the per-layer slice.
func (c Config) numKVHeadsForLayer(l int) int {
	if l >= 0 && l < len(c.NumKVHeadsPerLayer) && c.NumKVHeadsPerLayer[l] > 0 {
		return c.NumKVHeadsPerLayer[l]
	}
	return c.NumKVHeads
}

func (c Config) ropeDimForLayer(l int) int {
	if c.layerIsNoPE(l) {
		return 0
	}
	if l >= 0 && l < len(c.RopeDimPerLayer) && c.RopeDimPerLayer[l] > 0 {
		return c.RopeDimPerLayer[l]
	}
	return c.rotaryDim()
}

func (c Config) gemma4LayerIsSliding(l int) bool {
	return c.layerType(l) == "sliding_attention"
}

func (m *Model) gemma4RopeFreqs() []float64 {
	name := "model.rope_freqs.weight"
	if !m.has(name) {
		return nil
	}
	t := m.tensor(name)
	out := make([]float64, len(t))
	for i, v := range t {
		out[i] = float64(v)
	}
	return out
}

func (m *Model) layerGemma4(l int, x [][]float32, ropeFreqs []float64) {
	m.layerGemma4WithAttention(l, x, func(xn [][]float32) [][]float32 { return m.gemma4AttnSeq(l, xn, ropeFreqs) })
}

// Both the cacheless reference and selected continuation use the same block math.
func (m *Model) layerGemma4WithAttention(l int, x [][]float32, attnSub seqSublayer) {
	cfg := m.Cfg
	eps := float32(cfg.RMSNormEps)
	mlpSub := func(xn [][]float32) [][]float32 { return m.mlpSeq(l, xn) }

	composeSeqSublayer(SandwichNorm, x, m.attentionNorms(l), eps, cfg, attnSub)
	composeSeqSublayer(SandwichNorm, x, m.mlpNorms(l), eps, cfg, mlpSub)

	if name := layerName(l, "layer_output_scale.weight"); m.has(name) {
		if s := m.tensor(name); len(s) > 0 {
			scale := s[0]
			for t := range x {
				row := x[t]
				for i := range row {
					row[i] *= scale
				}
			}
		}
	}
}

func (m *Model) gemma4AttnSeq(l int, xn [][]float32, ropeFreqs []float64) [][]float32 {
	q, k, v := m.gemma4ProjectQKV(l, xn, ropeFreqs, 0)
	return m.gemma4AttentionRows(l, q, k, v, 0, nil)
}

func (m *Model) gemma4ProjectQKV(l int, xn [][]float32, ropeFreqs []float64, positionBase int) (q, k, v [][]float32) {
	cfg := m.Cfg
	H := cfg.HiddenSize
	hd := cfg.headDimForLayer(l)
	nH := cfg.NumHeads
	nKV := cfg.numKVHeadsForLayer(l)
	if nKV <= 0 {
		nKV = 1
	}
	ropeDim := cfg.ropeDimForLayer(l)
	if ropeDim > hd {
		ropeDim = hd
	}
	seq := len(xn)
	eps := float32(cfg.RMSNormEps)
	p := func(s string) string { return layerName(l, s) }
	mat := residentKernel{m}

	hasV := m.hasWeight(p("self_attn.v_proj.weight"))
	qNorm := m.tensorOptional(p("self_attn.q_norm.weight"))
	kNorm := m.tensorOptional(p("self_attn.k_norm.weight"))

	inv := m.gemma4InvFreq(l, ropeDim, ropeFreqs)

	q = make([][]float32, seq)
	k = make([][]float32, seq)
	v = make([][]float32, seq)
	for t := 0; t < seq; t++ {
		xp := mat.prep(xn[t])
		q[t] = mat.mul(p("self_attn.q_proj.weight"), xp, nH*hd, H)
		kt := mat.mul(p("self_attn.k_proj.weight"), xp, nKV*hd, H)
		if hasV {
			v[t] = mat.mul(p("self_attn.v_proj.weight"), xp, nKV*hd, H)
		} else {
			v[t] = append([]float32(nil), kt...)
		}
		k[t] = kt

		// Q/K per-head RMSNorm (baked (1+w) GGUF weights => plain RMSNorm, NormGain1p=false).
		if len(qNorm) > 0 {
			applyQKNormCfg(q[t], qNorm, nH, hd, eps, cfg)
		}
		if len(kNorm) > 0 {
			applyQKNormCfg(k[t], kNorm, nKV, hd, eps, cfg)
		}
		// V: weightless per-head RMSNorm, NO RoPE.
		gemma4NormVHeads(v[t], nKV, hd, eps)

		// RoPE (rotate_half) on Q and K per head; V is left un-rotated.
		cos, sin := ropeRowFromInvScaled(inv, positionBase+t, 1)
		for h := 0; h < nH; h++ {
			applyRopeRow(q[t][h*hd:h*hd+ropeDim], cos, sin)
		}
		for h := 0; h < nKV; h++ {
			applyRopeRow(k[t][h*hd:h*hd+ropeDim], cos, sin)
		}
	}

	return q, k, v
}

func (m *Model) gemma4AttentionRows(l int, q, k, v [][]float32, positionBase int, prior *attentionStateRows) [][]float32 {
	cfg := m.Cfg
	H, hd, nH := cfg.HiddenSize, cfg.headDimForLayer(l), cfg.NumHeads
	nKV := cfg.numKVHeadsForLayer(l)
	if nKV <= 0 {
		nKV = 1
	}
	grp := nH / nKV
	mat := residentKernel{m}

	scale := float32(1.0)
	if gemma4ScaleSqrt() {
		scale = float32(1.0 / math.Sqrt(float64(hd)))
	}
	W := cfg.windowForLayer(l)
	attnOut := make([][]float32, len(q))
	for i := range q {
		t := positionBase + i
		out := make([]float32, nH*hd)
		lo := 0
		if W >= 0 {
			if lo = t - W + 1; lo < 0 {
				lo = 0
			}
		}
		for h := 0; h < nH; h++ {
			kvh := h / grp
			qh := q[i][h*hd : (h+1)*hd]
			scores := make([]float32, t+1-lo)
			for j := lo; j <= t; j++ {
				var kj []float32
				if j < positionBase {
					kj, _ = prior.row(l, j)
				} else {
					kj = k[j-positionBase]
				}
				kh := kj[kvh*hd : (kvh+1)*hd]
				scores[j-lo] = dot(qh, kh) * scale
			}
			softmaxInPlace(scores)
			o := out[h*hd : (h+1)*hd]
			for j := lo; j <= t; j++ {
				var vj []float32
				if j < positionBase {
					_, vj = prior.row(l, j)
				} else {
					vj = v[j-positionBase]
				}
				vh := vj[kvh*hd : (kvh+1)*hd]
				w := scores[j-lo]
				saxpy(o, vh, w)
			}
		}
		attnOut[i] = mat.mul(layerName(l, "self_attn.o_proj.weight"), mat.prep(out), H, nH*hd)
	}
	return attnOut
}

func gemma4NormVHeads(v []float32, nKV, hd int, eps float32) {
	for h := 0; h < nKV; h++ {
		head := v[h*hd : (h+1)*hd]
		var ss float32
		for _, x := range head {
			ss += x * x
		}
		inv := float32(1.0 / math.Sqrt(float64(ss/float32(hd)+eps)))
		for i := range head {
			head[i] *= inv
		}
	}
}
