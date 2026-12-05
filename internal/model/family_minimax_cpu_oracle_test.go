package model

import (
	"encoding/binary"
	"math"
	"sort"
	"testing"
)

func minimaxOracleSigmoid(z float32) float32 {
	return 1 / (1 + float32(math.Exp(float64(-z))))
}

func minimaxOracleRMSNorm(x, w []float32, eps float32, gain1p bool) []float32 {
	var ss float32
	for _, v := range x {
		ss += v * v
	}
	inv := float32(1.0 / math.Sqrt(float64(ss/float32(len(x))+eps)))
	out := make([]float32, len(x))
	for i, v := range x {
		g := w[i]
		if gain1p {
			g = 1 + w[i]
		}
		out[i] = v * inv * g
	}
	return out
}

func minimaxOracleRope(hv []float32, pos, rotaryDim int, theta float64) {
	if rotaryDim > len(hv) {
		rotaryDim = len(hv)
	}
	half := rotaryDim / 2
	for j := 0; j < half; j++ {
		angle := float64(pos) / math.Pow(theta, float64(2*j)/float64(rotaryDim))
		c, s := float32(math.Cos(angle)), float32(math.Sin(angle))
		a, b := hv[j], hv[j+half]
		hv[j] = a*c - b*s
		hv[j+half] = b*c + a*s
	}
}

func minimaxOracleSwigluOAI(g, u []float32, alpha, limit float32) []float32 {
	out := make([]float32, len(g))
	for i := range g {
		gate, up := g[i], u[i]
		if limit > 0 {
			if gate > limit {
				gate = limit
			}
			if up > limit {
				up = limit
			} else if up < -limit {
				up = -limit
			}
		}
		glu := gate * minimaxOracleSigmoid(gate*alpha)
		out[i] = (up + 1) * glu
	}
	return out
}

type minimaxOracleSpec struct {
	sparse []bool
	moe    []bool

	normGain1p bool // Gemma-style (1+w) on EVERY norm
	qkNorm     bool // per-head RMSNorm on q/k, post-projection, pre-rotary
	rotaryDim  int  // int(head_dim * partial_rotary_factor)
	theta      float64

	blockSize    int
	topKBlocks   int
	localBlocks  int
	blockPoolMax bool // block score = MAX over member keys (vs mean)

	swigluAlpha float32
	swigluLimit float32
	denseOAI    bool // the first-k dense MLP uses the OAI gate, not plain SiLU

	topK                int
	normTopKProb        bool
	routedScaling       float32
	selectOnCorrected   bool // topk ranks on sigmoid + e_score_correction_bias
	weightFromCorrected bool // WRONG variant: pick weight = the corrected score
	sharedExpert        bool
	sharedScaled        bool // WRONG variant: shared expert scaled by routed_scaling
}

func minimaxOracleSpecFor() minimaxOracleSpec {
	return minimaxOracleSpec{
		sparse:              []bool{false, true, true},
		moe:                 []bool{false, true, true},
		normGain1p:          true,
		qkNorm:              true,
		rotaryDim:           4, // int(head_dim 8 * partial_rotary_factor 0.5)
		theta:               10000,
		blockSize:           2,
		topKBlocks:          2,
		localBlocks:         1,
		blockPoolMax:        true,
		swigluAlpha:         1.9,
		swigluLimit:         0.25,
		denseOAI:            true,
		topK:                2,
		normTopKProb:        true,
		routedScaling:       1.7,
		selectOnCorrected:   true,
		weightFromCorrected: false,
		sharedExpert:        true,
		sharedScaled:        false,
	}
}

func minimaxOracleCfg() Config {
	return Config{
		HiddenSize:             24,
		NumLayers:              3,
		NumHeads:               4,
		NumKVHeads:             2,
		HeadDim:                8,
		IntermediateSize:       10,
		DenseIntermediateSize:  14,
		SharedIntermediateSize: 6,
		VocabSize:              53,
		ModelType:              "minimax_m3",
		Architectures:          []string{"MiniMaxM3VLForCausalLM"},
		LayerTypes:             []string{"full_attention", "minimax_m3_sparse", "minimax_m3_sparse"},
		RMSNormEps:             1e-5,
		RopeTheta:              10000,
		PartialRotaryFactor:    0.5,
		NumExperts:             4,
		NumExpertsPerTok:       2,
		RoutedScalingFactor:    1.7,
		SwigluAlpha:            1.9,
		SwigluLimit:            0.25,
		IndexNHeads:            2,
		IndexHeadDim:           6,
		IndexBlockSize:         2,
		IndexTopKBlocks:        2,
		IndexLocalBlocks:       1,
		EOSTokenID:             -1,
	}
}

func minimaxOracleTensors(cfg Config, sp minimaxOracleSpec) []synthTensor {
	nH, nKV, hd := cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim
	H, I, V, E := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize, cfg.NumExperts
	denseI, sharedI := cfg.DenseIntermediateSize, cfg.SharedIntermediateSize
	nIdx, idxDim := cfg.IndexNHeads, cfg.IndexHeadDim
	type ts = synthTensor
	out := []ts{{"model.embed_tokens.weight", []int{V, H}}}
	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		ap := p + "self_attn."
		out = append(out,
			ts{p + "input_layernorm.weight", []int{H}},
			ts{ap + "q_proj.weight", []int{nH * hd, H}},
			ts{ap + "k_proj.weight", []int{nKV * hd, H}},
			ts{ap + "v_proj.weight", []int{nKV * hd, H}},
			ts{ap + "o_proj.weight", []int{H, nH * hd}},
			ts{ap + "q_norm.weight", []int{hd}},
			ts{ap + "k_norm.weight", []int{hd}},
		)
		if sp.sparse[l] {
			out = append(out,
				ts{ap + "indexer.q_proj.weight", []int{nIdx * idxDim, H}},
				ts{ap + "indexer.k_proj.weight", []int{idxDim, H}},
				ts{ap + "indexer.q_norm.weight", []int{idxDim}},
				ts{ap + "indexer.k_norm.weight", []int{idxDim}},
			)
		}
		out = append(out, ts{p + "post_attention_layernorm.weight", []int{H}})
		if sp.moe[l] {
			out = append(out,
				ts{p + "mlp.gate.weight", []int{E, H}},
				ts{p + "mlp.gate.e_score_correction_bias", []int{E}},
				ts{p + "mlp.experts.gate_up_proj.weight", []int{E, 2 * I, H}},
				ts{p + "mlp.experts.down_proj.weight", []int{E, H, I}},
				ts{p + "mlp.shared_experts.gate_up_proj.weight", []int{2 * sharedI, H}},
				ts{p + "mlp.shared_experts.down_proj.weight", []int{H, sharedI}},
			)
		} else {
			out = append(out,
				ts{p + "mlp.gate_proj.weight", []int{denseI, H}},
				ts{p + "mlp.up_proj.weight", []int{denseI, H}},
				ts{p + "mlp.down_proj.weight", []int{H, denseI}},
			)
		}
	}
	return append(out,
		ts{"model.norm.weight", []int{H}},
		ts{"lm_head.weight", []int{V, H}},
	)
}

type minimaxOracleFixture struct {
	m   *Model
	hf  []byte
	off map[string]int // element offset into hf (f32 units)
	n   map[string]int // element count
	sp  minimaxOracleSpec
}

func (f *minimaxOracleFixture) tensor(t *testing.T, name string) []float32 {
	t.Helper()
	o, ok := f.off[name]
	if !ok {
		t.Fatalf("fixture tensor %q missing", name)
	}
	out := make([]float32, f.n[name])
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(f.hf[(o+i)*4:]))
	}
	return out
}

func newMinimaxOracleFixture(t *testing.T) *minimaxOracleFixture {
	t.Helper()
	cfg := minimaxOracleCfg()
	if err := cfg.deriveConfigAxes(configJSONHints{}); err != nil {
		t.Fatalf("deriveConfigAxes: %v", err)
	}
	sp := minimaxOracleSpecFor()
	list := minimaxOracleTensors(cfg, sp)
	man, raw := synthBuildRaw(list, func(name string, next func() float32) float32 {
		if isCPUOracleNormWeight(name) {
			return 1 + 0.25*next() // distinct NON-UNIT gains, well-conditioned
		}
		return synthMatmulFill(name, next)
	})
	hf := append([]byte(nil), raw...)
	off := make(map[string]int, len(list))
	cnt := make(map[string]int, len(list))
	elems := 0
	for _, ts := range list {
		k := 1
		for _, d := range ts.shape {
			k *= d
		}
		off[ts.name] = elems
		cnt[ts.name] = k
		elems += k
	}
	m, err := newHFCheckpointModel(cfg, man, raw)
	if err != nil {
		t.Fatalf("newHFCheckpointModel(minimax fixture): %v", err)
	}
	return &minimaxOracleFixture{m: m, hf: hf, off: off, n: cnt, sp: sp}
}

func minimaxOracleSelect(t *testing.T, f *minimaxOracleFixture, l int, xn [][]float32, sp minimaxOracleSpec) [][]int {
	t.Helper()
	cfg := f.m.Cfg
	H, nIdx, idxDim := cfg.HiddenSize, cfg.IndexNHeads, cfg.IndexHeadDim
	eps := float32(cfg.RMSNormEps)
	ip := layerPrefix(l) + "self_attn.indexer."
	wq := f.tensor(t, ip+"q_proj.weight")
	wk := f.tensor(t, ip+"k_proj.weight")
	qn := f.tensor(t, ip+"q_norm.weight")
	kn := f.tensor(t, ip+"k_norm.weight")
	seq := len(xn)

	idxQ := make([][][]float32, seq)
	idxK := make([][]float32, seq)
	for tt := 0; tt < seq; tt++ {
		qf := cpuOracleMatVec(wq, xn[tt], nIdx*idxDim, H)
		idxQ[tt] = make([][]float32, nIdx)
		for h := 0; h < nIdx; h++ {
			head := minimaxOracleRMSNorm(qf[h*idxDim:(h+1)*idxDim], qn, eps, sp.normGain1p)
			minimaxOracleRope(head, tt, sp.rotaryDim, sp.theta)
			idxQ[tt][h] = head
		}
		kf := minimaxOracleRMSNorm(cpuOracleMatVec(wk, xn[tt], idxDim, H), kn, eps, sp.normGain1p)
		minimaxOracleRope(kf, tt, sp.rotaryDim, sp.theta)
		idxK[tt] = kf
	}

	out := make([][]int, seq)
	for qp := 0; qp < seq; qp++ {
		qb := qp / sp.blockSize
		score := map[int]float64{}
		count := map[int]int{}
		for h := 0; h < nIdx; h++ {
			for kp := 0; kp <= qp; kp++ {
				var s float32
				for d := 0; d < idxDim; d++ {
					s += idxQ[qp][h][d] * idxK[kp][d]
				}
				b := kp / sp.blockSize
				if sp.blockPoolMax {
					if cur, seen := score[b]; !seen || float64(s) > cur {
						score[b] = float64(s)
					}
					continue
				}
				score[b] += float64(s)
				count[b]++
			}
		}
		if !sp.blockPoolMax {
			for b := range score {
				score[b] /= float64(count[b])
			}
		}
		type cand struct {
			b int
			s float64
		}
		cands := make([]cand, 0, len(score))
		for b, s := range score {
			if sp.localBlocks > 0 && b <= qb && b >= qb-sp.localBlocks+1 {
				s = math.Inf(1)
			}
			cands = append(cands, cand{b, s})
		}
		sort.Slice(cands, func(i, j int) bool {
			if cands[i].s == cands[j].s {
				return cands[i].b < cands[j].b
			}
			return cands[i].s > cands[j].s
		})
		keepN := sp.topKBlocks
		if keepN > len(cands) {
			keepN = len(cands)
		}
		keep := make(map[int]bool, keepN)
		for i := 0; i < keepN; i++ {
			keep[cands[i].b] = true
		}
		keys := make([]int, 0, qp+1)
		for kp := 0; kp <= qp; kp++ {
			if keep[kp/sp.blockSize] {
				keys = append(keys, kp)
			}
		}
		out[qp] = keys
	}
	return out
}

func minimaxOracleMoE(xn []float32, router, corr, gateUp, down, sGateUp, sDown []float32, cfg Config, sp minimaxOracleSpec) []float32 {
	H, I, E := cfg.HiddenSize, cfg.IntermediateSize, cfg.NumExperts
	sharedI := cfg.SharedIntermediateSize

	logits := cpuOracleMatVec(router, xn, E, H)
	raw := make([]float32, E)
	choice := make([]float32, E)
	for e := range logits {
		raw[e] = minimaxOracleSigmoid(logits[e])
		choice[e] = raw[e] + corr[e]
	}
	rank := choice
	if !sp.selectOnCorrected {
		rank = raw
	}
	order := make([]int, E)
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(i, j int) bool { return rank[order[i]] > rank[order[j]] })
	k := sp.topK
	if k > E {
		k = E
	}
	picks := order[:k]
	wts := make([]float32, k)
	var sum float32
	for i, e := range picks {
		wts[i] = raw[e]
		if sp.weightFromCorrected {
			wts[i] = choice[e]
		}
		sum += wts[i]
	}
	if sp.normTopKProb && sum != 0 {
		for i := range wts {
			wts[i] /= sum
		}
	}
	for i := range wts {
		wts[i] *= sp.routedScaling
	}

	out := make([]float32, H)
	for i, e := range picks {
		base := e * 2 * I * H
		g := cpuOracleMatVec(gateUp[base:base+I*H], xn, I, H)
		u := cpuOracleMatVec(gateUp[base+I*H:base+2*I*H], xn, I, H)
		act := minimaxOracleSwigluOAI(g, u, sp.swigluAlpha, sp.swigluLimit)
		d := cpuOracleMatVec(down[e*H*I:(e+1)*H*I], act, H, I)
		for j := 0; j < H; j++ {
			out[j] += wts[i] * d[j]
		}
	}
	if sp.sharedExpert {
		g := cpuOracleMatVec(sGateUp[:sharedI*H], xn, sharedI, H)
		u := cpuOracleMatVec(sGateUp[sharedI*H:2*sharedI*H], xn, sharedI, H)
		act := minimaxOracleSwigluOAI(g, u, sp.swigluAlpha, sp.swigluLimit)
		d := cpuOracleMatVec(sDown, act, H, sharedI)
		s := float32(1)
		if sp.sharedScaled {
			s = sp.routedScaling
		}
		for j := 0; j < H; j++ {
			out[j] += s * d[j]
		}
	}
	return out
}

func minimaxReference(t *testing.T, f *minimaxOracleFixture, ids []int, sp minimaxOracleSpec) [][]float32 {
	t.Helper()
	cfg := f.m.Cfg
	H, V := cfg.HiddenSize, cfg.VocabSize
	nH, nKV, hd := cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim
	grp := nH / nKV
	denseI := cfg.DenseIntermediateSize
	eps := float32(cfg.RMSNormEps)
	seq := len(ids)

	tensor := func(name string) []float32 { return f.tensor(t, name) }

	embed := tensor("model.embed_tokens.weight")
	x := make([][]float32, seq)
	for tt, id := range ids {
		x[tt] = append([]float32(nil), embed[id*H:(id+1)*H]...)
	}

	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		ap := p + "self_attn."

		inNorm := tensor(p + "input_layernorm.weight")
		xn := make([][]float32, seq)
		for tt := 0; tt < seq; tt++ {
			xn[tt] = minimaxOracleRMSNorm(x[tt], inNorm, eps, sp.normGain1p)
		}
		wq := tensor(ap + "q_proj.weight")
		wk := tensor(ap + "k_proj.weight")
		wv := tensor(ap + "v_proj.weight")
		wo := tensor(ap + "o_proj.weight")
		qn := tensor(ap + "q_norm.weight")
		kn := tensor(ap + "k_norm.weight")

		q := make([][]float32, seq)
		k := make([][]float32, seq)
		v := make([][]float32, seq)
		for tt := 0; tt < seq; tt++ {
			q[tt] = cpuOracleMatVec(wq, xn[tt], nH*hd, H)
			k[tt] = cpuOracleMatVec(wk, xn[tt], nKV*hd, H)
			v[tt] = cpuOracleMatVec(wv, xn[tt], nKV*hd, H)
			if sp.qkNorm {
				for h := 0; h < nH; h++ {
					copy(q[tt][h*hd:(h+1)*hd], minimaxOracleRMSNorm(q[tt][h*hd:(h+1)*hd], qn, eps, sp.normGain1p))
				}
				for h := 0; h < nKV; h++ {
					copy(k[tt][h*hd:(h+1)*hd], minimaxOracleRMSNorm(k[tt][h*hd:(h+1)*hd], kn, eps, sp.normGain1p))
				}
			}
			for h := 0; h < nH; h++ {
				minimaxOracleRope(q[tt][h*hd:(h+1)*hd], tt, sp.rotaryDim, sp.theta)
			}
			for h := 0; h < nKV; h++ {
				minimaxOracleRope(k[tt][h*hd:(h+1)*hd], tt, sp.rotaryDim, sp.theta)
			}
		}

		admitted := make([][]int, seq)
		if sp.sparse[l] {
			admitted = minimaxOracleSelect(t, f, l, xn, sp)
		} else {
			for tt := 0; tt < seq; tt++ {
				keys := make([]int, tt+1)
				for j := range keys {
					keys[j] = j
				}
				admitted[tt] = keys
			}
		}

		scale := float32(1.0 / math.Sqrt(float64(hd))) // head_dim**-0.5
		for tt := 0; tt < seq; tt++ {
			concat := make([]float32, nH*hd)
			for h := 0; h < nH; h++ {
				kvh := h / grp
				qh := q[tt][h*hd : (h+1)*hd]
				scores := make([]float32, len(admitted[tt]))
				for i, kp := range admitted[tt] {
					kh := k[kp][kvh*hd : (kvh+1)*hd]
					var s float32
					for d := 0; d < hd; d++ {
						s += qh[d] * kh[d]
					}
					scores[i] = s * scale
				}
				cpuOracleSoftmax(scores)
				o := concat[h*hd : (h+1)*hd]
				for i, kp := range admitted[tt] {
					vh := v[kp][kvh*hd : (kvh+1)*hd]
					for d := 0; d < hd; d++ {
						o[d] += scores[i] * vh[d]
					}
				}
			}
			out := cpuOracleMatVec(wo, concat, H, nH*hd)
			for i := 0; i < H; i++ {
				x[tt][i] += out[i]
			}
		}

		postNorm := tensor(p + "post_attention_layernorm.weight")
		xm := make([][]float32, seq)
		for tt := 0; tt < seq; tt++ {
			xm[tt] = minimaxOracleRMSNorm(x[tt], postNorm, eps, sp.normGain1p)
		}
		if sp.moe[l] {
			router := tensor(p + "mlp.gate.weight")
			corr := tensor(p + "mlp.gate.e_score_correction_bias")
			gateUp := tensor(p + "mlp.experts.gate_up_proj.weight")
			down := tensor(p + "mlp.experts.down_proj.weight")
			sGateUp := tensor(p + "mlp.shared_experts.gate_up_proj.weight")
			sDown := tensor(p + "mlp.shared_experts.down_proj.weight")
			for tt := 0; tt < seq; tt++ {
				d := minimaxOracleMoE(xm[tt], router, corr, gateUp, down, sGateUp, sDown, cfg, sp)
				for i := 0; i < H; i++ {
					x[tt][i] += d[i]
				}
			}
		} else {
			wg := tensor(p + "mlp.gate_proj.weight")
			wu := tensor(p + "mlp.up_proj.weight")
			wd := tensor(p + "mlp.down_proj.weight")
			for tt := 0; tt < seq; tt++ {
				g := cpuOracleMatVec(wg, xm[tt], denseI, H)
				u := cpuOracleMatVec(wu, xm[tt], denseI, H)
				var act []float32
				if sp.denseOAI {
					act = minimaxOracleSwigluOAI(g, u, sp.swigluAlpha, sp.swigluLimit)
				} else {
					act = make([]float32, denseI)
					for i := 0; i < denseI; i++ {
						act[i] = cpuOracleSilu(g[i]) * u[i]
					}
				}
				d := cpuOracleMatVec(wd, act, H, denseI)
				for i := 0; i < H; i++ {
					x[tt][i] += d[i]
				}
			}
		}
	}

	finalNorm := tensor("model.norm.weight")
	head := tensor("lm_head.weight") // tie_word_embeddings = false
	logits := make([][]float32, seq)
	for tt := 0; tt < seq; tt++ {
		xf := minimaxOracleRMSNorm(x[tt], finalNorm, eps, sp.normGain1p)
		logits[tt] = cpuOracleMatVec(head, xf, V, H)
	}
	return logits
}

var minimaxOracleIDs = []int{3, 17, 5, 23, 41, 2, 19, 7, 31}

func TestMiniMaxCPUNumericOracle(t *testing.T) {
	f := newMinimaxOracleFixture(t)
	cfg := f.m.Cfg

	if !cfg.isMiniMaxSparseAttn() {
		t.Fatal("minimax fixture did not derive isMiniMaxSparseAttn")
	}
	if !cfg.NormGain1p {
		t.Fatal("minimax derived NormGain1p = false, want true (MiniMaxM3VLRMSNorm is output*(1+weight))")
	}
	if !cfg.QKNorm {
		t.Fatal("minimax derived QKNorm = false, want true (M3 layers carry per-head q_norm/k_norm)")
	}
	if !cfg.NormTopKProb {
		t.Fatal("minimax derived NormTopKProb = false, want true (the router always renormalizes top-k)")
	}
	if cfg.NSharedExperts != 1 {
		t.Fatalf("minimax derived NSharedExperts = %d, want 1", cfg.NSharedExperts)
	}
	if cfg.BlockTopology != PreNorm {
		t.Fatalf("minimax derived topology = %v, want PreNorm", cfg.BlockTopology)
	}
	if cfg.rotaryDim() != f.sp.rotaryDim {
		t.Fatalf("minimax derived rotaryDim = %d, want %d", cfg.rotaryDim(), f.sp.rotaryDim)
	}
	for l := 0; l < cfg.NumLayers; l++ {
		if got, want := cfg.isMSALayer(l), f.sp.sparse[l]; got != want {
			t.Fatalf("layer %d isMSALayer = %v, want %v", l, got, want)
		}
		ffn := f.m.ffnForLayer(l)
		if f.sp.moe[l] {
			if _, ok := ffn.(minimaxMoeFFN); !ok {
				t.Fatalf("layer %d ffn = %T, want minimaxMoeFFN", l, ffn)
			}
		} else if _, ok := ffn.(minimaxDenseFFN); !ok {
			t.Fatalf("layer %d ffn = %T, want minimaxDenseFFN", l, ffn)
		}
	}
	if !f.m.has(layerName(1, "mlp.experts.0.gate_proj.weight")) {
		t.Fatal("batched experts were not split — splitBatchedMoEExperts is not under test")
	}
	if !f.m.has(layerName(1, "mlp.shared_experts.gate_proj.weight")) {
		t.Fatal("fused shared expert was not split — materializeMiniMaxSharedExperts is not under test")
	}

	ids := minimaxOracleIDs
	ref := minimaxReference(t, f, ids, f.sp)

	act := f.m.Forward(ids)
	for tt := range ids {
		if d := cpuOracleMaxAbsDiff(act.Logits[tt], ref[tt]); d > cpuOracleTol {
			t.Errorf("Forward logits pos %d: max|delta| vs reference = %.3e (tol %.0e)", tt, d, cpuOracleTol)
		}
	}

	s := f.m.NewSession()
	pf := s.Prefill(ids)
	if d := cpuOracleMaxAbsDiff(pf, ref[len(ids)-1]); d > cpuOracleTol {
		t.Errorf("Prefill last logits: max|delta| vs reference = %.3e (tol %.0e)", d, cpuOracleTol)
	}
	next := 11
	st := s.Step(next)
	extRef := minimaxReference(t, f, append(append([]int(nil), ids...), next), f.sp)
	if d := cpuOracleMaxAbsDiff(st, extRef[len(ids)]); d > cpuOracleTol {
		t.Errorf("Step logits: max|delta| vs reference = %.3e (tol %.0e)", d, cpuOracleTol)
	}
}

func TestMiniMaxCPUNumericOracleSparsityIsNonVacuous(t *testing.T) {
	f := newMinimaxOracleFixture(t)
	cfg := f.m.Cfg
	H := cfg.HiddenSize
	eps := float32(cfg.RMSNormEps)
	ids := minimaxOracleIDs

	embed := f.tensor(t, "model.embed_tokens.weight")
	inNorm := f.tensor(t, layerPrefix(1)+"input_layernorm.weight")
	xn := make([][]float32, len(ids))
	for tt, id := range ids {
		xn[tt] = minimaxOracleRMSNorm(embed[id*H:(id+1)*H], inNorm, eps, f.sp.normGain1p)
	}
	sel := minimaxOracleSelect(t, f, 1, xn, f.sp)

	strict := 0
	for tt := range ids {
		if len(sel[tt]) == 0 {
			t.Fatalf("query %d admitted no keys", tt)
		}
		if sel[tt][len(sel[tt])-1] != tt {
			t.Errorf("query %d does not admit its own position (always-on local window is broken): %v", tt, sel[tt])
		}
		if len(sel[tt]) < tt+1 {
			strict++
		}
	}
	if strict == 0 {
		t.Fatalf("no query pruned any causal key at seq=%d, block=%d, topk=%d, local=%d — the sparse path is vacuous here",
			len(ids), f.sp.blockSize, f.sp.topKBlocks, f.sp.localBlocks)
	}
}

func minimaxOracleAssertAxisLive(t *testing.T, f *minimaxOracleFixture, base [][]float32, wrong minimaxOracleSpec, axis string) {
	t.Helper()
	alt := minimaxReference(t, f, minimaxOracleIDs, wrong)
	var worst float64
	for tt := range minimaxOracleIDs {
		if d := cpuOracleMaxAbsDiff(base[tt], alt[tt]); d > worst {
			worst = d
		}
	}
	if worst <= cpuOracleTol {
		t.Errorf("axis %q is inert in this fixture (max|delta| = %.3e <= tol %.0e): the oracle would stay green with that axis wrong",
			axis, worst, cpuOracleTol)
	}
}

func TestMiniMaxCPUNumericOracleAxesAreLive(t *testing.T) {
	f := newMinimaxOracleFixture(t)
	base := minimaxReference(t, f, minimaxOracleIDs, f.sp)

	mut := func(fn func(s *minimaxOracleSpec)) minimaxOracleSpec {
		s := f.sp
		s.sparse = append([]bool(nil), f.sp.sparse...)
		s.moe = append([]bool(nil), f.sp.moe...)
		fn(&s)
		return s
	}

	for _, tc := range []struct {
		axis string
		spec minimaxOracleSpec
	}{
		{"gemma (1+w) norm gain", mut(func(s *minimaxOracleSpec) { s.normGain1p = false })},
		{"per-head qk-norm", mut(func(s *minimaxOracleSpec) { s.qkNorm = false })},
		{"partial rotary width", mut(func(s *minimaxOracleSpec) { s.rotaryDim = 8 })},
		{"index_block_size", mut(func(s *minimaxOracleSpec) { s.blockSize = 4 })},
		{"index_topk_blocks", mut(func(s *minimaxOracleSpec) { s.topKBlocks = 64 })},
		{"index_local_blocks", mut(func(s *minimaxOracleSpec) { s.localBlocks = 0 })},
		{"block max-pool", mut(func(s *minimaxOracleSpec) { s.blockPoolMax = false })},
		{"MSA layer dispatch", mut(func(s *minimaxOracleSpec) { s.sparse[1], s.sparse[2] = false, false })},
		{"swiglu_limit clamp", mut(func(s *minimaxOracleSpec) { s.swigluLimit = 0 })},
		{"swiglu_alpha", mut(func(s *minimaxOracleSpec) { s.swigluAlpha = 1.702 })},
		{"dense layer OAI gate", mut(func(s *minimaxOracleSpec) { s.denseOAI = false })},
		{"norm_topk_prob", mut(func(s *minimaxOracleSpec) { s.normTopKProb = false })},
		{"routed_scaling_factor", mut(func(s *minimaxOracleSpec) { s.routedScaling = 1 })},
		{"e_score_correction_bias selects", mut(func(s *minimaxOracleSpec) { s.selectOnCorrected = false })},
		{"router weight is the RAW sigmoid", mut(func(s *minimaxOracleSpec) { s.weightFromCorrected = true })},
		{"shared expert present", mut(func(s *minimaxOracleSpec) { s.sharedExpert = false })},
		{"shared expert is UNSCALED", mut(func(s *minimaxOracleSpec) { s.sharedScaled = true })},
	} {
		t.Run(tc.axis, func(t *testing.T) {
			minimaxOracleAssertAxisLive(t, f, base, tc.spec, tc.axis)
		})
	}
}

func TestMiniMaxCPUNumericOracleIsSensitive(t *testing.T) {
	const H = 24 // minimaxOracleCfg().HiddenSize, i.e. the row stride of a [*, H] weight
	for _, tc := range []struct {
		name   string
		tensor string
		elem   int
		delta  float32
	}{
		{"embed_tokens", "model.embed_tokens.weight", 3 * H, 0.5},
		{"lm_head", "lm_head.weight", 0, 0.5},
		{"final_norm", "model.norm.weight", 0, 0.5},
		{"l0_input_layernorm", layerPrefix(0) + "input_layernorm.weight", 0, 0.5},
		{"l0_q_proj", layerPrefix(0) + "self_attn.q_proj.weight", 0, 0.5},
		{"l0_k_proj", layerPrefix(0) + "self_attn.k_proj.weight", 0, 0.5},
		{"l0_v_proj", layerPrefix(0) + "self_attn.v_proj.weight", 0, 0.5},
		{"l0_o_proj", layerPrefix(0) + "self_attn.o_proj.weight", 0, 0.5},
		{"l0_q_norm", layerPrefix(0) + "self_attn.q_norm.weight", 0, 0.5},
		{"l0_k_norm", layerPrefix(0) + "self_attn.k_norm.weight", 0, 0.5},
		{"l0_post_attention_layernorm", layerPrefix(0) + "post_attention_layernorm.weight", 0, 0.5},
		{"l0_dense_gate_proj", layerPrefix(0) + "mlp.gate_proj.weight", 0, 0.5},
		{"l0_dense_up_proj", layerPrefix(0) + "mlp.up_proj.weight", 0, 0.5},
		{"l0_dense_down_proj", layerPrefix(0) + "mlp.down_proj.weight", 0, 0.5},
		{"l1_indexer_q_proj", layerPrefix(1) + "self_attn.indexer.q_proj.weight", 2 * H, 4},
		{"l1_indexer_k_proj", layerPrefix(1) + "self_attn.indexer.k_proj.weight", 0, 4},
		{"l1_indexer_q_norm", layerPrefix(1) + "self_attn.indexer.q_norm.weight", 0, 4},
		{"l1_indexer_k_norm", layerPrefix(1) + "self_attn.indexer.k_norm.weight", 0, 4},
		{"l1_router", layerPrefix(1) + "mlp.gate.weight", 0, 4},
		{"l1_router_correction_bias", layerPrefix(1) + "mlp.gate.e_score_correction_bias", 0, 4},
		{"l1_experts_gate_up_proj", layerPrefix(1) + "mlp.experts.gate_up_proj.weight", 0, 0.5},
		{"l1_experts_down_proj", layerPrefix(1) + "mlp.experts.down_proj.weight", 0, 0.5},
		{"l1_shared_gate_up_proj", layerPrefix(1) + "mlp.shared_experts.gate_up_proj.weight", 0, 0.5},
		{"l1_shared_down_proj", layerPrefix(1) + "mlp.shared_experts.down_proj.weight", 0, 0.5},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := newMinimaxOracleFixture(t)
			ids := minimaxOracleIDs
			ref := minimaxReference(t, f, ids, f.sp)

			base, ok := f.off[tc.tensor]
			if !ok {
				t.Fatalf("fixture tensor %q missing", tc.tensor)
			}
			if tc.elem >= f.n[tc.tensor] {
				t.Fatalf("probe element %d out of range for %q (%d elements)", tc.elem, tc.tensor, f.n[tc.tensor])
			}
			off := base + tc.elem
			orig := math.Float32frombits(binary.LittleEndian.Uint32(f.m.raw[off*4:]))
			binary.LittleEndian.PutUint32(f.m.raw[off*4:], math.Float32bits(orig+tc.delta))

			act := f.m.Forward(ids)
			var worst float64
			for tt := range ids {
				if d := cpuOracleMaxAbsDiff(act.Logits[tt], ref[tt]); d > worst {
					worst = d
				}
			}
			if worst <= cpuOracleTol {
				t.Fatalf("perturbed fixture still within tolerance (max|delta|=%.3e) — the oracle is vacuous for role %s", worst, tc.tensor)
			}
		})
	}
}
