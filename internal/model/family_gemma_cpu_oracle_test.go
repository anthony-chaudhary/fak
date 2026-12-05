package model

import (
	"encoding/binary"
	"math"
	"testing"
)

func gemmaOracleRMSNorm(x, w []float32, eps float32) []float32 {
	var ss float32
	for _, v := range x {
		ss += v * v
	}
	inv := float32(1.0 / math.Sqrt(float64(ss/float32(len(x))+eps)))
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = v * inv * (1 + w[i])
	}
	return out
}

func gemmaOracleGeluTanh(z float32) float32 {
	z64 := float64(z)
	inner := math.Sqrt(2/math.Pi) * (z64 + 0.044715*z64*z64*z64)
	return float32(0.5 * z64 * (1 + math.Tanh(inner)))
}

func gemmaOracleSoftcap(z, c float32) float32 {
	if c <= 0 {
		return z
	}
	return c * float32(math.Tanh(float64(z/c)))
}

type gemmaOracleSpec struct {
	layers     int
	pattern    int
	window     int
	localTheta float64
	fullTheta  float64
	qpas       int
	attnCap    float32
	logitCap   float32
	qkNorm     bool
}

func (s gemmaOracleSpec) isSliding(l int) bool { return (l+1)%s.pattern != 0 }

func (s gemmaOracleSpec) windowFor(l int) int {
	if s.isSliding(l) {
		return s.window
	}
	return -1
}

func (s gemmaOracleSpec) thetaFor(l int) float64 {
	if s.isSliding(l) {
		return s.localTheta
	}
	return s.fullTheta
}

var gemmaOracleIDs = []int{3, 17, 5, 23, 41, 2, 19}

func gemma2OracleCfg() Config {
	return Config{
		HiddenSize:         24,
		NumLayers:          4,
		NumHeads:           4,
		NumKVHeads:         2,
		HeadDim:            8,
		IntermediateSize:   40,
		VocabSize:          53,
		ModelType:          "gemma2",
		Architectures:      []string{"Gemma2ForCausalLM"},
		HiddenActivation:   "gelu_pytorch_tanh",
		RMSNormEps:         1e-6,
		RopeTheta:          10000,
		QueryPreAttnScalar: 12,
		AttnSoftcap:        0.4,
		LogitSoftcap:       0.5,
		TieWordEmbeddings:  true,
	}
}

func gemma3OracleCfg() Config {
	return Config{
		HiddenSize:           24,
		NumLayers:            6,
		NumHeads:             4,
		NumKVHeads:           2,
		HeadDim:              8,
		IntermediateSize:     40,
		VocabSize:            53,
		ModelType:            "gemma3",
		Architectures:        []string{"Gemma3ForCausalLM"},
		HiddenActivation:     "gelu_pytorch_tanh",
		RMSNormEps:           1e-6,
		RopeTheta:            1000000,
		RopeLocalBaseFreq:    10000,
		SlidingWindowPattern: 6,
		QueryPreAttnScalar:   18,
		TieWordEmbeddings:    true,
	}
}

const gemmaOracleWindow = 3

func gemmaOracleSpecFor(gemma3 bool) gemmaOracleSpec {
	if gemma3 {
		return gemmaOracleSpec{
			layers:     6,
			pattern:    6, // 5 local : 1 global; layer 5 is the global one
			window:     gemmaOracleWindow,
			localTheta: 10000,
			fullTheta:  1000000,
			qpas:       18,
			qkNorm:     true,
		}
	}
	return gemmaOracleSpec{
		layers:     4,
		pattern:    2, // is_sliding = not bool(layer_idx % 2): even sliding, ODD full
		window:     gemmaOracleWindow,
		localTheta: 10000,
		fullTheta:  10000, // Gemma2 has ONE rope base for both regimes
		qpas:       12,
		attnCap:    0.4,
		logitCap:   0.5,
	}
}

func newGemmaOracleModel(t *testing.T, gemma3 bool) *Model {
	t.Helper()
	cfg := gemma2OracleCfg()
	if gemma3 {
		cfg = gemma3OracleCfg()
	}
	window := gemmaOracleWindow
	if err := cfg.deriveConfigAxes(configJSONHints{SlidingWindow: &window}); err != nil {
		t.Fatalf("deriveConfigAxes: %v", err)
	}
	nH, nKV, hd := cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim
	H, I, V := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize

	type ts = synthTensor
	var tensors []ts
	tensors = append(tensors, ts{"model.embed_tokens.weight", []int{V, H}})
	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		tensors = append(tensors,
			ts{p + "input_layernorm.weight", []int{H}},
			ts{p + "self_attn.q_proj.weight", []int{nH * hd, H}},
			ts{p + "self_attn.k_proj.weight", []int{nKV * hd, H}},
			ts{p + "self_attn.v_proj.weight", []int{nKV * hd, H}},
			ts{p + "self_attn.o_proj.weight", []int{H, nH * hd}},
		)
		if gemma3 {
			tensors = append(tensors,
				ts{p + "self_attn.q_norm.weight", []int{hd}},
				ts{p + "self_attn.k_norm.weight", []int{hd}},
			)
		}
		tensors = append(tensors,
			ts{p + "post_attention_layernorm.weight", []int{H}},
			ts{p + "pre_feedforward_layernorm.weight", []int{H}},
			ts{p + "post_feedforward_layernorm.weight", []int{H}},
			ts{p + "mlp.gate_proj.weight", []int{I, H}},
			ts{p + "mlp.up_proj.weight", []int{I, H}},
			ts{p + "mlp.down_proj.weight", []int{H, I}},
		)
	}
	tensors = append(tensors, ts{"model.norm.weight", []int{H}})

	man, raw := synthBuildRaw(tensors, func(name string, next func() float32) float32 {
		if isCPUOracleNormWeight(name) {
			return 0.25 * next() // (1+w) lands in (0.75, 1.25): non-unit, distinct, well-conditioned
		}
		return synthMatmulFill(name, next)
	})

	m, err := newModel(cfg, man, raw)
	if err != nil {
		t.Fatalf("newModel: %v", err)
	}
	return m
}

func gemmaReference(t *testing.T, m *Model, ids []int, spec gemmaOracleSpec) [][]float32 {
	t.Helper()
	cfg := m.Cfg
	H, I, V := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize
	nH, nKV, hd := cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim
	grp := nH / nKV
	eps := float32(cfg.RMSNormEps)
	seq := len(ids)

	embed := cpuOracleTensor(t, m, "model.embed_tokens.weight")
	normalizer := float32(math.Sqrt(float64(H)))
	x := make([][]float32, seq)
	for tt, id := range ids {
		x[tt] = append([]float32(nil), embed[id*H:(id+1)*H]...)
		for i := range x[tt] {
			x[tt][i] *= normalizer
		}
	}

	scale := float32(1.0 / math.Sqrt(float64(spec.qpas)))

	for l := 0; l < spec.layers; l++ {
		p := layerPrefix(l)
		inLN := cpuOracleTensor(t, m, p+"input_layernorm.weight")
		wq := cpuOracleTensor(t, m, p+"self_attn.q_proj.weight")
		wk := cpuOracleTensor(t, m, p+"self_attn.k_proj.weight")
		wv := cpuOracleTensor(t, m, p+"self_attn.v_proj.weight")
		wo := cpuOracleTensor(t, m, p+"self_attn.o_proj.weight")
		postAttnLN := cpuOracleTensor(t, m, p+"post_attention_layernorm.weight")
		preFFLN := cpuOracleTensor(t, m, p+"pre_feedforward_layernorm.weight")
		postFFLN := cpuOracleTensor(t, m, p+"post_feedforward_layernorm.weight")
		wg := cpuOracleTensor(t, m, p+"mlp.gate_proj.weight")
		wu := cpuOracleTensor(t, m, p+"mlp.up_proj.weight")
		wd := cpuOracleTensor(t, m, p+"mlp.down_proj.weight")

		theta := spec.thetaFor(l)
		W := spec.windowFor(l)

		q := make([][]float32, seq)
		k := make([][]float32, seq)
		v := make([][]float32, seq)
		for tt := 0; tt < seq; tt++ {
			xn := gemmaOracleRMSNorm(x[tt], inLN, eps)
			q[tt] = cpuOracleMatVec(wq, xn, nH*hd, H)
			k[tt] = cpuOracleMatVec(wk, xn, nKV*hd, H)
			v[tt] = cpuOracleMatVec(wv, xn, nKV*hd, H)
			if spec.qkNorm {
				qnw := cpuOracleTensor(t, m, p+"self_attn.q_norm.weight")
				knw := cpuOracleTensor(t, m, p+"self_attn.k_norm.weight")
				for h := 0; h < nH; h++ {
					copy(q[tt][h*hd:(h+1)*hd], gemmaOracleRMSNorm(q[tt][h*hd:(h+1)*hd], qnw, eps))
				}
				for h := 0; h < nKV; h++ {
					copy(k[tt][h*hd:(h+1)*hd], gemmaOracleRMSNorm(k[tt][h*hd:(h+1)*hd], knw, eps))
				}
			}
			for h := 0; h < nH; h++ {
				cpuOracleRope(q[tt][h*hd:(h+1)*hd], tt, hd, theta)
			}
			for h := 0; h < nKV; h++ {
				cpuOracleRope(k[tt][h*hd:(h+1)*hd], tt, hd, theta)
			}
		}
		for tt := 0; tt < seq; tt++ {
			lo := 0
			if W >= 0 {
				if lo = tt - W + 1; lo < 0 {
					lo = 0
				}
			}
			concat := make([]float32, nH*hd)
			for h := 0; h < nH; h++ {
				kvh := h / grp
				qh := q[tt][h*hd : (h+1)*hd]
				scores := make([]float32, tt+1-lo)
				for j := lo; j <= tt; j++ {
					kh := k[j][kvh*hd : (kvh+1)*hd]
					var s float32
					for d := 0; d < hd; d++ {
						s += qh[d] * kh[d]
					}
					scores[j-lo] = gemmaOracleSoftcap(s*scale, spec.attnCap)
				}
				cpuOracleSoftmax(scores)
				o := concat[h*hd : (h+1)*hd]
				for j := lo; j <= tt; j++ {
					vh := v[j][kvh*hd : (kvh+1)*hd]
					for d := 0; d < hd; d++ {
						o[d] += scores[j-lo] * vh[d]
					}
				}
			}
			attnOut := cpuOracleMatVec(wo, concat, H, nH*hd)
			nout := gemmaOracleRMSNorm(attnOut, postAttnLN, eps)
			for i := 0; i < H; i++ {
				x[tt][i] += nout[i]
			}
		}

		for tt := 0; tt < seq; tt++ {
			xn := gemmaOracleRMSNorm(x[tt], preFFLN, eps)
			gate := cpuOracleMatVec(wg, xn, I, H)
			up := cpuOracleMatVec(wu, xn, I, H)
			for i := 0; i < I; i++ {
				gate[i] = gemmaOracleGeluTanh(gate[i]) * up[i]
			}
			mlpOut := cpuOracleMatVec(wd, gate, H, I)
			nout := gemmaOracleRMSNorm(mlpOut, postFFLN, eps)
			for i := 0; i < H; i++ {
				x[tt][i] += nout[i]
			}
		}
	}

	norm := cpuOracleTensor(t, m, "model.norm.weight")
	logits := make([][]float32, seq)
	for tt := 0; tt < seq; tt++ {
		xf := gemmaOracleRMSNorm(x[tt], norm, eps)
		row := cpuOracleMatVec(embed, xf, V, H) // tied head: logits = E @ xf
		for i := range row {
			row[i] = gemmaOracleSoftcap(row[i], spec.logitCap)
		}
		logits[tt] = row
	}
	return logits
}

func gemmaOracleAssertDerivedAxes(t *testing.T, cfg Config, spec gemmaOracleSpec) {
	t.Helper()
	if cfg.BlockTopology != SandwichNorm {
		t.Fatalf("derived topology = %v, want SandwichNorm", cfg.BlockTopology)
	}
	if !cfg.NormGain1p {
		t.Fatal("derived NormGain1p = false, want true (Gemma RMSNorm scales by 1+weight)")
	}
	if !cfg.ActGeluTanh {
		t.Fatal("derived ActGeluTanh = false, want true (hidden_activation gelu_pytorch_tanh)")
	}
	if want := math.Sqrt(float64(cfg.HiddenSize)); cfg.EmbedScale != want {
		t.Fatalf("derived EmbedScale = %v, want sqrt(hidden_size) = %v", cfg.EmbedScale, want)
	}
	if cfg.QKNorm != spec.qkNorm {
		t.Fatalf("derived QKNorm = %v, want %v", cfg.QKNorm, spec.qkNorm)
	}
	for l := 0; l < spec.layers; l++ {
		if got, want := cfg.windowForLayer(l), spec.windowFor(l); got != want {
			t.Errorf("layer %d: derived window = %d, want %d (HF cadence: layer %d is %s)",
				l, got, want, l, map[bool]string{true: "sliding_attention", false: "full_attention"}[spec.isSliding(l)])
		}
		if got, want := cfg.ropeThetaForLayer(l), spec.thetaFor(l); got != want {
			t.Errorf("layer %d: derived rope theta = %v, want %v", l, got, want)
		}
	}
}

func runGemmaOracle(t *testing.T, gemma3 bool) {
	t.Helper()
	m := newGemmaOracleModel(t, gemma3)
	spec := gemmaOracleSpecFor(gemma3)
	gemmaOracleAssertDerivedAxes(t, m.Cfg, spec)

	ids := gemmaOracleIDs
	ref := gemmaReference(t, m, ids, spec)

	act := m.Forward(ids)
	for tt := range ids {
		if d := cpuOracleMaxAbsDiff(act.Logits[tt], ref[tt]); d > cpuOracleTol {
			t.Errorf("Forward logits pos %d: max|delta| vs reference = %.3e (tol %.0e)", tt, d, cpuOracleTol)
		}
	}

	s := m.NewSession()
	pf := s.Prefill(ids)
	if d := cpuOracleMaxAbsDiff(pf, ref[len(ids)-1]); d > cpuOracleTol {
		t.Errorf("Prefill last logits: max|delta| vs reference = %.3e (tol %.0e)", d, cpuOracleTol)
	}
	next := 11
	st := s.Step(next)
	extRef := gemmaReference(t, m, append(append([]int(nil), ids...), next), spec)
	if d := cpuOracleMaxAbsDiff(st, extRef[len(ids)]); d > cpuOracleTol {
		t.Errorf("Step logits: max|delta| vs reference = %.3e (tol %.0e)", d, cpuOracleTol)
	}
}

func TestGemmaCPUNumericOracle(t *testing.T) {
	for _, lineage := range []struct {
		name   string
		gemma3 bool
	}{
		{"gemma2", false},
		{"gemma3", true},
	} {
		t.Run(lineage.name, func(t *testing.T) { runGemmaOracle(t, lineage.gemma3) })
	}
}

func gemmaOracleAssertAxisLive(t *testing.T, m *Model, base [][]float32, wrong gemmaOracleSpec, axis string) {
	t.Helper()
	alt := gemmaReference(t, m, gemmaOracleIDs, wrong)
	var worst float64
	for tt := range gemmaOracleIDs {
		if d := cpuOracleMaxAbsDiff(base[tt], alt[tt]); d > worst {
			worst = d
		}
	}
	if worst <= cpuOracleTol {
		t.Errorf("axis %q is inert in this fixture (max|delta| = %.3e <= tol %.0e): the oracle would stay green with that axis wrong",
			axis, worst, cpuOracleTol)
	}
}

func TestGemmaCPUNumericOracleAxesAreLive(t *testing.T) {
	t.Run("gemma2", func(t *testing.T) {
		m := newGemmaOracleModel(t, false)
		spec := gemmaOracleSpecFor(false)
		base := gemmaReference(t, m, gemmaOracleIDs, spec)

		allSliding := spec
		allSliding.pattern = spec.layers + 1
		gemmaOracleAssertAxisLive(t, m, base, allSliding, "gemma2 local/global alternation")

		noWindow := spec
		noWindow.window = -1
		gemmaOracleAssertAxisLive(t, m, base, noWindow, "gemma2 sliding window")

		noAttnCap := spec
		noAttnCap.attnCap = 0
		gemmaOracleAssertAxisLive(t, m, base, noAttnCap, "attn_logit_softcapping")

		noLogitCap := spec
		noLogitCap.logitCap = 0
		gemmaOracleAssertAxisLive(t, m, base, noLogitCap, "final_logit_softcapping")

		headDimScale := spec
		headDimScale.qpas = m.Cfg.HeadDim
		gemmaOracleAssertAxisLive(t, m, base, headDimScale, "query_pre_attn_scalar")
	})

	t.Run("gemma3", func(t *testing.T) {
		m := newGemmaOracleModel(t, true)
		spec := gemmaOracleSpecFor(true)
		base := gemmaReference(t, m, gemmaOracleIDs, spec)

		allSliding := spec
		allSliding.pattern = spec.layers + 1
		gemmaOracleAssertAxisLive(t, m, base, allSliding, "gemma3 5:1 local/global cadence")

		oneTheta := spec
		oneTheta.localTheta = spec.fullTheta
		gemmaOracleAssertAxisLive(t, m, base, oneTheta, "rope_local_base_freq vs rope_theta")

		noQKNorm := spec
		noQKNorm.qkNorm = false
		gemmaOracleAssertAxisLive(t, m, base, noQKNorm, "gemma3 per-head qk-norm")

		headDimScale := spec
		headDimScale.qpas = m.Cfg.HeadDim
		gemmaOracleAssertAxisLive(t, m, base, headDimScale, "query_pre_attn_scalar")
	})
}

func TestGemmaCPUNumericOracleIsSensitive(t *testing.T) {
	for _, tc := range []struct {
		name   string
		gemma3 bool
		tensor string
	}{
		{"input_layernorm", false, "model.layers.0.input_layernorm.weight"},
		{"post_attention_layernorm", false, "model.layers.0.post_attention_layernorm.weight"},
		{"pre_feedforward_layernorm", false, "model.layers.0.pre_feedforward_layernorm.weight"},
		{"post_feedforward_layernorm", false, "model.layers.0.post_feedforward_layernorm.weight"},
		{"final_norm", false, "model.norm.weight"},
		{"tied_head_embed", false, "model.embed_tokens.weight"},
		{"o_proj", false, "model.layers.0.self_attn.o_proj.weight"},
		{"gemma3_q_norm", true, "model.layers.0.self_attn.q_norm.weight"},
		{"gemma3_k_norm", true, "model.layers.0.self_attn.k_norm.weight"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := newGemmaOracleModel(t, tc.gemma3)
			spec := gemmaOracleSpecFor(tc.gemma3)
			ids := gemmaOracleIDs
			ref := gemmaReference(t, m, ids, spec)

			meta, ok := m.manifest[tc.tensor]
			if !ok {
				t.Fatalf("fixture tensor %q missing", tc.tensor)
			}
			orig := math.Float32frombits(binary.LittleEndian.Uint32(m.raw[meta.Offset:]))
			binary.LittleEndian.PutUint32(m.raw[meta.Offset:], math.Float32bits(orig+0.5))

			act := m.Forward(ids)
			var worst float64
			for tt := range ids {
				if d := cpuOracleMaxAbsDiff(act.Logits[tt], ref[tt]); d > worst {
					worst = d
				}
			}
			if worst <= cpuOracleTol {
				t.Fatalf("perturbed fixture still within tolerance (max|delta|=%.3e) — the oracle is vacuous", worst)
			}
		})
	}
}
