package model

import (
	"encoding/binary"
	"math"
	"testing"
)

func cohereOracleLayerNorm(x, w []float32, eps float32) []float32 {
	var mean float32
	for _, v := range x {
		mean += v
	}
	mean /= float32(len(x))
	var ss float32
	for _, v := range x {
		d := v - mean
		ss += d * d
	}
	inv := float32(1.0 / math.Sqrt(float64(ss/float32(len(x))+eps)))
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = (v - mean) * inv * w[i]
	}
	return out
}

func cohereOracleRopeInterleaved(hv []float32, pos, hd int, theta float64) {
	for j := 0; j < hd/2; j++ {
		angle := float64(pos) / math.Pow(theta, float64(2*j)/float64(hd))
		c, s := float32(math.Cos(angle)), float32(math.Sin(angle))
		a, b := hv[2*j], hv[2*j+1]
		hv[2*j] = a*c - b*s
		hv[2*j+1] = b*c + a*s
	}
}

func cohereOracleQKNorm(hv, w []float32, nHeads, hd int, eps float32) {
	for h := 0; h < nHeads; h++ {
		head := hv[h*hd : (h+1)*hd]
		copy(head, cohereOracleLayerNorm(head, w[h*hd:(h+1)*hd], eps))
	}
}

func cohereOracleCfg(qkNorm bool) Config {
	return Config{
		HiddenSize:        24,
		NumLayers:         3,
		NumHeads:          4,
		NumKVHeads:        2,
		HeadDim:           8,
		IntermediateSize:  40,
		VocabSize:         53,
		ModelType:         "cohere",
		Architectures:     []string{"CohereForCausalLM"},
		HiddenAct:         "silu",
		RMSNormEps:        1e-5, // HF layer_norm_eps
		RopeTheta:         10000,
		TieWordEmbeddings: true,
		QKNorm:            qkNorm, // HF use_qk_norm (Command-R+ sets it)
	}
}

func cohereOracleTensors(cfg Config) []synthTensor {
	nH, nKV, hd := cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim
	H, I, V := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize
	type ts = synthTensor
	out := []ts{{"model.embed_tokens.weight", []int{V, H}}}
	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		out = append(out,
			ts{p + "input_layernorm.weight", []int{H}}, // the ONE norm; no bias, no MLP norm
			ts{p + "self_attn.q_proj.weight", []int{nH * hd, H}},
			ts{p + "self_attn.k_proj.weight", []int{nKV * hd, H}},
			ts{p + "self_attn.v_proj.weight", []int{nKV * hd, H}},
			ts{p + "self_attn.o_proj.weight", []int{H, nH * hd}},
		)
		if cfg.QKNorm {
			out = append(out,
				ts{p + "self_attn.q_norm.weight", []int{nH, hd}},
				ts{p + "self_attn.k_norm.weight", []int{nKV, hd}},
			)
		}
		out = append(out,
			ts{p + "mlp.gate_proj.weight", []int{I, H}},
			ts{p + "mlp.up_proj.weight", []int{I, H}},
			ts{p + "mlp.down_proj.weight", []int{H, I}},
		)
	}
	return append(out, ts{"model.norm.weight", []int{H}})
}

func newCohereOracleModel(t *testing.T, qkNorm bool) (*Model, []byte) {
	t.Helper()
	cfg := cohereOracleCfg(qkNorm)
	if err := cfg.deriveConfigAxes(configJSONHints{}); err != nil {
		t.Fatalf("deriveConfigAxes: %v", err)
	}
	man, raw := synthBuildRaw(cohereOracleTensors(cfg), func(name string, next func() float32) float32 {
		if isCPUOracleNormWeight(name) {
			return 1 + 0.25*next() // distinct NON-UNIT gains, well-conditioned
		}
		return synthMatmulFill(name, next)
	})
	hf := append([]byte(nil), raw...)
	m, err := newHFCheckpointModel(cfg, man, raw)
	if err != nil {
		t.Fatalf("newHFCheckpointModel(cohere fixture): %v", err)
	}
	return m, hf
}

func cohereReference(t *testing.T, m *Model, hf []byte, ids []int) [][]float32 {
	t.Helper()
	cfg := m.Cfg
	H, I, V := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize
	nH, nKV, hd := cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim
	grp := nH / nKV
	eps := float32(cfg.RMSNormEps)
	theta := cfg.RopeTheta
	seq := len(ids)
	qkNorm := cfg.QKNorm

	tensor := func(name string) []float32 {
		t.Helper()
		meta, ok := m.manifest[name]
		if !ok {
			t.Fatalf("fixture tensor %q missing from manifest", name)
		}
		n := meta.Nbytes / 4
		out := make([]float32, n)
		for i := 0; i < n; i++ {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(hf[meta.Offset+i*4:]))
		}
		return out
	}

	embed := tensor("model.embed_tokens.weight")
	x := make([][]float32, seq)
	for tt, id := range ids {
		x[tt] = append([]float32(nil), embed[id*H:(id+1)*H]...)
	}

	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		inNorm := tensor(p + "input_layernorm.weight")
		wq := tensor(p + "self_attn.q_proj.weight")
		wk := tensor(p + "self_attn.k_proj.weight")
		wv := tensor(p + "self_attn.v_proj.weight")
		wo := tensor(p + "self_attn.o_proj.weight")
		wg := tensor(p + "mlp.gate_proj.weight")
		wu := tensor(p + "mlp.up_proj.weight")
		wd := tensor(p + "mlp.down_proj.weight")
		var qn, kn []float32
		if qkNorm {
			qn = tensor(p + "self_attn.q_norm.weight")
			kn = tensor(p + "self_attn.k_norm.weight")
		}

		xn := make([][]float32, seq)
		for tt := 0; tt < seq; tt++ {
			xn[tt] = cohereOracleLayerNorm(x[tt], inNorm, eps)
		}

		q := make([][]float32, seq)
		k := make([][]float32, seq)
		v := make([][]float32, seq)
		for tt := 0; tt < seq; tt++ {
			q[tt] = cpuOracleMatVec(wq, xn[tt], nH*hd, H)
			k[tt] = cpuOracleMatVec(wk, xn[tt], nKV*hd, H)
			v[tt] = cpuOracleMatVec(wv, xn[tt], nKV*hd, H)
			if qkNorm {
				cohereOracleQKNorm(q[tt], qn, nH, hd, eps)
				cohereOracleQKNorm(k[tt], kn, nKV, hd, eps)
			}
			for h := 0; h < nH; h++ {
				cohereOracleRopeInterleaved(q[tt][h*hd:(h+1)*hd], tt, hd, theta)
			}
			for h := 0; h < nKV; h++ {
				cohereOracleRopeInterleaved(k[tt][h*hd:(h+1)*hd], tt, hd, theta)
			}
		}
		scale := float32(1.0 / math.Sqrt(float64(hd))) // CohereAttention.scaling
		attnOut := make([][]float32, seq)
		for tt := 0; tt < seq; tt++ {
			concat := make([]float32, nH*hd)
			for h := 0; h < nH; h++ {
				kvh := h / grp
				qh := q[tt][h*hd : (h+1)*hd]
				scores := make([]float32, tt+1)
				for j := 0; j <= tt; j++ {
					kh := k[j][kvh*hd : (kvh+1)*hd]
					var s float32
					for d := 0; d < hd; d++ {
						s += qh[d] * kh[d]
					}
					scores[j] = s * scale
				}
				cpuOracleSoftmax(scores)
				o := concat[h*hd : (h+1)*hd]
				for j := 0; j <= tt; j++ {
					vh := v[j][kvh*hd : (kvh+1)*hd]
					for d := 0; d < hd; d++ {
						o[d] += scores[j] * vh[d]
					}
				}
			}
			attnOut[tt] = cpuOracleMatVec(wo, concat, H, nH*hd) // no o_proj bias
		}

		mlpOut := make([][]float32, seq)
		for tt := 0; tt < seq; tt++ {
			gate := cpuOracleMatVec(wg, xn[tt], I, H)
			up := cpuOracleMatVec(wu, xn[tt], I, H)
			for i := 0; i < I; i++ {
				gate[i] = cpuOracleSilu(gate[i]) * up[i]
			}
			mlpOut[tt] = cpuOracleMatVec(wd, gate, H, I)
		}

		for tt := 0; tt < seq; tt++ {
			for i := 0; i < H; i++ {
				x[tt][i] += attnOut[tt][i] + mlpOut[tt][i]
			}
		}
	}

	norm := tensor("model.norm.weight")
	logitScale := float32(cfg.LogitScale)
	logits := make([][]float32, seq)
	for tt := 0; tt < seq; tt++ {
		xf := cohereOracleLayerNorm(x[tt], norm, eps)
		row := cpuOracleMatVec(embed, xf, V, H) // tied head
		for i := range row {
			row[i] *= logitScale // CohereForCausalLM: logits = logits * logit_scale
		}
		logits[tt] = row
	}
	return logits
}

var cohereOracleIDs = []int{3, 17, 5, 23, 41, 2, 19}

func runCohereOracle(t *testing.T, qkNorm bool) {
	t.Helper()
	m, hf := newCohereOracleModel(t, qkNorm)

	if m.Cfg.BlockTopology != ParallelResidual {
		t.Fatalf("cohere derived topology = %v, want ParallelResidual", m.Cfg.BlockTopology)
	}
	if !m.Cfg.LayerNorm {
		t.Fatal("cohere derived LayerNorm = false, want true (CohereLayerNorm is mean-subtracting, not RMSNorm)")
	}
	if m.Cfg.LogitScale != 0.0625 {
		t.Fatalf("cohere derived LogitScale = %v, want 0.0625", m.Cfg.LogitScale)
	}
	if m.Cfg.DenseMLP {
		t.Fatal("cohere derived DenseMLP = true, want false (CohereMLP is SwiGLU gate/up/down)")
	}
	if m.has(layerName(0, "post_attention_layernorm.weight")) {
		t.Fatal("fixture grew a post_attention_layernorm — Cohere has none, and the shared-norm fallback would no longer be under test")
	}
	if qkNorm && !m.has(layerName(0, "self_attn.q_norm.weight")) {
		t.Fatal("use_qk_norm lineage lost its q_norm tensor")
	}

	ids := cohereOracleIDs
	ref := cohereReference(t, m, hf, ids)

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
	extRef := cohereReference(t, m, hf, append(append([]int(nil), ids...), next))
	if d := cpuOracleMaxAbsDiff(st, extRef[len(ids)]); d > cpuOracleTol {
		t.Errorf("Step logits: max|delta| vs reference = %.3e (tol %.0e)", d, cpuOracleTol)
	}
}

func TestCohereCPUNumericOracle(t *testing.T) {
	runCohereOracle(t, false)
}

func TestCohereCPUNumericOracleQKNorm(t *testing.T) {
	m, _ := newCohereOracleModel(t, true)
	if !m.Cfg.QKNorm {
		t.Fatal("cohere use_qk_norm lineage derived QKNorm = false")
	}
	runCohereOracle(t, true)
}

func TestCohereCPUNumericOracleIsSensitive(t *testing.T) {
	for _, tc := range []struct {
		name   string
		tensor string
	}{
		{"q_proj_weight", "model.layers.0.self_attn.q_proj.weight"},
		{"input_layernorm_weight", "model.layers.0.input_layernorm.weight"},
		{"q_norm_weight", "model.layers.0.self_attn.q_norm.weight"},
		{"k_norm_weight", "model.layers.0.self_attn.k_norm.weight"},
		{"down_proj_weight", "model.layers.0.mlp.down_proj.weight"},
		{"final_norm_weight", "model.norm.weight"},
		{"embed_tokens_weight", "model.embed_tokens.weight"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m, hf := newCohereOracleModel(t, true)
			ids := cohereOracleIDs
			ref := cohereReference(t, m, hf, ids)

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
