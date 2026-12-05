package model

import (
	"encoding/binary"
	"math"
	"strings"
	"testing"
)

func falconOracleCfg() Config {
	return Config{
		HiddenSize:        24,
		NumLayers:         3,
		NumHeads:          6,
		NumKVHeads:        1, // multi_query=True: ONE shared k head and ONE shared v head
		HeadDim:           4,
		IntermediateSize:  40, // ffn_hidden_size, deliberately != 4*HiddenSize (96)
		VocabSize:         53,
		ModelType:         "falcon",
		Architectures:     []string{"FalconForCausalLM"},
		HiddenAct:         "gelu",
		RMSNormEps:        1e-5, // layer_norm_epsilon
		RopeTheta:         10000,
		TieWordEmbeddings: true,
		ParallelAttention: true, // parallel_attn=True
	}
}

func falconOracleFill(name string, next func() float32) float32 {
	switch {
	case strings.HasSuffix(name, "layernorm.weight"), name == "transformer.ln_f.weight":
		return 1 + 0.25*next() // (0.75, 1.25): non-unit, well-conditioned
	case strings.HasSuffix(name, "layernorm.bias"), name == "transformer.ln_f.bias":
		return 0.25 + 0.1*next() // [0.15, 0.35): never zero
	case name == "transformer.word_embeddings.weight":
		return next() * 0.2 // wider so distinct ids separate cleanly
	case strings.HasSuffix(name, "mlp.dense_h_to_4h.weight"):
		return next() * 0.4 // drive GELU off its near-linear region
	default:
		return next() * 0.1
	}
}

func newFalconOracleModel(t *testing.T) *Model {
	t.Helper()
	cfg := falconOracleCfg()
	if err := cfg.deriveConfigAxes(configJSONHints{}); err != nil {
		t.Fatalf("deriveConfigAxes: %v", err)
	}
	nH, nKV, hd := cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim
	H, I, V := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize

	type ts = synthTensor
	tensors := []ts{{"transformer.word_embeddings.weight", []int{V, H}}}
	for l := 0; l < cfg.NumLayers; l++ {
		p := "transformer.h." + itoa(l) + "."
		tensors = append(tensors,
			ts{p + "input_layernorm.weight", []int{H}},
			ts{p + "input_layernorm.bias", []int{H}},
			ts{p + "self_attention.query_key_value.weight", []int{(nH + 2*nKV) * hd, H}},
			ts{p + "self_attention.dense.weight", []int{H, nH * hd}},
			ts{p + "mlp.dense_h_to_4h.weight", []int{I, H}},
			ts{p + "mlp.dense_4h_to_h.weight", []int{H, I}},
		)
	}
	tensors = append(tensors,
		ts{"transformer.ln_f.weight", []int{H}},
		ts{"transformer.ln_f.bias", []int{H}},
	)

	man, raw := synthBuildRaw(tensors, falconOracleFill)
	m, err := newModel(cfg, man, raw)
	if err != nil {
		t.Fatalf("newModel(falcon fixture): %v", err)
	}
	return m
}

func falconOracleLayerNorm(x, w, b []float32, eps float32) []float32 {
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
		out[i] = (v-mean)*inv*w[i] + b[i]
	}
	return out
}

func falconOracleGelu(z float32) float32 {
	z64 := float64(z)
	return float32(0.5 * z64 * (1 + math.Erf(z64/math.Sqrt2)))
}

func falconReference(t *testing.T, m *Model, ids []int) [][]float32 {
	t.Helper()
	cfg := m.Cfg
	H, I, V := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize
	nH, nKV, hd := cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim
	eps := float32(cfg.RMSNormEps)
	theta := cfg.RopeTheta
	seq := len(ids)
	qkvWidth := (nH + 2*nKV) * hd

	embed := cpuOracleTensor(t, m, "transformer.word_embeddings.weight")
	x := make([][]float32, seq)
	for tt, id := range ids {
		x[tt] = append([]float32(nil), embed[id*H:(id+1)*H]...)
	}

	for l := 0; l < cfg.NumLayers; l++ {
		p := "transformer.h." + itoa(l) + "."
		lnW := cpuOracleTensor(t, m, p+"input_layernorm.weight")
		lnB := cpuOracleTensor(t, m, p+"input_layernorm.bias")
		wqkv := cpuOracleTensor(t, m, p+"self_attention.query_key_value.weight")
		wdense := cpuOracleTensor(t, m, p+"self_attention.dense.weight")
		wh4 := cpuOracleTensor(t, m, p+"mlp.dense_h_to_4h.weight")
		w4h := cpuOracleTensor(t, m, p+"mlp.dense_4h_to_h.weight")

		xn := make([][]float32, seq)
		q := make([][]float32, seq) // [seq][nH*hd]
		kShared := make([][]float32, seq)
		vShared := make([][]float32, seq) // [seq][nKV*hd], nKV==1
		for tt := 0; tt < seq; tt++ {
			xn[tt] = falconOracleLayerNorm(x[tt], lnW, lnB, eps)

			fused := cpuOracleMatVec(wqkv, xn[tt], qkvWidth, H)
			q[tt] = append([]float32(nil), fused[:nH*hd]...)
			kShared[tt] = append([]float32(nil), fused[nH*hd:nH*hd+nKV*hd]...)
			vShared[tt] = append([]float32(nil), fused[nH*hd+nKV*hd:qkvWidth]...)

			for h := 0; h < nH; h++ {
				cpuOracleRope(q[tt][h*hd:(h+1)*hd], tt, hd, theta)
			}
			for h := 0; h < nKV; h++ {
				cpuOracleRope(kShared[tt][h*hd:(h+1)*hd], tt, hd, theta)
			}
		}

		scale := float32(1.0 / math.Sqrt(float64(hd))) // FalconAttention.inv_norm_factor
		for tt := 0; tt < seq; tt++ {
			concat := make([]float32, nH*hd)
			for h := 0; h < nH; h++ {
				kvh := h * nKV / nH
				qh := q[tt][h*hd : (h+1)*hd]
				scores := make([]float32, tt+1)
				for j := 0; j <= tt; j++ {
					kh := kShared[j][kvh*hd : (kvh+1)*hd]
					var s float32
					for d := 0; d < hd; d++ {
						s += qh[d] * kh[d]
					}
					scores[j] = s * scale
				}
				cpuOracleSoftmax(scores) // causal: keys 0..tt only
				o := concat[h*hd : (h+1)*hd]
				for j := 0; j <= tt; j++ {
					vh := vShared[j][kvh*hd : (kvh+1)*hd]
					for d := 0; d < hd; d++ {
						o[d] += scores[j] * vh[d]
					}
				}
			}
			attnOut := cpuOracleMatVec(wdense, concat, H, nH*hd) // self_attention.dense

			h4 := cpuOracleMatVec(wh4, xn[tt], I, H)
			for i := 0; i < I; i++ {
				h4[i] = falconOracleGelu(h4[i])
			}
			mlpOut := cpuOracleMatVec(w4h, h4, H, I)

			for i := 0; i < H; i++ {
				x[tt][i] += attnOut[i] + mlpOut[i]
			}
		}
	}

	normW := cpuOracleTensor(t, m, "transformer.ln_f.weight")
	normB := cpuOracleTensor(t, m, "transformer.ln_f.bias")
	logits := make([][]float32, seq)
	for tt := 0; tt < seq; tt++ {
		xf := falconOracleLayerNorm(x[tt], normW, normB, eps)
		logits[tt] = cpuOracleMatVec(embed, xf, V, H)
	}
	return logits
}

var falconOraclePrompt = []int{3, 17, 5, 23, 41, 2, 19}

func TestFalconCPUNumericOracle(t *testing.T) {
	m := newFalconOracleModel(t)

	if m.Cfg.BlockTopology != ParallelResidual {
		t.Fatalf("falcon derived topology = %v, want ParallelResidual", m.Cfg.BlockTopology)
	}
	if !m.Cfg.LayerNorm {
		t.Fatal("falcon derived LayerNorm = false, want true (Falcon uses biased LayerNorm, not RMSNorm)")
	}
	if !m.Cfg.DenseMLP {
		t.Fatal("falcon derived DenseMLP = false, want true (dense_h_to_4h -> act -> dense_4h_to_h, no gating)")
	}
	if !m.Cfg.ActGeluErf {
		t.Fatal("falcon derived ActGeluErf = false, want true (hidden_act \"gelu\" is the exact erf GELU)")
	}
	if m.Cfg.NumKVHeads != 1 {
		t.Fatalf("falcon fixture NumKVHeads = %d, want 1 (multi_query: one shared k/v head)", m.Cfg.NumKVHeads)
	}
	for _, name := range []string{
		"model.layers.0.self_attn.q_proj.weight",
		"model.layers.0.self_attn.k_proj.weight",
		"model.layers.0.self_attn.v_proj.weight",
		"model.layers.0.self_attn.o_proj.weight",
		"model.layers.0.input_layernorm.weight",
		"model.layers.0.mlp.gate_proj.weight",
		"model.layers.0.mlp.down_proj.weight",
		"transformer.h.0.self_attention.query_key_value.weight",
	} {
		if _, ok := m.manifest[name]; !ok {
			t.Fatalf("fixture manifest missing %q after the falcon load passes", name)
		}
	}
	if _, ok := m.manifest["model.layers.0.post_attention_layernorm.weight"]; ok {
		t.Fatal("fixture grew a post_attention_layernorm — Falcon-7B shares ONE block norm")
	}

	ids := falconOraclePrompt
	ref := falconReference(t, m, ids)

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
	extRef := falconReference(t, m, append(append([]int(nil), ids...), next))
	if d := cpuOracleMaxAbsDiff(st, extRef[len(ids)]); d > cpuOracleTol {
		t.Errorf("Step logits: max|delta| vs reference = %.3e (tol %.0e)", d, cpuOracleTol)
	}
}

func TestFalconCPUNumericOracleIsSensitive(t *testing.T) {
	for _, tc := range []struct {
		name   string
		tensor string
	}{
		{"fused_qkv", "transformer.h.0.self_attention.query_key_value.weight"},
		{"layernorm_bias", "transformer.h.0.input_layernorm.bias"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := newFalconOracleModel(t)
			ids := falconOraclePrompt
			ref := falconReference(t, m, ids)

			meta := m.manifest[tc.tensor]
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
				t.Fatalf("perturbed %s still within tolerance (max|delta|=%.3e) — the oracle is vacuous", tc.tensor, worst)
			}
		})
	}
}
