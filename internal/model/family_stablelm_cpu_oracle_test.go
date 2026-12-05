package model

import (
	"encoding/binary"
	"math"
	"testing"
)

func stablelmOracleLayerNorm(x, w, b []float32, eps float32) []float32 {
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
		if b != nil {
			out[i] += b[i]
		}
	}
	return out
}

func stablelmOraclePartialRope(hv []float32, pos, rot int, theta float64) {
	half := rot / 2
	for j := 0; j < half; j++ {
		angle := float64(pos) / math.Pow(theta, float64(2*j)/float64(rot))
		c, s := float32(math.Cos(angle)), float32(math.Sin(angle))
		a, b := hv[j], hv[j+half]
		hv[j] = a*c - b*s
		hv[j+half] = b*c + a*s
	}
}

func stablelmOracleRotaryDim(hd int, factor float64) int {
	return int(float64(hd) * factor)
}

func stablelmOracleCfg() Config {
	return Config{
		HiddenSize:          24,
		NumLayers:           3,
		NumHeads:            4,
		NumKVHeads:          2,
		HeadDim:             16,
		IntermediateSize:    40,
		VocabSize:           53,
		ModelType:           "stablelm",
		RMSNormEps:          1e-5,
		RopeTheta:           10000,
		PartialRotaryFactor: 0.25,
		TieWordEmbeddings:   true,
	}
}

func isStableLMOracleNormTensor(name string) (norm, bias bool) {
	switch {
	case hasCPUOracleSuffix(name, "layernorm.weight"), name == "model.norm.weight":
		return true, false
	case hasCPUOracleSuffix(name, "layernorm.bias"), name == "model.norm.bias":
		return true, true
	}
	return false, false
}

func hasCPUOracleSuffix(name, suffix string) bool {
	return len(name) >= len(suffix) && name[len(name)-len(suffix):] == suffix
}

func newStableLMOracleModel(qkvBias bool) *Model {
	cfg := stablelmOracleCfg()
	nH, nKV, hd := cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim
	H, I, V := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize

	type ts = synthTensor
	var tensors []ts
	tensors = append(tensors, ts{"model.embed_tokens.weight", []int{V, H}})
	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		tensors = append(tensors,
			ts{p + "input_layernorm.weight", []int{H}},
			ts{p + "input_layernorm.bias", []int{H}},
			ts{p + "self_attn.q_proj.weight", []int{nH * hd, H}},
			ts{p + "self_attn.k_proj.weight", []int{nKV * hd, H}},
			ts{p + "self_attn.v_proj.weight", []int{nKV * hd, H}},
			ts{p + "self_attn.o_proj.weight", []int{H, nH * hd}},
		)
		if qkvBias {
			tensors = append(tensors,
				ts{p + "self_attn.q_proj.bias", []int{nH * hd}},
				ts{p + "self_attn.k_proj.bias", []int{nKV * hd}},
				ts{p + "self_attn.v_proj.bias", []int{nKV * hd}},
			)
		}
		tensors = append(tensors,
			ts{p + "post_attention_layernorm.weight", []int{H}},
			ts{p + "post_attention_layernorm.bias", []int{H}},
			ts{p + "mlp.gate_proj.weight", []int{I, H}},
			ts{p + "mlp.up_proj.weight", []int{I, H}},
			ts{p + "mlp.down_proj.weight", []int{H, I}},
		)
	}
	tensors = append(tensors,
		ts{"model.norm.weight", []int{H}},
		ts{"model.norm.bias", []int{H}},
	)

	man, raw := synthBuildRaw(tensors, func(name string, next func() float32) float32 {
		norm, bias := isStableLMOracleNormTensor(name)
		switch {
		case norm && bias:
			return 0.1 + 0.25*next() // distinct NON-ZERO LayerNorm offsets
		case norm:
			return 1 + 0.25*next() // distinct NON-UNIT LayerNorm gains
		}
		return synthMatmulFill(name, next)
	})
	return &Model{Cfg: cfg, manifest: man, raw: raw}
}

func stablelmReference(t *testing.T, m *Model, ids []int, qkvBias bool) [][]float32 {
	t.Helper()
	cfg := m.Cfg
	H, I, V := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize
	nH, nKV, hd := cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim
	grp := nH / nKV
	eps := float32(cfg.RMSNormEps)
	theta := cfg.RopeTheta
	rot := stablelmOracleRotaryDim(hd, cfg.PartialRotaryFactor)
	seq := len(ids)

	embed := cpuOracleTensor(t, m, "model.embed_tokens.weight")
	x := make([][]float32, seq)
	for tt, id := range ids {
		x[tt] = append([]float32(nil), embed[id*H:(id+1)*H]...)
	}

	addVec := func(y, b []float32) {
		for i := range y {
			y[i] += b[i]
		}
	}

	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		inW := cpuOracleTensor(t, m, p+"input_layernorm.weight")
		inB := cpuOracleTensor(t, m, p+"input_layernorm.bias")
		wq := cpuOracleTensor(t, m, p+"self_attn.q_proj.weight")
		wk := cpuOracleTensor(t, m, p+"self_attn.k_proj.weight")
		wv := cpuOracleTensor(t, m, p+"self_attn.v_proj.weight")
		wo := cpuOracleTensor(t, m, p+"self_attn.o_proj.weight")
		postW := cpuOracleTensor(t, m, p+"post_attention_layernorm.weight")
		postB := cpuOracleTensor(t, m, p+"post_attention_layernorm.bias")
		wg := cpuOracleTensor(t, m, p+"mlp.gate_proj.weight")
		wu := cpuOracleTensor(t, m, p+"mlp.up_proj.weight")
		wd := cpuOracleTensor(t, m, p+"mlp.down_proj.weight")

		q := make([][]float32, seq)
		k := make([][]float32, seq)
		v := make([][]float32, seq)
		for tt := 0; tt < seq; tt++ {
			xn := stablelmOracleLayerNorm(x[tt], inW, inB, eps)
			q[tt] = cpuOracleMatVec(wq, xn, nH*hd, H)
			k[tt] = cpuOracleMatVec(wk, xn, nKV*hd, H)
			v[tt] = cpuOracleMatVec(wv, xn, nKV*hd, H)
			if qkvBias {
				addVec(q[tt], cpuOracleTensor(t, m, p+"self_attn.q_proj.bias"))
				addVec(k[tt], cpuOracleTensor(t, m, p+"self_attn.k_proj.bias"))
				addVec(v[tt], cpuOracleTensor(t, m, p+"self_attn.v_proj.bias"))
			}
			for h := 0; h < nH; h++ {
				stablelmOraclePartialRope(q[tt][h*hd:(h+1)*hd], tt, rot, theta)
			}
			for h := 0; h < nKV; h++ {
				stablelmOraclePartialRope(k[tt][h*hd:(h+1)*hd], tt, rot, theta)
			}
		}
		scale := float32(1.0 / math.Sqrt(float64(hd)))
		for tt := 0; tt < seq; tt++ {
			concat := make([]float32, nH*hd)
			for h := 0; h < nH; h++ {
				kvh := h / grp // HF repeat_kv: query head h reads kv head h/num_key_value_groups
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
			attnOut := cpuOracleMatVec(wo, concat, H, nH*hd) // bias=False in HF
			for i := 0; i < H; i++ {
				x[tt][i] += attnOut[i]
			}
		}

		for tt := 0; tt < seq; tt++ {
			xn := stablelmOracleLayerNorm(x[tt], postW, postB, eps)
			gate := cpuOracleMatVec(wg, xn, I, H)
			up := cpuOracleMatVec(wu, xn, I, H)
			for i := 0; i < I; i++ {
				gate[i] = cpuOracleSilu(gate[i]) * up[i] // hidden_act == "silu"
			}
			mlpOut := cpuOracleMatVec(wd, gate, H, I)
			for i := 0; i < H; i++ {
				x[tt][i] += mlpOut[i]
			}
		}
	}

	normW := cpuOracleTensor(t, m, "model.norm.weight")
	normB := cpuOracleTensor(t, m, "model.norm.bias")
	logits := make([][]float32, seq)
	for tt := 0; tt < seq; tt++ {
		xf := stablelmOracleLayerNorm(x[tt], normW, normB, eps)
		logits[tt] = cpuOracleMatVec(embed, xf, V, H) // tied head: logits = E @ xf
	}
	return logits
}

func TestStableLMCPUNumericOracle(t *testing.T) {
	for _, lineage := range []struct {
		name    string
		qkvBias bool
	}{
		{"no_qkv_bias", false},
		{"use_qkv_bias", true},
	} {
		t.Run(lineage.name, func(t *testing.T) {
			m := newStableLMOracleModel(lineage.qkvBias)
			if err := m.Cfg.deriveConfigAxes(configJSONHints{}); err != nil {
				t.Fatalf("deriveConfigAxes: %v", err)
			}
			if m.Cfg.BlockTopology != PreNorm {
				t.Fatalf("stablelm derived topology = %v, want PreNorm", m.Cfg.BlockTopology)
			}
			if !m.Cfg.LayerNorm {
				t.Fatal("stablelm derived LayerNorm = false, want true (StableLM norms are nn.LayerNorm, not RMSNorm)")
			}
			if got := stablelmOracleRotaryDim(m.Cfg.HeadDim, m.Cfg.PartialRotaryFactor); got != 4 {
				t.Fatalf("fixture rotary_dim = %d, want 4 (a rotary_dim of 2 makes the RoPE axes unobservable)", got)
			}

			ids := []int{3, 17, 5, 23, 41, 2, 19}
			ref := stablelmReference(t, m, ids, lineage.qkvBias)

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
			extRef := stablelmReference(t, m, append(append([]int(nil), ids...), next), lineage.qkvBias)
			if d := cpuOracleMaxAbsDiff(st, extRef[len(ids)]); d > cpuOracleTol {
				t.Errorf("Step logits: max|delta| vs reference = %.3e (tol %.0e)", d, cpuOracleTol)
			}
		})
	}
}

func TestStableLMCPUNumericOracleIsSensitive(t *testing.T) {
	for _, tc := range []struct {
		name   string
		tensor string
	}{
		{"q_proj_weight", "model.layers.0.self_attn.q_proj.weight"},
		{"input_layernorm_bias", "model.layers.0.input_layernorm.bias"},
		{"final_norm_bias", "model.norm.bias"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := newStableLMOracleModel(false)
			if err := m.Cfg.deriveConfigAxes(configJSONHints{}); err != nil {
				t.Fatalf("deriveConfigAxes: %v", err)
			}
			ids := []int{3, 17, 5, 23, 41, 2, 19}
			ref := stablelmReference(t, m, ids, false)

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
