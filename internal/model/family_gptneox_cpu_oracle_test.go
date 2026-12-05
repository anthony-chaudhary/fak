package model

import (
	"encoding/binary"
	"math"
	"strconv"
	"strings"
	"testing"
)

func gptneoxOracleLayerNorm(x, w, b []float32, eps float32) []float32 {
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

func gptneoxOracleGeluErf(z float32) float32 {
	z64 := float64(z)
	return float32(0.5 * z64 * (1 + math.Erf(z64/math.Sqrt2)))
}

func gptneoxOracleRotaryDim(hd int, factor float64) int {
	if factor <= 0 || factor >= 1 {
		return hd
	}
	return int(float64(hd) * factor)
}

func gptneoxOraclePartialRope(hv []float32, pos, rot int, theta float64) {
	half := rot / 2
	for j := 0; j < half; j++ {
		angle := float64(pos) / math.Pow(theta, float64(2*j)/float64(rot))
		c, s := float32(math.Cos(angle)), float32(math.Sin(angle))
		a, b := hv[j], hv[j+half]
		hv[j] = a*c - b*s
		hv[j+half] = b*c + a*s
	}
}

func isGPTNeoXOracleNormTensor(name string) (norm, bias bool) {
	switch {
	case strings.HasSuffix(name, "layernorm.weight"), strings.HasSuffix(name, "final_layer_norm.weight"):
		return true, false
	case strings.HasSuffix(name, "layernorm.bias"), strings.HasSuffix(name, "final_layer_norm.bias"):
		return true, true
	}
	return false, false
}

func gptneoxOracleCfg(partialRotary float64) Config {
	return Config{
		HiddenSize:          64,
		NumLayers:           3,
		NumHeads:            4,
		NumKVHeads:          4,
		HeadDim:             16,
		IntermediateSize:    40,
		VocabSize:           53,
		ModelType:           "gpt_neox",
		Architectures:       []string{"GPTNeoXForCausalLM"},
		HiddenAct:           "gelu",
		RMSNormEps:          1e-5,
		RopeTheta:           10000,
		PartialRotaryFactor: partialRotary,
	}
}

func gptneoxLayerSrc(l int) string { return "gpt_neox.layers." + strconv.Itoa(l) + "." }

func newGPTNeoXOracleModel(t *testing.T, partialRotary float64) *Model {
	t.Helper()
	cfg := gptneoxOracleCfg(partialRotary)
	if err := cfg.deriveConfigAxes(configJSONHints{}); err != nil {
		t.Fatalf("deriveConfigAxes: %v", err)
	}
	nH, hd := cfg.NumHeads, cfg.HeadDim
	H, I, V := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize

	type ts = synthTensor
	var tensors []ts
	tensors = append(tensors, ts{"gpt_neox.embed_in.weight", []int{V, H}})
	for l := 0; l < cfg.NumLayers; l++ {
		p := gptneoxLayerSrc(l)
		tensors = append(tensors,
			ts{p + "input_layernorm.weight", []int{H}},
			ts{p + "input_layernorm.bias", []int{H}},
			ts{p + "attention.query_key_value.weight", []int{3 * nH * hd, H}},
			ts{p + "attention.query_key_value.bias", []int{3 * nH * hd}},
			ts{p + "attention.dense.weight", []int{H, nH * hd}},
			ts{p + "attention.dense.bias", []int{H}},
			ts{p + "post_attention_layernorm.weight", []int{H}},
			ts{p + "post_attention_layernorm.bias", []int{H}},
			ts{p + "mlp.dense_h_to_4h.weight", []int{I, H}},
			ts{p + "mlp.dense_h_to_4h.bias", []int{I}},
			ts{p + "mlp.dense_4h_to_h.weight", []int{H, I}},
			ts{p + "mlp.dense_4h_to_h.bias", []int{H}},
		)
	}
	tensors = append(tensors,
		ts{"gpt_neox.final_layer_norm.weight", []int{H}},
		ts{"gpt_neox.final_layer_norm.bias", []int{H}},
		ts{"embed_out.weight", []int{V, H}},
	)

	man, raw := synthBuildRaw(tensors, func(name string, next func() float32) float32 {
		norm, bias := isGPTNeoXOracleNormTensor(name)
		switch {
		case norm && bias:
			return 0.1 + 0.25*next() // distinct NON-ZERO LayerNorm offsets
		case norm:
			return 1 + 0.25*next() // distinct NON-UNIT LayerNorm gains
		case name == "gpt_neox.embed_in.weight":
			return next() * 0.2 // wider, so distinct ids separate cleanly
		}
		return synthMatmulFill(name, next)
	})

	m, err := newModel(cfg, man, raw)
	if err != nil {
		t.Fatalf("newModel: %v", err)
	}
	return m
}

func gptneoxReference(t *testing.T, m *Model, ids []int) [][]float32 {
	t.Helper()
	cfg := m.Cfg
	H, I, V := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize
	nH, hd := cfg.NumHeads, cfg.HeadDim
	eps := float32(cfg.RMSNormEps)
	theta := cfg.RopeTheta
	rot := gptneoxOracleRotaryDim(hd, cfg.PartialRotaryFactor)
	seq := len(ids)

	embed := cpuOracleTensor(t, m, "gpt_neox.embed_in.weight")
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
		p := gptneoxLayerSrc(l)
		inW := cpuOracleTensor(t, m, p+"input_layernorm.weight")
		inB := cpuOracleTensor(t, m, p+"input_layernorm.bias")
		wqkv := cpuOracleTensor(t, m, p+"attention.query_key_value.weight")
		bqkv := cpuOracleTensor(t, m, p+"attention.query_key_value.bias")
		wo := cpuOracleTensor(t, m, p+"attention.dense.weight")
		bo := cpuOracleTensor(t, m, p+"attention.dense.bias")
		postW := cpuOracleTensor(t, m, p+"post_attention_layernorm.weight")
		postB := cpuOracleTensor(t, m, p+"post_attention_layernorm.bias")
		wUp := cpuOracleTensor(t, m, p+"mlp.dense_h_to_4h.weight")
		bUp := cpuOracleTensor(t, m, p+"mlp.dense_h_to_4h.bias")
		wDown := cpuOracleTensor(t, m, p+"mlp.dense_4h_to_h.weight")
		bDown := cpuOracleTensor(t, m, p+"mlp.dense_4h_to_h.bias")

		qkv := make([][]float32, seq)
		for tt := 0; tt < seq; tt++ {
			xn := gptneoxOracleLayerNorm(x[tt], inW, inB, eps)
			row := cpuOracleMatVec(wqkv, xn, 3*nH*hd, H)
			addVec(row, bqkv)
			for h := 0; h < nH; h++ {
				base := h * 3 * hd
				gptneoxOraclePartialRope(row[base:base+hd], tt, rot, theta)      // q
				gptneoxOraclePartialRope(row[base+hd:base+2*hd], tt, rot, theta) // k
				_ = row[base+2*hd : base+3*hd]                                   // v is never rotated
			}
			qkv[tt] = row
		}

		scale := float32(1.0 / math.Sqrt(float64(hd))) // head_size**-0.5, the FULL head dim
		attnOut := make([][]float32, seq)
		for tt := 0; tt < seq; tt++ {
			concat := make([]float32, nH*hd)
			for h := 0; h < nH; h++ {
				base := h * 3 * hd
				qh := qkv[tt][base : base+hd]
				scores := make([]float32, tt+1)
				for j := 0; j <= tt; j++ {
					kh := qkv[j][base+hd : base+2*hd]
					var s float32
					for d := 0; d < hd; d++ {
						s += qh[d] * kh[d]
					}
					scores[j] = s * scale
				}
				cpuOracleSoftmax(scores)
				o := concat[h*hd : (h+1)*hd]
				for j := 0; j <= tt; j++ {
					vh := qkv[j][base+2*hd : base+3*hd]
					for d := 0; d < hd; d++ {
						o[d] += scores[j] * vh[d]
					}
				}
			}
			out := cpuOracleMatVec(wo, concat, H, nH*hd)
			addVec(out, bo) // attention.dense carries a bias
			attnOut[tt] = out
		}

		mlpOut := make([][]float32, seq)
		for tt := 0; tt < seq; tt++ {
			xn := gptneoxOracleLayerNorm(x[tt], postW, postB, eps)
			up := cpuOracleMatVec(wUp, xn, I, H)
			addVec(up, bUp)
			for i := 0; i < I; i++ {
				up[i] = gptneoxOracleGeluErf(up[i]) // dense, non-gated: no up_proj multiply
			}
			out := cpuOracleMatVec(wDown, up, H, I)
			addVec(out, bDown)
			mlpOut[tt] = out
		}

		for tt := 0; tt < seq; tt++ {
			for i := 0; i < H; i++ {
				x[tt][i] = mlpOut[tt][i] + attnOut[tt][i] + x[tt][i]
			}
		}
	}

	fnW := cpuOracleTensor(t, m, "gpt_neox.final_layer_norm.weight")
	fnB := cpuOracleTensor(t, m, "gpt_neox.final_layer_norm.bias")
	head := cpuOracleTensor(t, m, "embed_out.weight") // untied head, bias=False
	logits := make([][]float32, seq)
	for tt := 0; tt < seq; tt++ {
		xf := gptneoxOracleLayerNorm(x[tt], fnW, fnB, eps)
		logits[tt] = cpuOracleMatVec(head, xf, V, H)
	}
	return logits
}

var gptneoxOracleIDs = []int{3, 17, 5, 23, 41, 2, 19}

func runGPTNeoXOracle(t *testing.T, partialRotary float64) {
	t.Helper()
	m := newGPTNeoXOracleModel(t, partialRotary)

	if m.Cfg.BlockTopology != ParallelResidual {
		t.Fatalf("gptneox derived topology = %v, want ParallelResidual", m.Cfg.BlockTopology)
	}
	if !m.Cfg.LayerNorm {
		t.Fatal("gptneox derived LayerNorm = false, want true (GPT-NeoX norms are nn.LayerNorm with bias, not RMSNorm)")
	}
	if !m.Cfg.DenseMLP {
		t.Fatal("gptneox derived DenseMLP = false, want true (dense_h_to_4h -> gelu -> dense_4h_to_h, no SwiGLU gate)")
	}
	if !m.Cfg.ActGeluErf {
		t.Fatal("gptneox derived ActGeluErf = false, want true (hidden_act \"gelu\" is the exact erf GELU)")
	}
	if _, ok := m.manifest["model.layers.0.self_attn.q_proj.weight"]; !ok {
		t.Fatal("fused attention.query_key_value was not split into self_attn.q_proj.weight")
	}

	ids := gptneoxOracleIDs
	ref := gptneoxReference(t, m, ids)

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
	extRef := gptneoxReference(t, m, append(append([]int(nil), ids...), next))
	if d := cpuOracleMaxAbsDiff(st, extRef[len(ids)]); d > cpuOracleTol {
		t.Errorf("Step logits: max|delta| vs reference = %.3e (tol %.0e)", d, cpuOracleTol)
	}
}

func TestGPTNeoXCPUNumericOracle(t *testing.T) {
	runGPTNeoXOracle(t, 0) // partial_rotary_factor absent == HF default 1.0
}

func TestGPTNeoXCPUNumericOraclePartialRotary(t *testing.T) {
	m := newGPTNeoXOracleModel(t, 0.25)
	if got := gptneoxOracleRotaryDim(m.Cfg.HeadDim, m.Cfg.PartialRotaryFactor); got != 4 {
		t.Fatalf("fixture rotary_ndims = %d, want 4 (a rotary_ndims of 2 makes the inv_freq denominator unobservable)", got)
	}
	runGPTNeoXOracle(t, 0.25)
}

func TestGPTNeoXCPUNumericOracleIsSensitive(t *testing.T) {
	for _, tc := range []struct {
		name   string
		tensor string
	}{
		{"attention_dense_weight", "gpt_neox.layers.0.attention.dense.weight"},
		{"input_layernorm_bias", "gpt_neox.layers.0.input_layernorm.bias"},
		{"post_attention_layernorm_weight", "gpt_neox.layers.0.post_attention_layernorm.weight"},
		{"final_layer_norm_bias", "gpt_neox.final_layer_norm.bias"},
		{"embed_out_weight", "embed_out.weight"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := newGPTNeoXOracleModel(t, 0)
			ids := gptneoxOracleIDs
			ref := gptneoxReference(t, m, ids)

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
