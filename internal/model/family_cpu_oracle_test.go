package model

import (
	"encoding/binary"
	"math"
	"testing"
)

const cpuOracleTol = 1e-4

func cpuOracleTensor(t *testing.T, m *Model, name string) []float32 {
	t.Helper()
	meta, ok := m.manifest[name]
	if !ok {
		t.Fatalf("fixture tensor %q missing from manifest", name)
	}
	n := meta.Nbytes / 4
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(m.raw[meta.Offset+i*4:]))
	}
	return out
}

func cpuOracleMatVec(w, x []float32, out, in int) []float32 {
	y := make([]float32, out)
	for o := 0; o < out; o++ {
		var s float32
		row := w[o*in : (o+1)*in]
		for i := 0; i < in; i++ {
			s += row[i] * x[i]
		}
		y[o] = s
	}
	return y
}

func cpuOracleRMSNorm(x, w []float32, eps float32) []float32 {
	var ss float32
	for _, v := range x {
		ss += v * v
	}
	inv := float32(1.0 / math.Sqrt(float64(ss/float32(len(x))+eps)))
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = v * inv * w[i]
	}
	return out
}

func cpuOracleRope(hv []float32, pos, hd int, theta float64) {
	half := hd / 2
	for j := 0; j < half; j++ {
		angle := float64(pos) / math.Pow(theta, float64(2*j)/float64(hd))
		c, s := float32(math.Cos(angle)), float32(math.Sin(angle))
		a, b := hv[j], hv[j+half]
		hv[j] = a*c - b*s
		hv[j+half] = b*c + a*s
	}
}

func cpuOracleSoftmax(s []float32) {
	mx := s[0]
	for _, v := range s {
		if v > mx {
			mx = v
		}
	}
	var sum float32
	for i, v := range s {
		e := float32(math.Exp(float64(v - mx)))
		s[i] = e
		sum += e
	}
	for i := range s {
		s[i] /= sum
	}
}

func cpuOracleSilu(z float32) float32 { return z / (1 + float32(math.Exp(float64(-z)))) }

func olmo2OracleCfg() Config {
	return Config{
		HiddenSize:        24,
		NumLayers:         3,
		NumHeads:          4,
		NumKVHeads:        2,
		HeadDim:           8,
		IntermediateSize:  40,
		VocabSize:         53,
		ModelType:         "olmo2",
		RMSNormEps:        1e-5,
		RopeTheta:         10000,
		TieWordEmbeddings: true,
	}
}

func newOlmo2OracleModel() *Model {
	cfg := olmo2OracleCfg()
	nH, nKV, hd := cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim
	H, I, V := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize

	type ts = synthTensor
	var tensors []ts
	tensors = append(tensors, ts{"model.embed_tokens.weight", []int{V, H}})
	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		tensors = append(tensors,
			ts{p + "self_attn.q_proj.weight", []int{nH * hd, H}},
			ts{p + "self_attn.k_proj.weight", []int{nKV * hd, H}},
			ts{p + "self_attn.v_proj.weight", []int{nKV * hd, H}},
			ts{p + "self_attn.o_proj.weight", []int{H, nH * hd}},
			ts{p + "self_attn.q_norm.weight", []int{nH * hd}},
			ts{p + "self_attn.k_norm.weight", []int{nKV * hd}},
			ts{p + "post_attention_layernorm.weight", []int{H}},
			ts{p + "post_feedforward_layernorm.weight", []int{H}},
			ts{p + "mlp.gate_proj.weight", []int{I, H}},
			ts{p + "mlp.up_proj.weight", []int{I, H}},
			ts{p + "mlp.down_proj.weight", []int{H, I}},
		)
	}
	tensors = append(tensors, ts{"model.norm.weight", []int{H}})

	man, raw := synthBuildRaw(tensors, func(name string, next func() float32) float32 {
		if isCPUOracleNormWeight(name) {
			return 1 + 0.25*next() // distinct non-unit gains, well-conditioned
		}
		return synthMatmulFill(name, next)
	})
	return &Model{Cfg: cfg, manifest: man, raw: raw}
}

func isCPUOracleNormWeight(name string) bool {
	for _, suffix := range []string{"layernorm.weight", "q_norm.weight", "k_norm.weight"} {
		if len(name) >= len(suffix) && name[len(name)-len(suffix):] == suffix {
			return true
		}
	}
	return name == "model.norm.weight"
}

func olmo2Reference(t *testing.T, m *Model, ids []int) [][]float32 {
	t.Helper()
	cfg := m.Cfg
	H, I, V := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize
	nH, nKV, hd := cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim
	grp := nH / nKV
	eps := float32(cfg.RMSNormEps)
	theta := cfg.RopeTheta
	seq := len(ids)

	embed := cpuOracleTensor(t, m, "model.embed_tokens.weight")
	x := make([][]float32, seq)
	for tt, id := range ids {
		x[tt] = append([]float32(nil), embed[id*H:(id+1)*H]...)
	}

	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		wq := cpuOracleTensor(t, m, p+"self_attn.q_proj.weight")
		wk := cpuOracleTensor(t, m, p+"self_attn.k_proj.weight")
		wv := cpuOracleTensor(t, m, p+"self_attn.v_proj.weight")
		wo := cpuOracleTensor(t, m, p+"self_attn.o_proj.weight")
		qnw := cpuOracleTensor(t, m, p+"self_attn.q_norm.weight")
		knw := cpuOracleTensor(t, m, p+"self_attn.k_norm.weight")
		postAttn := cpuOracleTensor(t, m, p+"post_attention_layernorm.weight")
		postFFN := cpuOracleTensor(t, m, p+"post_feedforward_layernorm.weight")
		wg := cpuOracleTensor(t, m, p+"mlp.gate_proj.weight")
		wu := cpuOracleTensor(t, m, p+"mlp.up_proj.weight")
		wd := cpuOracleTensor(t, m, p+"mlp.down_proj.weight")

		q := make([][]float32, seq)
		k := make([][]float32, seq)
		v := make([][]float32, seq)
		for tt := 0; tt < seq; tt++ {
			q[tt] = cpuOracleRMSNorm(cpuOracleMatVec(wq, x[tt], nH*hd, H), qnw, eps)
			k[tt] = cpuOracleRMSNorm(cpuOracleMatVec(wk, x[tt], nKV*hd, H), knw, eps)
			v[tt] = cpuOracleMatVec(wv, x[tt], nKV*hd, H)
			for h := 0; h < nH; h++ {
				cpuOracleRope(q[tt][h*hd:(h+1)*hd], tt, hd, theta)
			}
			for h := 0; h < nKV; h++ {
				cpuOracleRope(k[tt][h*hd:(h+1)*hd], tt, hd, theta)
			}
		}
		scale := float32(1.0 / math.Sqrt(float64(hd)))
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
			attnOut := cpuOracleMatVec(wo, concat, H, nH*hd)
			nout := cpuOracleRMSNorm(attnOut, postAttn, eps)
			for i := 0; i < H; i++ {
				x[tt][i] += nout[i]
			}
		}

		for tt := 0; tt < seq; tt++ {
			gate := cpuOracleMatVec(wg, x[tt], I, H)
			up := cpuOracleMatVec(wu, x[tt], I, H)
			for i := 0; i < I; i++ {
				gate[i] = cpuOracleSilu(gate[i]) * up[i]
			}
			mlpOut := cpuOracleMatVec(wd, gate, H, I)
			nout := cpuOracleRMSNorm(mlpOut, postFFN, eps)
			for i := 0; i < H; i++ {
				x[tt][i] += nout[i]
			}
		}
	}

	norm := cpuOracleTensor(t, m, "model.norm.weight")
	logits := make([][]float32, seq)
	for tt := 0; tt < seq; tt++ {
		xf := cpuOracleRMSNorm(x[tt], norm, eps)
		logits[tt] = cpuOracleMatVec(embed, xf, V, H) // tied head: logits = E @ xf
	}
	return logits
}

func cpuOracleMaxAbsDiff(a, b []float32) float64 {
	var mx float64
	for i := range a {
		d := math.Abs(float64(a[i] - b[i]))
		if d > mx {
			mx = d
		}
	}
	return mx
}

func TestOlmo2CPUNumericOracle(t *testing.T) {
	m := newOlmo2OracleModel()
	if err := m.Cfg.deriveConfigAxes(configJSONHints{}); err != nil {
		t.Fatalf("deriveConfigAxes: %v", err)
	}
	if m.Cfg.BlockTopology != PostNorm {
		t.Fatalf("olmo2 derived topology = %v, want PostNorm", m.Cfg.BlockTopology)
	}
	if !m.Cfg.QKNorm {
		t.Fatal("olmo2 derived QKNorm = false, want true (OLMo2 always carries qk-norms)")
	}

	ids := []int{3, 17, 5, 23, 41, 2, 19}
	ref := olmo2Reference(t, m, ids)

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
	extRef := olmo2Reference(t, m, append(append([]int(nil), ids...), next))
	if d := cpuOracleMaxAbsDiff(st, extRef[len(ids)]); d > cpuOracleTol {
		t.Errorf("Step logits: max|delta| vs reference = %.3e (tol %.0e)", d, cpuOracleTol)
	}
}

func qwenOracleCfg(modelType string) Config {
	return Config{
		HiddenSize:        24,
		NumLayers:         3,
		NumHeads:          4,
		NumKVHeads:        2,
		HeadDim:           8,
		IntermediateSize:  40,
		VocabSize:         53,
		ModelType:         modelType,
		RMSNormEps:        1e-5,
		RopeTheta:         10000,
		TieWordEmbeddings: true,
	}
}

func newQwenOracleModel(modelType string) *Model {
	cfg := qwenOracleCfg(modelType)
	nH, nKV, hd := cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim
	H, I, V := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize
	qwen3 := modelType == "qwen3"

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
		if qwen3 {
			tensors = append(tensors,
				ts{p + "self_attn.q_norm.weight", []int{hd}},
				ts{p + "self_attn.k_norm.weight", []int{hd}},
			)
		} else {
			tensors = append(tensors,
				ts{p + "self_attn.q_proj.bias", []int{nH * hd}},
				ts{p + "self_attn.k_proj.bias", []int{nKV * hd}},
				ts{p + "self_attn.v_proj.bias", []int{nKV * hd}},
			)
		}
		tensors = append(tensors,
			ts{p + "post_attention_layernorm.weight", []int{H}},
			ts{p + "mlp.gate_proj.weight", []int{I, H}},
			ts{p + "mlp.up_proj.weight", []int{I, H}},
			ts{p + "mlp.down_proj.weight", []int{H, I}},
		)
	}
	tensors = append(tensors, ts{"model.norm.weight", []int{H}})

	man, raw := synthBuildRaw(tensors, func(name string, next func() float32) float32 {
		if isCPUOracleNormWeight(name) {
			return 1 + 0.25*next()
		}
		return synthMatmulFill(name, next)
	})
	return &Model{Cfg: cfg, manifest: man, raw: raw}
}

func qwenReference(t *testing.T, m *Model, ids []int, qwen3 bool) [][]float32 {
	t.Helper()
	cfg := m.Cfg
	H, I, V := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize
	nH, nKV, hd := cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim
	grp := nH / nKV
	eps := float32(cfg.RMSNormEps)
	theta := cfg.RopeTheta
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
		inNorm := cpuOracleTensor(t, m, p+"input_layernorm.weight")
		wq := cpuOracleTensor(t, m, p+"self_attn.q_proj.weight")
		wk := cpuOracleTensor(t, m, p+"self_attn.k_proj.weight")
		wv := cpuOracleTensor(t, m, p+"self_attn.v_proj.weight")
		wo := cpuOracleTensor(t, m, p+"self_attn.o_proj.weight")
		postNorm := cpuOracleTensor(t, m, p+"post_attention_layernorm.weight")
		wg := cpuOracleTensor(t, m, p+"mlp.gate_proj.weight")
		wu := cpuOracleTensor(t, m, p+"mlp.up_proj.weight")
		wd := cpuOracleTensor(t, m, p+"mlp.down_proj.weight")

		q := make([][]float32, seq)
		k := make([][]float32, seq)
		v := make([][]float32, seq)
		for tt := 0; tt < seq; tt++ {
			xn := cpuOracleRMSNorm(x[tt], inNorm, eps)
			q[tt] = cpuOracleMatVec(wq, xn, nH*hd, H)
			k[tt] = cpuOracleMatVec(wk, xn, nKV*hd, H)
			v[tt] = cpuOracleMatVec(wv, xn, nKV*hd, H)
			if qwen3 {
				qnw := cpuOracleTensor(t, m, p+"self_attn.q_norm.weight")
				knw := cpuOracleTensor(t, m, p+"self_attn.k_norm.weight")
				for h := 0; h < nH; h++ {
					copy(q[tt][h*hd:(h+1)*hd], cpuOracleRMSNorm(q[tt][h*hd:(h+1)*hd], qnw, eps))
				}
				for h := 0; h < nKV; h++ {
					copy(k[tt][h*hd:(h+1)*hd], cpuOracleRMSNorm(k[tt][h*hd:(h+1)*hd], knw, eps))
				}
			} else {
				addVec(q[tt], cpuOracleTensor(t, m, p+"self_attn.q_proj.bias"))
				addVec(k[tt], cpuOracleTensor(t, m, p+"self_attn.k_proj.bias"))
				addVec(v[tt], cpuOracleTensor(t, m, p+"self_attn.v_proj.bias"))
			}
			for h := 0; h < nH; h++ {
				cpuOracleRope(q[tt][h*hd:(h+1)*hd], tt, hd, theta)
			}
			for h := 0; h < nKV; h++ {
				cpuOracleRope(k[tt][h*hd:(h+1)*hd], tt, hd, theta)
			}
		}
		scale := float32(1.0 / math.Sqrt(float64(hd)))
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
			attnOut := cpuOracleMatVec(wo, concat, H, nH*hd)
			for i := 0; i < H; i++ {
				x[tt][i] += attnOut[i]
			}
		}

		for tt := 0; tt < seq; tt++ {
			xn := cpuOracleRMSNorm(x[tt], postNorm, eps)
			gate := cpuOracleMatVec(wg, xn, I, H)
			up := cpuOracleMatVec(wu, xn, I, H)
			for i := 0; i < I; i++ {
				gate[i] = cpuOracleSilu(gate[i]) * up[i]
			}
			mlpOut := cpuOracleMatVec(wd, gate, H, I)
			for i := 0; i < H; i++ {
				x[tt][i] += mlpOut[i]
			}
		}
	}

	norm := cpuOracleTensor(t, m, "model.norm.weight")
	logits := make([][]float32, seq)
	for tt := 0; tt < seq; tt++ {
		xf := cpuOracleRMSNorm(x[tt], norm, eps)
		logits[tt] = cpuOracleMatVec(embed, xf, V, H)
	}
	return logits
}

func TestQwenCPUNumericOracle(t *testing.T) {
	for _, lineage := range []struct {
		modelType string
		qwen3     bool
	}{
		{"qwen2", false},
		{"qwen3", true},
	} {
		t.Run(lineage.modelType, func(t *testing.T) {
			m := newQwenOracleModel(lineage.modelType)
			if err := m.Cfg.deriveConfigAxes(configJSONHints{}); err != nil {
				t.Fatalf("deriveConfigAxes: %v", err)
			}
			if m.Cfg.BlockTopology != PreNorm {
				t.Fatalf("%s derived topology = %v, want PreNorm", lineage.modelType, m.Cfg.BlockTopology)
			}
			if lineage.qwen3 && !m.Cfg.QKNorm {
				t.Fatal("qwen3 derived QKNorm = false, want true")
			}
			if !lineage.qwen3 && !m.Cfg.AttentionBias {
				t.Fatal("qwen2 derived AttentionBias = false, want true (legacy projection-bias default)")
			}

			ids := []int{3, 17, 5, 23, 41, 2, 19}
			ref := qwenReference(t, m, ids, lineage.qwen3)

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
			extRef := qwenReference(t, m, append(append([]int(nil), ids...), next), lineage.qwen3)
			if d := cpuOracleMaxAbsDiff(st, extRef[len(ids)]); d > cpuOracleTol {
				t.Errorf("Step logits: max|delta| vs reference = %.3e (tol %.0e)", d, cpuOracleTol)
			}
		})
	}
}

func TestQwenCPUNumericOracleIsSensitive(t *testing.T) {
	m := newQwenOracleModel("qwen3")
	if err := m.Cfg.deriveConfigAxes(configJSONHints{}); err != nil {
		t.Fatalf("deriveConfigAxes: %v", err)
	}
	ids := []int{3, 17, 5, 23, 41, 2, 19}
	ref := qwenReference(t, m, ids, true)

	meta := m.manifest["model.layers.0.self_attn.k_norm.weight"]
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
}

func TestOlmo2CPUNumericOracleIsSensitive(t *testing.T) {
	m := newOlmo2OracleModel()
	if err := m.Cfg.deriveConfigAxes(configJSONHints{}); err != nil {
		t.Fatalf("deriveConfigAxes: %v", err)
	}
	ids := []int{3, 17, 5, 23, 41, 2, 19}
	ref := olmo2Reference(t, m, ids)

	meta := m.manifest["model.layers.0.self_attn.q_proj.weight"]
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
}
