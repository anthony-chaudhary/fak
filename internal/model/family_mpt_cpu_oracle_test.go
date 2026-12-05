package model

import (
	"encoding/binary"
	"math"
	"strings"
	"testing"
)

const mptOracleAlibiBiasMax = 8.0

func mptOracleLayerNorm(x, w []float32, eps float32) []float32 {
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

func mptOracleGelu(z float32) float32 {
	z64 := float64(z)
	return float32(0.5 * z64 * (1 + math.Erf(z64/math.Sqrt2)))
}

func mptOracleAlibiSlopes(nHeads int, biasMax float64) []float64 {
	pow2 := 1
	for pow2 < nHeads {
		pow2 *= 2
	}
	full := make([]float64, pow2)
	for i := 0; i < pow2; i++ {
		full[i] = 1.0 / math.Pow(2, float64(i+1)*(biasMax/float64(pow2)))
	}
	if pow2 == nHeads {
		return full
	}
	reordered := make([]float64, 0, pow2)
	for i := 1; i < pow2; i += 2 {
		reordered = append(reordered, full[i])
	}
	for i := 0; i < pow2; i += 2 {
		reordered = append(reordered, full[i])
	}
	return reordered[:nHeads]
}

func mptOracleMatVec(w, x []float32, out, in int) []float32 {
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

func mptOracleSoftmax(s []float32) {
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

func mptOracleCfg(nHeads, headDim int) Config {
	hidden := nHeads * headDim
	return Config{
		HiddenSize:        hidden,
		NumLayers:         3,
		NumHeads:          nHeads,
		IntermediateSize:  4 * hidden,
		VocabSize:         53,
		ModelType:         "mpt",
		RMSNormEps:        1e-5, // MPT layer_norm_epsilon
		RopeTheta:         10000,
		TieWordEmbeddings: true,
	}
}

func mptOracleIsNormWeight(name string) bool {
	return strings.HasSuffix(name, "norm_1.weight") ||
		strings.HasSuffix(name, "norm_2.weight") ||
		name == "transformer.norm_f.weight"
}

func mptOracleBlockPrefix(l int) string { return "transformer.blocks." + itoa(l) + "." }

func newMPTOracleModel(t *testing.T, nHeads, headDim int) *Model {
	t.Helper()
	cfg := mptOracleCfg(nHeads, headDim)
	if err := cfg.deriveConfigAxes(configJSONHints{}); err != nil {
		t.Fatalf("deriveConfigAxes: %v", err)
	}
	H, I, V := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize

	type ts = synthTensor
	var tensors []ts
	tensors = append(tensors, ts{"transformer.wte.weight", []int{V, H}})
	for l := 0; l < cfg.NumLayers; l++ {
		p := mptOracleBlockPrefix(l)
		tensors = append(tensors,
			ts{p + "norm_1.weight", []int{H}},
			ts{p + "attn.Wqkv.weight", []int{3 * H, H}},
			ts{p + "attn.out_proj.weight", []int{H, H}},
			ts{p + "norm_2.weight", []int{H}},
			ts{p + "ffn.up_proj.weight", []int{I, H}},
			ts{p + "ffn.down_proj.weight", []int{H, I}},
		)
	}
	tensors = append(tensors, ts{"transformer.norm_f.weight", []int{H}})

	man, raw := synthBuildRaw(tensors, func(name string, next func() float32) float32 {
		switch {
		case mptOracleIsNormWeight(name):
			return 1 + 0.25*next() // distinct non-unit gains, well-conditioned
		case name == "transformer.wte.weight":
			return next() * 0.2 // wider so distinct ids separate cleanly
		}
		return next() * 0.1
	})

	if err := materializeMPTTensors(cfg, man); err != nil {
		t.Fatalf("materializeMPTTensors: %v", err)
	}
	if err := splitFusedProjections(cfg, man); err != nil {
		t.Fatalf("splitFusedProjections: %v", err)
	}
	return &Model{Cfg: cfg, manifest: man, raw: raw}
}

func mptReference(t *testing.T, m *Model, ids []int) [][]float32 {
	t.Helper()
	cfg := m.Cfg
	H, I, V := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize
	nH := cfg.NumHeads
	hd := H / nH // MPT: head_dim = d_model / n_heads
	eps := float32(cfg.RMSNormEps)
	seq := len(ids)

	slopes := mptOracleAlibiSlopes(nH, mptOracleAlibiBiasMax)
	keyLen := seq

	embed := cpuOracleTensorMPT(t, m, "transformer.wte.weight")
	x := make([][]float32, seq)
	for tt, id := range ids {
		x[tt] = append([]float32(nil), embed[id*H:(id+1)*H]...)
	}

	for l := 0; l < cfg.NumLayers; l++ {
		p := mptOracleBlockPrefix(l)
		norm1 := cpuOracleTensorMPT(t, m, p+"norm_1.weight")
		wqkv := cpuOracleTensorMPT(t, m, p+"attn.Wqkv.weight")
		wo := cpuOracleTensorMPT(t, m, p+"attn.out_proj.weight")
		norm2 := cpuOracleTensorMPT(t, m, p+"norm_2.weight")
		wup := cpuOracleTensorMPT(t, m, p+"ffn.up_proj.weight")
		wdown := cpuOracleTensorMPT(t, m, p+"ffn.down_proj.weight")

		q := make([][]float32, seq)
		k := make([][]float32, seq)
		v := make([][]float32, seq)
		for tt := 0; tt < seq; tt++ {
			xn := mptOracleLayerNorm(x[tt], norm1, eps)
			mixed := mptOracleMatVec(wqkv, xn, 3*H, H)
			q[tt] = append([]float32(nil), mixed[0:H]...)
			k[tt] = append([]float32(nil), mixed[H:2*H]...)
			v[tt] = append([]float32(nil), mixed[2*H:3*H]...)
		}
		scale := float32(1.0 / math.Sqrt(float64(hd)))
		for tt := 0; tt < seq; tt++ {
			concat := make([]float32, H)
			for h := 0; h < nH; h++ {
				qh := q[tt][h*hd : (h+1)*hd]
				scores := make([]float32, tt+1)
				for j := 0; j <= tt; j++ {
					kh := k[j][h*hd : (h+1)*hd]
					var s float32
					for d := 0; d < hd; d++ {
						s += qh[d] * kh[d]
					}
					scores[j] = s*scale + float32(slopes[h]*float64(j-keyLen+1))
				}
				mptOracleSoftmax(scores)
				o := concat[h*hd : (h+1)*hd]
				for j := 0; j <= tt; j++ {
					vh := v[j][h*hd : (h+1)*hd]
					for d := 0; d < hd; d++ {
						o[d] += scores[j] * vh[d]
					}
				}
			}
			attnOut := mptOracleMatVec(wo, concat, H, H)
			for i := 0; i < H; i++ {
				x[tt][i] += attnOut[i]
			}
		}

		for tt := 0; tt < seq; tt++ {
			xn := mptOracleLayerNorm(x[tt], norm2, eps)
			up := mptOracleMatVec(wup, xn, I, H)
			for i := 0; i < I; i++ {
				up[i] = mptOracleGelu(up[i])
			}
			mlpOut := mptOracleMatVec(wdown, up, H, I)
			for i := 0; i < H; i++ {
				x[tt][i] += mlpOut[i]
			}
		}
	}

	normF := cpuOracleTensorMPT(t, m, "transformer.norm_f.weight")
	logits := make([][]float32, seq)
	for tt := 0; tt < seq; tt++ {
		xf := mptOracleLayerNorm(x[tt], normF, eps)
		logits[tt] = mptOracleMatVec(embed, xf, V, H) // lm_head tied to wte
	}
	return logits
}

func cpuOracleTensorMPT(t *testing.T, m *Model, name string) []float32 {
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

func mptOracleMaxAbsDiff(a, b []float32) float64 {
	var mx float64
	for i := range a {
		d := math.Abs(float64(a[i] - b[i]))
		if d > mx {
			mx = d
		}
	}
	return mx
}

func TestMPTCPUNumericOracle(t *testing.T) {
	for _, lineage := range []struct {
		name    string
		nHeads  int
		headDim int
	}{
		{"heads_pow2", 4, 8},
		{"heads_nonpow2", 6, 4},
	} {
		t.Run(lineage.name, func(t *testing.T) {
			m := newMPTOracleModel(t, lineage.nHeads, lineage.headDim)
			if m.Cfg.BlockTopology != PreNorm {
				t.Fatalf("mpt derived topology = %v, want PreNorm", m.Cfg.BlockTopology)
			}
			if !m.Cfg.LayerNorm {
				t.Fatal("mpt derived LayerNorm = false, want true (norm_1/norm_2 are nn.LayerNorm)")
			}
			if !m.Cfg.DenseMLP {
				t.Fatal("mpt derived DenseMLP = false, want true (MptMLP has no gate branch)")
			}
			if !m.Cfg.ActGeluErf {
				t.Fatal("mpt derived ActGeluErf = false, want true (nn.GELU(approximate=\"none\"))")
			}
			if !m.Cfg.Alibi {
				t.Fatal("mpt derived Alibi = false, want true (MPT is ALiBi, not RoPE)")
			}
			if m.Cfg.NumKVHeads != lineage.nHeads {
				t.Fatalf("mpt derived NumKVHeads = %d, want %d (default MPT is multi-head)", m.Cfg.NumKVHeads, lineage.nHeads)
			}
			if m.Cfg.HeadDim != lineage.headDim {
				t.Fatalf("mpt derived HeadDim = %d, want %d (d_model/n_heads)", m.Cfg.HeadDim, lineage.headDim)
			}

			ids := []int{3, 17, 5, 23, 41, 2, 19}
			ref := mptReference(t, m, ids)

			act := m.Forward(ids)
			for tt := range ids {
				if d := mptOracleMaxAbsDiff(act.Logits[tt], ref[tt]); d > cpuOracleTol {
					t.Errorf("Forward logits pos %d: max|delta| vs reference = %.3e (tol %.0e)", tt, d, cpuOracleTol)
				}
			}

			s := m.NewSession()
			pf := s.Prefill(ids)
			if d := mptOracleMaxAbsDiff(pf, ref[len(ids)-1]); d > cpuOracleTol {
				t.Errorf("Prefill last logits: max|delta| vs reference = %.3e (tol %.0e)", d, cpuOracleTol)
			}
			next := 11
			st := s.Step(next)
			extRef := mptReference(t, m, append(append([]int(nil), ids...), next))
			if d := mptOracleMaxAbsDiff(st, extRef[len(ids)]); d > cpuOracleTol {
				t.Errorf("Step logits: max|delta| vs reference = %.3e (tol %.0e)", d, cpuOracleTol)
			}
		})
	}
}

func TestMPTCPUNumericOracleIsSensitive(t *testing.T) {
	m := newMPTOracleModel(t, 4, 8)
	ids := []int{3, 17, 5, 23, 41, 2, 19}
	ref := mptReference(t, m, ids)

	meta := m.manifest["transformer.blocks.0.norm_1.weight"]
	orig := math.Float32frombits(binary.LittleEndian.Uint32(m.raw[meta.Offset:]))
	binary.LittleEndian.PutUint32(m.raw[meta.Offset:], math.Float32bits(orig+0.5))

	act := m.Forward(ids)
	var worst float64
	for tt := range ids {
		if d := mptOracleMaxAbsDiff(act.Logits[tt], ref[tt]); d > worst {
			worst = d
		}
	}
	if worst <= cpuOracleTol {
		t.Fatalf("perturbed fixture still within tolerance (max|delta|=%.3e) — the oracle is vacuous", worst)
	}
}

func TestMPTCPUNumericOracleWqkvSplitIsLive(t *testing.T) {
	m := newMPTOracleModel(t, 4, 8)
	H := m.Cfg.HiddenSize
	ids := []int{3, 17, 5, 23, 41, 2, 19}
	ref := mptReference(t, m, ids)

	meta := m.manifest["transformer.blocks.0.attn.Wqkv.weight"]
	off := meta.Offset + H*H*4
	orig := math.Float32frombits(binary.LittleEndian.Uint32(m.raw[off:]))
	binary.LittleEndian.PutUint32(m.raw[off:], math.Float32bits(orig+0.5))

	act := m.Forward(ids)
	var worst float64
	for tt := range ids {
		if d := mptOracleMaxAbsDiff(act.Logits[tt], ref[tt]); d > worst {
			worst = d
		}
	}
	if worst <= cpuOracleTol {
		t.Fatalf("perturbing the fused Wqkv k-chunk left the comparison green (max|delta|=%.3e) — the split is not in the compared surface", worst)
	}
}
