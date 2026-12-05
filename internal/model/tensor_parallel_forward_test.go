package model

import (
	"encoding/binary"
	"math"
	"sort"
	"testing"
)

func tpFwdBaseCfg() Config {
	return Config{
		HiddenSize: 64, NumLayers: 3, NumHeads: 8, NumKVHeads: 4, HeadDim: 8,
		IntermediateSize: 96, VocabSize: 40, RMSNormEps: 1e-5, RopeTheta: 10000,
		ModelType: "llama", EOSTokenID: -1,
	}
}

type tpTensor struct {
	shape []int
	vals  []float32
}

func tpInjectTensors(m *Model, extra map[string]tpTensor) {
	names := make([]string, 0, len(extra))
	for n := range extra {
		names = append(names, n)
	}
	sort.Strings(names) // deterministic offsets
	base := len(m.raw)
	var add []byte
	for _, n := range names {
		t := extra[n]
		m.manifest[n] = tensorMeta{Dtype: "F32", Shape: t.shape, Offset: base + len(add), Nbytes: len(t.vals) * 4}
		for _, f := range t.vals {
			var b [4]byte
			binary.LittleEndian.PutUint32(b[:], math.Float32bits(f))
			add = append(add, b[:]...)
		}
	}
	m.raw = append(m.raw, add...)
}

func tpInjectQKNorm(m *Model) {
	cfg := m.Cfg
	extra := map[string]tpTensor{}
	for l := 0; l < cfg.NumLayers; l++ {
		for _, suffix := range []string{"q_norm", "k_norm"} {
			vals := make([]float32, cfg.HeadDim)
			for i := range vals {
				vals[i] = 0.9 + 0.2*float32(i%5)/4 // [0.9,1.1]
			}
			extra[layerName(l, "self_attn."+suffix+".weight")] = tpTensor{shape: []int{cfg.HeadDim}, vals: vals}
		}
	}
	tpInjectTensors(m, extra)
}

func tpInjectBiases(m *Model) {
	cfg := m.Cfg
	H, I, hd := cfg.HiddenSize, cfg.IntermediateSize, cfg.HeadDim
	nH, nKV := cfg.NumHeads, cfg.NumKVHeads
	rnd := func(n int, seed uint64) []float32 { return tpRand(n, seed) }
	extra := map[string]tpTensor{}
	for l := 0; l < cfg.NumLayers; l++ {
		ul := uint64(l + 1)
		extra[layerName(l, "self_attn.q_proj.bias")] = tpTensor{[]int{nH * hd}, rnd(nH*hd, 100*ul+1)}
		extra[layerName(l, "self_attn.k_proj.bias")] = tpTensor{[]int{nKV * hd}, rnd(nKV*hd, 100*ul+2)}
		extra[layerName(l, "self_attn.v_proj.bias")] = tpTensor{[]int{nKV * hd}, rnd(nKV*hd, 100*ul+3)}
		extra[layerName(l, "self_attn.o_proj.bias")] = tpTensor{[]int{H}, rnd(H, 100*ul+4)}
		extra[layerName(l, "mlp.gate_proj.bias")] = tpTensor{[]int{I}, rnd(I, 100*ul+5)}
		extra[layerName(l, "mlp.up_proj.bias")] = tpTensor{[]int{I}, rnd(I, 100*ul+6)}
		extra[layerName(l, "mlp.down_proj.bias")] = tpTensor{[]int{H}, rnd(H, 100*ul+7)}
	}
	tpInjectTensors(m, extra)
}

type tpFeatureVariant struct {
	name   string
	cfg    func() Config
	inject func(*Model)
}

func tpFeatureVariants() []tpFeatureVariant {
	return []tpFeatureVariant{
		{"basic", tpFwdBaseCfg, nil},
		{"softcap", func() Config { c := tpFwdBaseCfg(); c.AttnSoftcap = 30; return c }, nil},
		{"gate", func() Config { c := tpFwdBaseCfg(); c.AttnOutputGate = true; return c }, nil},
		{"alibi", func() Config { c := tpFwdBaseCfg(); c.Alibi = true; return c }, nil},
		{"window", func() Config { c := tpFwdBaseCfg(); c.Window = []int{2, 2, 2}; return c }, nil},
		{"gelu", func() Config { c := tpFwdBaseCfg(); c.ActGeluTanh = true; return c }, nil},
		{"qknorm", func() Config { c := tpFwdBaseCfg(); c.QKNorm = true; return c }, tpInjectQKNorm},
		{"bias", tpFwdBaseCfg, tpInjectBiases},
	}
}

func tpBuildVariant(v tpFeatureVariant) *Model {
	m := NewSynthetic(v.cfg())
	if v.inject != nil {
		v.inject(m)
	}
	return m
}

func tpRows(seq, hidden int, seed uint64) [][]float32 {
	x := make([][]float32, seq)
	for t := 0; t < seq; t++ {
		x[t] = tpRand(hidden, seed+uint64(t)*7+1)
	}
	return x
}

func bitExactRows(a, b [][]float32) (bool, float64) {
	exact := true
	mx := 0.0
	for t := range a {
		for i := range a[t] {
			if math.Float32bits(a[t][i]) != math.Float32bits(b[t][i]) {
				exact = false
			}
			if d := math.Abs(float64(a[t][i] - b[t][i])); d > mx {
				mx = d
			}
		}
	}
	return exact, mx
}

func TestTPForwardRanks1MatchesLive(t *testing.T) {
	const seq = 6
	for _, v := range tpFeatureVariants() {
		t.Run(v.name, func(t *testing.T) {
			m := tpBuildVariant(v)
			cfg := m.Cfg
			xn := tpRows(seq, cfg.HiddenSize, uint64(len(v.name))*13+1)
			rp := newRopeForLayer(cfg, 0, seq)

			attnPlan, err := NewTPPlan(cfg.NumKVHeads, 1)
			if err != nil {
				t.Fatalf("attn plan: %v", err)
			}
			gotAttn, err := m.tpAttnLayer(0, xn, rp, attnPlan, LocalCollective{})
			if err != nil {
				t.Fatalf("tpAttnLayer: %v", err)
			}
			refAttn := m.attnSeq(0, xn, rp)
			if exact, mx := bitExactRows(gotAttn, refAttn); !exact {
				t.Fatalf("[%s] tpAttnLayer(ranks=1) != attnSeq: max|Δ|=%.3e (want bit-exact 0)", v.name, mx)
			}

			ffnPlan, err := NewTPPlan(cfg.IntermediateSize, 1)
			if err != nil {
				t.Fatalf("ffn plan: %v", err)
			}
			gotFFN, err := m.tpFFNLayer(0, xn, ffnPlan, LocalCollective{})
			if err != nil {
				t.Fatalf("tpFFNLayer: %v", err)
			}
			refFFN := m.mlpSeq(0, xn)
			if exact, mx := bitExactRows(gotFFN, refFFN); !exact {
				t.Fatalf("[%s] tpFFNLayer(ranks=1) != mlpSeq: max|Δ|=%.3e (want bit-exact 0)", v.name, mx)
			}
		})
	}
}

func TestTPForwardColumnParallelBandDisjoint(t *testing.T) {
	const seq = 6
	for _, v := range tpFeatureVariants() {
		t.Run(v.name, func(t *testing.T) {
			m := tpBuildVariant(v)
			cfg := m.Cfg
			hd, nH := cfg.HeadDim, cfg.NumHeads
			grp := cfg.GroupSize()
			xn := tpRows(seq, cfg.HiddenSize, uint64(len(v.name))*29+3)
			rp := newRopeForLayer(cfg, 0, seq)

			full, err := m.tpAttnBandPreProj(0, xn, rp, attnHeadBand{KVLo: 0, KVHi: cfg.NumKVHeads, QLo: 0, QHi: nH})
			if err != nil {
				t.Fatalf("full band: %v", err)
			}
			for _, ranks := range []int{1, 2, 4} {
				if ranks > cfg.NumKVHeads {
					continue
				}
				plan, err := NewTPPlan(cfg.NumKVHeads, ranks)
				if err != nil {
					t.Fatalf("plan ranks=%d: %v", ranks, err)
				}
				concat := make([][]float32, seq)
				for t2 := 0; t2 < seq; t2++ {
					concat[t2] = make([]float32, 0, nH*hd)
				}
				for _, s := range plan.Shards {
					band := attnBandForShard(s, grp)
					part, err := m.tpAttnBandPreProj(0, xn, rp, band)
					if err != nil {
						t.Fatalf("band %v: %v", band, err)
					}
					for t2 := 0; t2 < seq; t2++ {
						concat[t2] = append(concat[t2], part[t2]...)
					}
				}
				if exact, mx := bitExactRows(concat, full); !exact {
					t.Fatalf("[%s] ranks=%d concat band != full band: max|Δ|=%.3e (want bit-exact 0)", v.name, ranks, mx)
				}
			}
		})
	}
}

func TestTPForwardReductionRankOrderPinned(t *testing.T) {
	const seq = 5
	for _, v := range tpFeatureVariants() {
		t.Run(v.name, func(t *testing.T) {
			m := tpBuildVariant(v)
			cfg := m.Cfg
			xn := tpRows(seq, cfg.HiddenSize, uint64(len(v.name))*37+5)
			rp := newRopeForLayer(cfg, 0, seq)
			for _, ranks := range []int{1, 2, 4} {
				if ranks <= cfg.NumKVHeads {
					plan, _ := NewTPPlan(cfg.NumKVHeads, ranks)
					got, err := m.tpAttnLayer(0, xn, rp, plan, LocalCollective{})
					if err != nil {
						t.Fatalf("tpAttnLayer ranks=%d: %v", ranks, err)
					}
					ref, err := m.tpAttnLayerReference(0, xn, rp, plan)
					if err != nil {
						t.Fatalf("tpAttnLayerReference ranks=%d: %v", ranks, err)
					}
					if exact, mx := bitExactRows(got, ref); !exact {
						t.Fatalf("[%s] attn ranks=%d != rank-order ref: max|Δ|=%.3e", v.name, ranks, mx)
					}
				}
			}
			for _, ranks := range []int{1, 2, 3, 4, 8} {
				if ranks > cfg.IntermediateSize {
					continue
				}
				plan, _ := NewTPPlan(cfg.IntermediateSize, ranks)
				got, err := m.tpFFNLayer(0, xn, plan, LocalCollective{})
				if err != nil {
					t.Fatalf("tpFFNLayer ranks=%d: %v", ranks, err)
				}
				ref, err := m.tpFFNLayerReference(0, xn, plan)
				if err != nil {
					t.Fatalf("tpFFNLayerReference ranks=%d: %v", ranks, err)
				}
				if exact, mx := bitExactRows(got, ref); !exact {
					t.Fatalf("[%s] ffn ranks=%d != rank-order ref: max|Δ|=%.3e", v.name, ranks, mx)
				}
			}
		})
	}
}

func TestTPForwardWithinRoundOff(t *testing.T) {
	const seq = 6
	for _, v := range tpFeatureVariants() {
		t.Run(v.name, func(t *testing.T) {
			m := tpBuildVariant(v)
			cfg := m.Cfg
			xn := tpRows(seq, cfg.HiddenSize, uint64(len(v.name))*41+7)
			rp := newRopeForLayer(cfg, 0, seq)

			refAttn := m.attnSeq(0, xn, rp)
			for _, ranks := range []int{2, 4} {
				if ranks > cfg.NumKVHeads {
					continue
				}
				plan, _ := NewTPPlan(cfg.NumKVHeads, ranks)
				got, err := m.tpAttnLayer(0, xn, rp, plan, LocalCollective{})
				if err != nil {
					t.Fatalf("tpAttnLayer ranks=%d: %v", ranks, err)
				}
				rel, absSmall := maxRelAbsRows(got, refAttn)
				if rel > 1e-3 || absSmall > 1e-3 {
					t.Fatalf("[%s] attn ranks=%d vs attnSeq: rel=%.3e absSmall=%.3e exceeds round-off", v.name, ranks, rel, absSmall)
				}
			}

			refFFN := m.mlpSeq(0, xn)
			for _, ranks := range []int{2, 4, 8} {
				if ranks > cfg.IntermediateSize {
					continue
				}
				plan, _ := NewTPPlan(cfg.IntermediateSize, ranks)
				got, err := m.tpFFNLayer(0, xn, plan, LocalCollective{})
				if err != nil {
					t.Fatalf("tpFFNLayer ranks=%d: %v", ranks, err)
				}
				rel, absSmall := maxRelAbsRows(got, refFFN)
				if rel > 1e-3 || absSmall > 1e-3 {
					t.Fatalf("[%s] ffn ranks=%d vs mlpSeq: rel=%.3e absSmall=%.3e exceeds round-off", v.name, ranks, rel, absSmall)
				}
			}
		})
	}
}

func TestForwardTPMatchesForward(t *testing.T) {
	ids := []int{1, 2, 3, 4, 5, 6}
	combos := []struct{ attn, ffn int }{{1, 1}, {2, 2}, {4, 4}, {2, 8}, {4, 3}}
	for _, v := range tpFeatureVariants() {
		t.Run(v.name, func(t *testing.T) {
			m := tpBuildVariant(v)
			full := m.Forward(ids)
			for _, c := range combos {
				act, err := m.ForwardTP(ids, TPConfig{AttnRanks: c.attn, FFNRanks: c.ffn, Coll: LocalCollective{}})
				if err != nil {
					t.Fatalf("[%s] ForwardTP(a=%d,f=%d): %v", v.name, c.attn, c.ffn, err)
				}
				for pos := range full.Logits {
					if argmax(act.Logits[pos]) != argmax(full.Logits[pos]) {
						t.Fatalf("[%s] a=%d f=%d pos %d argmax tp=%d forward=%d",
							v.name, c.attn, c.ffn, pos, argmax(act.Logits[pos]), argmax(full.Logits[pos]))
					}
				}
				exact, mxLogits := bitExactRows(act.Logits, full.Logits)
				if c.attn == 1 && c.ffn == 1 {
					if !exact {
						t.Fatalf("[%s] ForwardTP(ranks=1) logits != Forward: max|Δ|=%.3e (want bit-exact 0)", v.name, mxLogits)
					}
				} else if mxLogits > 5e-3 {
					t.Fatalf("[%s] a=%d f=%d logits max|Δ|=%.3e exceeds round-off bound", v.name, c.attn, c.ffn, mxLogits)
				}
			}
		})
	}
}

func TestForwardTPFailsClosed(t *testing.T) {
	ids := []int{1, 2, 3}

	moe := tpFwdBaseCfg()
	moe.NumExperts = 4
	moe.NumExpertsPerTok = 2
	if _, err := (&Model{Cfg: moe}).ForwardTP(ids, TPConfig{}); err == nil {
		t.Fatalf("ForwardTP should reject MoE")
	}

	dm := tpFwdBaseCfg()
	dm.DenseMLP = true
	if _, err := (&Model{Cfg: dm}).ForwardTP(ids, TPConfig{}); err == nil {
		t.Fatalf("ForwardTP should reject DenseMLP")
	}

	pr := tpFwdBaseCfg()
	pr.BlockTopology = ParallelResidual
	if _, err := (&Model{Cfg: pr}).ForwardTP(ids, TPConfig{}); err == nil {
		t.Fatalf("ForwardTP should reject ParallelResidual")
	}

	la := tpFwdBaseCfg()
	la.LayerTypes = []string{"linear_attention", "full_attention", "full_attention"}
	if _, err := (&Model{Cfg: la}).ForwardTP(ids, TPConfig{}); err == nil {
		t.Fatalf("ForwardTP should reject linear-attention layers")
	}

	glm := tpFwdBaseCfg()
	glm.ModelType = "glm_moe_dsa"
	if _, err := (&Model{Cfg: glm}).ForwardTP(ids, TPConfig{}); err == nil {
		t.Fatalf("ForwardTP should reject glm_moe_dsa")
	}

	missing := NewSynthetic(tpFwdBaseCfg())
	delete(missing.manifest, layerName(0, "self_attn.q_proj.weight"))
	if _, err := missing.ForwardTP(ids, TPConfig{AttnRanks: 2, FFNRanks: 2, Coll: LocalCollective{}}); err == nil {
		t.Fatalf("ForwardTP should reject a model missing an f32-resident projection")
	}
}

func TestForwardTPRankCountClamped(t *testing.T) {
	m := NewSynthetic(tpFwdBaseCfg())
	ids := []int{1, 2, 3, 4}
	full := m.Forward(ids)
	act, err := m.ForwardTP(ids, TPConfig{AttnRanks: 64, FFNRanks: 1024, Coll: LocalCollective{}})
	if err != nil {
		t.Fatalf("ForwardTP with over-large ranks should clamp, got: %v", err)
	}
	for pos := range full.Logits {
		if argmax(act.Logits[pos]) != argmax(full.Logits[pos]) {
			t.Fatalf("clamped ForwardTP pos %d argmax mismatch", pos)
		}
	}
}
