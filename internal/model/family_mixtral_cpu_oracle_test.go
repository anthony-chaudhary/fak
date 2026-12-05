package model

import (
	"encoding/binary"
	"math"
	"sort"
	"strconv"
	"testing"
)

func mixtralOracleLayerSrc(l int) string { return "model.layers." + strconv.Itoa(l) + "." }

func mixtralOracleRouterSrc(l int) string {
	return mixtralOracleLayerSrc(l) + "block_sparse_moe.gate.weight"
}

func mixtralOracleExpertSrc(l, e int, w string) string {
	return mixtralOracleLayerSrc(l) + "block_sparse_moe.experts." + strconv.Itoa(e) + "." + w + ".weight"
}

func mixtralOracleSoftmaxOver(z []float32) []float32 {
	out := append([]float32(nil), z...)
	cpuOracleSoftmax(out)
	return out
}

type mixtralOraclePick struct {
	expert int
	weight float32
}

type mixtralOracleSpec struct {
	layers  int
	heads   int
	kvHeads int
	headDim int
	hidden  int
	inter   int
	vocab   int
	experts int
	topK    int
	theta   float64
	eps     float32

	normTopK bool
	tiedHead bool

	topKBeforeSoftmax bool
	weightExpertInput bool
	allExperts        bool
	swapW1W3          bool
	kvHeadModulo      bool
}

func mixtralOracleSpecFor(cfg Config) mixtralOracleSpec {
	return mixtralOracleSpec{
		layers:   cfg.NumLayers,
		heads:    cfg.NumHeads,
		kvHeads:  cfg.NumKVHeads,
		headDim:  cfg.HeadDim,
		hidden:   cfg.HiddenSize,
		inter:    cfg.IntermediateSize,
		vocab:    cfg.VocabSize,
		experts:  cfg.NumExperts,
		topK:     cfg.NumExpertsPerTok,
		theta:    cfg.RopeTheta,
		eps:      float32(cfg.RMSNormEps),
		normTopK: cfg.NormTopKProb,
		tiedHead: cfg.TieWordEmbeddings,
	}
}

func mixtralOracleRoute(logits []float32, spec mixtralOracleSpec) []mixtralOraclePick {
	E := len(logits)
	k := spec.topK
	if spec.allExperts {
		k = E
	}
	if k > E {
		k = E
	}
	if k < 1 {
		k = 1
	}

	order := func(score []float32) []int {
		idx := make([]int, E)
		for e := range idx {
			idx[e] = e
		}
		sort.SliceStable(idx, func(a, b int) bool { return score[idx[a]] > score[idx[b]] })
		return idx
	}

	if spec.topKBeforeSoftmax {
		idx := order(logits)
		top := make([]float32, k)
		for i := 0; i < k; i++ {
			top[i] = logits[idx[i]]
		}
		probs := mixtralOracleSoftmaxOver(top)
		picks := make([]mixtralOraclePick, k)
		for i := 0; i < k; i++ {
			picks[i] = mixtralOraclePick{expert: idx[i], weight: probs[i]}
		}
		return picks
	}

	probs := mixtralOracleSoftmaxOver(logits) // step 2: over ALL experts
	idx := order(probs)                       // step 3: topk AFTER the softmax
	picks := make([]mixtralOraclePick, k)
	var sum float32
	for i := 0; i < k; i++ {
		e := idx[i]
		picks[i] = mixtralOraclePick{expert: e, weight: probs[e]}
		sum += probs[e]
	}
	if spec.normTopK && sum != 0 { // step 4: renormalize the survivors
		for i := range picks {
			picks[i].weight /= sum
		}
	}
	return picks
}

func mixtralOracleCfg(topK int) Config {
	return Config{
		HiddenSize:       24,
		NumLayers:        3,
		NumHeads:         4,
		NumKVHeads:       2,
		HeadDim:          8,
		IntermediateSize: 40,
		VocabSize:        53,
		ModelType:        "mixtral",
		Architectures:    []string{"MixtralForCausalLM"},
		HiddenAct:        "silu",
		RMSNormEps:       1e-5,
		RopeTheta:        1000000, // Mixtral's published rope_theta
		NumExperts:       5,
		NumExpertsPerTok: topK,
	}
}

func mixtralOracleTensors(cfg Config) []synthTensor {
	nH, nKV, hd := cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim
	H, I, V, E := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize, cfg.NumExperts
	type ts = synthTensor
	out := []ts{{"model.embed_tokens.weight", []int{V, H}}}
	for l := 0; l < cfg.NumLayers; l++ {
		p := mixtralOracleLayerSrc(l)
		out = append(out,
			ts{p + "input_layernorm.weight", []int{H}},
			ts{p + "self_attn.q_proj.weight", []int{nH * hd, H}},
			ts{p + "self_attn.k_proj.weight", []int{nKV * hd, H}},
			ts{p + "self_attn.v_proj.weight", []int{nKV * hd, H}},
			ts{p + "self_attn.o_proj.weight", []int{H, nH * hd}},
			ts{p + "post_attention_layernorm.weight", []int{H}},
			ts{mixtralOracleRouterSrc(l), []int{E, H}},
		)
		for e := 0; e < E; e++ {
			out = append(out,
				ts{mixtralOracleExpertSrc(l, e, "w1"), []int{I, H}}, // gate
				ts{mixtralOracleExpertSrc(l, e, "w2"), []int{H, I}}, // down
				ts{mixtralOracleExpertSrc(l, e, "w3"), []int{I, H}}, // up
			)
		}
	}
	return append(out,
		ts{"model.norm.weight", []int{H}},
		ts{"lm_head.weight", []int{V, H}}, // untied
	)
}

func isMixtralOracleRouterTensor(name string) bool {
	const suffix = "block_sparse_moe.gate.weight"
	return len(name) >= len(suffix) && name[len(name)-len(suffix):] == suffix
}

func newMixtralOracleModel(t *testing.T, topK int) *Model {
	t.Helper()
	cfg := mixtralOracleCfg(topK)
	if err := cfg.deriveConfigAxes(configJSONHints{}); err != nil {
		t.Fatalf("deriveConfigAxes: %v", err)
	}
	man, raw := synthBuildRaw(mixtralOracleTensors(cfg), func(name string, next func() float32) float32 {
		switch {
		case isCPUOracleNormWeight(name):
			return 1 + 0.25*next() // distinct NON-UNIT RMSNorm gains
		case isMixtralOracleRouterTensor(name):
			return next() * 0.6 // wide enough that the per-expert logits separate
		}
		return synthMatmulFill(name, next)
	})
	m, err := newHFCheckpointModel(cfg, man, raw)
	if err != nil {
		t.Fatalf("newHFCheckpointModel(mixtral fixture): %v", err)
	}
	return m
}

func mixtralReference(t *testing.T, m *Model, ids []int, spec mixtralOracleSpec) [][]float32 {
	t.Helper()
	H, I, V := spec.hidden, spec.inter, spec.vocab
	nH, nKV, hd := spec.heads, spec.kvHeads, spec.headDim
	grp := nH / nKV
	eps, theta := spec.eps, spec.theta
	seq := len(ids)

	embed := cpuOracleTensor(t, m, "model.embed_tokens.weight")
	x := make([][]float32, seq)
	for tt, id := range ids {
		x[tt] = append([]float32(nil), embed[id*H:(id+1)*H]...)
	}

	for l := 0; l < spec.layers; l++ {
		p := mixtralOracleLayerSrc(l)
		inNorm := cpuOracleTensor(t, m, p+"input_layernorm.weight")
		wq := cpuOracleTensor(t, m, p+"self_attn.q_proj.weight")
		wk := cpuOracleTensor(t, m, p+"self_attn.k_proj.weight")
		wv := cpuOracleTensor(t, m, p+"self_attn.v_proj.weight")
		wo := cpuOracleTensor(t, m, p+"self_attn.o_proj.weight")
		postNorm := cpuOracleTensor(t, m, p+"post_attention_layernorm.weight")
		router := cpuOracleTensor(t, m, mixtralOracleRouterSrc(l))

		q := make([][]float32, seq)
		k := make([][]float32, seq)
		v := make([][]float32, seq)
		for tt := 0; tt < seq; tt++ {
			xn := cpuOracleRMSNorm(x[tt], inNorm, eps)
			q[tt] = cpuOracleMatVec(wq, xn, nH*hd, H) // bias=False everywhere
			k[tt] = cpuOracleMatVec(wk, xn, nKV*hd, H)
			v[tt] = cpuOracleMatVec(wv, xn, nKV*hd, H)
			for h := 0; h < nH; h++ {
				cpuOracleRope(q[tt][h*hd:(h+1)*hd], tt, hd, theta)
			}
			for h := 0; h < nKV; h++ {
				cpuOracleRope(k[tt][h*hd:(h+1)*hd], tt, hd, theta)
			}
		}
		scale := float32(1.0 / math.Sqrt(float64(hd))) // head_dim**-0.5
		for tt := 0; tt < seq; tt++ {
			concat := make([]float32, nH*hd)
			for h := 0; h < nH; h++ {
				kvh := h / grp
				if spec.kvHeadModulo {
					kvh = h % nKV
				}
				qh := q[tt][h*hd : (h+1)*hd]
				scores := make([]float32, tt+1) // causal, no sliding window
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
			picks := mixtralOracleRoute(cpuOracleMatVec(router, xn, spec.experts, H), spec)

			delta := make([]float32, H)
			for _, pk := range picks {
				in := xn
				outScale := pk.weight
				if spec.weightExpertInput {
					in = make([]float32, H)
					for i := 0; i < H; i++ {
						in[i] = xn[i] * pk.weight
					}
					outScale = 1
				}
				w1 := cpuOracleTensor(t, m, mixtralOracleExpertSrc(l, pk.expert, "w1"))
				w2 := cpuOracleTensor(t, m, mixtralOracleExpertSrc(l, pk.expert, "w2"))
				w3 := cpuOracleTensor(t, m, mixtralOracleExpertSrc(l, pk.expert, "w3"))
				gateW, upW := w1, w3
				if spec.swapW1W3 {
					gateW, upW = w3, w1
				}
				g := cpuOracleMatVec(gateW, in, I, H)
				u := cpuOracleMatVec(upW, in, I, H)
				for i := 0; i < I; i++ {
					g[i] = cpuOracleSilu(g[i]) * u[i]
				}
				out := cpuOracleMatVec(w2, g, H, I)
				for i := 0; i < H; i++ {
					delta[i] += outScale * out[i] // gate weight scales the OUTPUT
				}
			}
			for i := 0; i < H; i++ {
				x[tt][i] += delta[i]
			}
		}
	}

	norm := cpuOracleTensor(t, m, "model.norm.weight")
	head := cpuOracleTensor(t, m, "lm_head.weight") // untied
	if spec.tiedHead {
		head = embed
	}
	logits := make([][]float32, seq)
	for tt := 0; tt < seq; tt++ {
		xf := cpuOracleRMSNorm(x[tt], norm, eps)
		logits[tt] = cpuOracleMatVec(head, xf, V, H)
	}
	return logits
}

var mixtralOracleIDs = []int{3, 17, 5, 23, 41, 2, 19}

func mixtralOracleAssertDerivedAxes(t *testing.T, m *Model, topK int) {
	t.Helper()
	cfg := m.Cfg
	if cfg.BlockTopology != PreNorm {
		t.Fatalf("mixtral derived topology = %v, want PreNorm", cfg.BlockTopology)
	}
	if !cfg.IsMoE() || cfg.NumExperts != 5 || cfg.NumExpertsPerTok != topK {
		t.Fatalf("mixtral MoE axes = experts:%d topk:%d IsMoE:%v, want 5/%d/true",
			cfg.NumExperts, cfg.NumExpertsPerTok, cfg.IsMoE(), topK)
	}
	if !cfg.NormTopKProb {
		t.Fatal("mixtral derived NormTopKProb = false; MixtralSparseMoeBlock renormalizes the selected top-k weights (the fixture leaves the field zero on purpose, so this is the derivation under test)")
	}
	if cfg.DenseMLP || cfg.ActGeluTanh || cfg.ActGeluErf {
		t.Fatalf("mixtral activation axes = dense:%v tanh:%v erf:%v, want SwiGLU/SiLU",
			cfg.DenseMLP, cfg.ActGeluTanh, cfg.ActGeluErf)
	}
	if cfg.LayerNorm || cfg.NormGain1p || cfg.QKNorm || cfg.AttentionBias {
		t.Fatalf("mixtral norm/bias axes = layernorm:%v gain1p:%v qknorm:%v attnbias:%v, want all false",
			cfg.LayerNorm, cfg.NormGain1p, cfg.QKNorm, cfg.AttentionBias)
	}
	if cfg.windowForLayer(0) != -1 {
		t.Fatalf("mixtral derived window = %d, want -1 (sliding_window is null on both published checkpoints)", cfg.windowForLayer(0))
	}
	if _, ok := m.ffnForLayer(0).(moeFFN); !ok {
		t.Fatalf("mixtral layer 0 FFN = %T, want moeFFN", m.ffnForLayer(0))
	}
	if !m.has("lm_head.weight") {
		t.Fatal("mixtral fixture lost its untied lm_head")
	}

	for _, tc := range []struct{ canonical, source string }{
		{"model.layers.0.mlp.gate.weight", mixtralOracleRouterSrc(0)},
		{"model.layers.0.mlp.experts.0.gate_proj.weight", mixtralOracleExpertSrc(0, 0, "w1")},
		{"model.layers.0.mlp.experts.0.down_proj.weight", mixtralOracleExpertSrc(0, 0, "w2")},
		{"model.layers.0.mlp.experts.0.up_proj.weight", mixtralOracleExpertSrc(0, 0, "w3")},
	} {
		got, ok := m.manifest[tc.canonical]
		if !ok {
			t.Fatalf("block_sparse_moe alias missing: %s was never materialized", tc.canonical)
		}
		want, ok := m.manifest[tc.source]
		if !ok {
			t.Fatalf("fixture source tensor %q missing", tc.source)
		}
		if got.Offset != want.Offset {
			t.Fatalf("%s aliases offset %d, want %s at offset %d", tc.canonical, got.Offset, tc.source, want.Offset)
		}
	}
}

func mixtralOracleRouteIsLive(t *testing.T, m *Model, ids []int, spec mixtralOracleSpec) {
	t.Helper()
	seen := map[int]bool{}
	sets := map[string]bool{}
	inNorm := cpuOracleTensor(t, m, mixtralOracleLayerSrc(0)+"post_attention_layernorm.weight")
	router := cpuOracleTensor(t, m, mixtralOracleRouterSrc(0))
	embed := cpuOracleTensor(t, m, "model.embed_tokens.weight")
	H := spec.hidden
	for _, id := range ids {
		xn := cpuOracleRMSNorm(embed[id*H:(id+1)*H], inNorm, spec.eps)
		picks := mixtralOracleRoute(cpuOracleMatVec(router, xn, spec.experts, H), spec)
		key := ""
		for _, pk := range picks {
			seen[pk.expert] = true
			key += strconv.Itoa(pk.expert) + ","
		}
		sets[key] = true
	}
	if len(seen) <= spec.topK {
		t.Fatalf("fixture routing is degenerate: only %d distinct experts ever selected (top_k=%d, experts=%d) — the selection axis is not under test",
			len(seen), spec.topK, spec.experts)
	}
	if len(sets) < 2 {
		t.Fatalf("fixture routing is degenerate: every token selected the same expert set %v — the router is not under test", sets)
	}
}

func runMixtralOracle(t *testing.T, topK int) {
	t.Helper()
	m := newMixtralOracleModel(t, topK)
	mixtralOracleAssertDerivedAxes(t, m, topK)
	spec := mixtralOracleSpecFor(m.Cfg)
	mixtralOracleRouteIsLive(t, m, mixtralOracleIDs, spec)

	ids := mixtralOracleIDs
	ref := mixtralReference(t, m, ids, spec)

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
	extRef := mixtralReference(t, m, append(append([]int(nil), ids...), next), spec)
	if d := cpuOracleMaxAbsDiff(st, extRef[len(ids)]); d > cpuOracleTol {
		t.Errorf("Step logits: max|delta| vs reference = %.3e (tol %.0e)", d, cpuOracleTol)
	}
}

func TestMixtralCPUNumericOracle(t *testing.T) {
	for _, topK := range []int{2, 3} {
		t.Run("top_k="+strconv.Itoa(topK), func(t *testing.T) { runMixtralOracle(t, topK) })
	}
}

func mixtralOracleAssertAxisLive(t *testing.T, m *Model, base [][]float32, wrong mixtralOracleSpec, axis string) {
	t.Helper()
	alt := mixtralReference(t, m, mixtralOracleIDs, wrong)
	var worst float64
	for tt := range mixtralOracleIDs {
		if d := cpuOracleMaxAbsDiff(base[tt], alt[tt]); d > worst {
			worst = d
		}
	}
	if worst <= cpuOracleTol {
		t.Errorf("axis %q is inert in this fixture (max|delta| = %.3e <= tol %.0e): the oracle would stay green with that axis wrong",
			axis, worst, cpuOracleTol)
	}
}

func TestMixtralCPUNumericOracleAxesAreLive(t *testing.T) {
	m := newMixtralOracleModel(t, 2)
	spec := mixtralOracleSpecFor(m.Cfg)
	base := mixtralReference(t, m, mixtralOracleIDs, spec)

	noRenorm := spec
	noRenorm.normTopK = false
	mixtralOracleAssertAxisLive(t, m, base, noRenorm, "norm_topk_prob (renormalize the selected router weights)")

	rawWeights := spec
	rawWeights.normTopK = false
	rawBase := mixtralReference(t, m, mixtralOracleIDs, rawWeights)
	preSoftmaxTopK := rawWeights
	preSoftmaxTopK.topKBeforeSoftmax = true
	mixtralOracleAssertAxisLive(t, m, rawBase, preSoftmaxTopK, "top-k AFTER the full-width softmax (un-renormalized regime)")

	inputWeighted := spec
	inputWeighted.weightExpertInput = true
	mixtralOracleAssertAxisLive(t, m, base, inputWeighted, "the gate weight scales the expert OUTPUT, not its input")

	dense := spec
	dense.allExperts = true
	mixtralOracleAssertAxisLive(t, m, base, dense, "only the top-k experts contribute")

	swapped := spec
	swapped.swapW1W3 = true
	mixtralOracleAssertAxisLive(t, m, base, swapped, "w1 is the gate and w3 the up projection (shape-identical, so a swap is silent)")

	topK1 := spec
	topK1.topK = 1
	mixtralOracleAssertAxisLive(t, m, base, topK1, "num_experts_per_tok")

	fewerExperts := spec
	fewerExperts.experts = m.Cfg.NumExperts - 1
	mixtralOracleAssertAxisLive(t, m, base, fewerExperts, "num_local_experts (router width)")

	llamaTheta := spec
	llamaTheta.theta = 10000
	mixtralOracleAssertAxisLive(t, m, base, llamaTheta, "rope_theta")

	moduloKV := spec
	moduloKV.kvHeadModulo = true
	mixtralOracleAssertAxisLive(t, m, base, moduloKV, "GQA grouping (num_key_value_heads)")

	tied := spec
	tied.tiedHead = true
	mixtralOracleAssertAxisLive(t, m, base, tied, "tie_word_embeddings (Mixtral carries a separate lm_head)")

	fullHead := spec
	fullHead.headDim = m.Cfg.HiddenSize / m.Cfg.NumHeads
	mixtralOracleAssertAxisLive(t, m, base, fullHead, "head_dim (nH*head_dim != hidden_size in this fixture)")
}

func TestMixtralCPUNumericOracleIsSensitive(t *testing.T) {
	const H = 24 // mixtralOracleCfg HiddenSize, so elem can name an embedding ROW
	for _, tc := range []struct {
		name   string
		tensor string
		elem   int
		delta  float32
	}{
		{"embed_tokens", "model.embed_tokens.weight", mixtralOracleIDs[0] * H, 0.5},
		{"input_layernorm", "model.layers.0.input_layernorm.weight", 0, 0.5},
		{"post_attention_layernorm", "model.layers.0.post_attention_layernorm.weight", 0, 0.5},
		{"q_proj", "model.layers.0.self_attn.q_proj.weight", 0, 0.5},
		{"o_proj", "model.layers.0.self_attn.o_proj.weight", 0, 0.5},
		{"expert_w1_gate", mixtralOracleExpertSrc(0, 0, "w1"), 0, 0.5},
		{"expert_w2_down", mixtralOracleExpertSrc(0, 0, "w2"), 0, 0.5},
		{"expert_w3_up", mixtralOracleExpertSrc(0, 0, "w3"), 0, 0.5},
		{"router_gate", mixtralOracleRouterSrc(0), 0, 4},
		{"final_norm", "model.norm.weight", 0, 0.5},
		{"lm_head", "lm_head.weight", 0, 0.5},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := newMixtralOracleModel(t, 2)
			ids := mixtralOracleIDs
			ref := mixtralReference(t, m, ids, mixtralOracleSpecFor(m.Cfg))

			meta, ok := m.manifest[tc.tensor]
			if !ok {
				t.Fatalf("fixture tensor %q missing", tc.tensor)
			}
			at := meta.Offset + tc.elem*4
			orig := math.Float32frombits(binary.LittleEndian.Uint32(m.raw[at:]))
			binary.LittleEndian.PutUint32(m.raw[at:], math.Float32bits(orig+tc.delta))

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
