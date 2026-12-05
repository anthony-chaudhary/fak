package model

import (
	"encoding/binary"
	"math"
	"strings"
	"testing"
)

func newSyntheticMiniMaxM3(cfg Config) *Model {
	if !cfg.isMiniMaxSparseAttn() {
		panic("model: newSyntheticMiniMaxM3 needs a minimax_m3 sparse-attention cfg")
	}
	nH, nKV, hd := cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim
	H, I, V, E := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize, cfg.NumExperts
	nIdx, idxDim := cfg.IndexNHeads, cfg.IndexHeadDim
	shared := cfg.SharedIntermediateSize
	if shared == 0 {
		shared = I
	}

	type ts struct {
		name  string
		shape []int
	}
	var tensors []ts
	add := func(name string, shape ...int) { tensors = append(tensors, ts{name, shape}) }
	add("model.embed_tokens.weight", V, H)
	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		ap := p + "self_attn."
		add(p+"input_layernorm.weight", H)
		add(ap+"q_proj.weight", nH*hd, H)
		add(ap+"k_proj.weight", nKV*hd, H)
		add(ap+"v_proj.weight", nKV*hd, H)
		add(ap+"o_proj.weight", H, nH*hd)
		add(ap+"q_norm.weight", hd)
		add(ap+"k_norm.weight", hd)
		if cfg.isMSALayer(l) {
			add(ap+"indexer.q_proj.weight", nIdx*idxDim, H)
			add(ap+"indexer.k_proj.weight", idxDim, H)
			add(ap+"indexer.q_norm.weight", idxDim)
			add(ap+"indexer.k_norm.weight", idxDim)
		}
		add(p+"post_attention_layernorm.weight", H)
		add(routerName(l), E, H)
		add(layerName(l, "mlp.gate.e_score_correction_bias"), E)
		for e := 0; e < E; e++ {
			add(expertName(l, e, "gate_proj.weight"), I, H)
			add(expertName(l, e, "up_proj.weight"), I, H)
			add(expertName(l, e, "down_proj.weight"), H, I)
		}
		add(layerName(l, "mlp.shared_experts.gate_proj.weight"), shared, H)
		add(layerName(l, "mlp.shared_experts.up_proj.weight"), shared, H)
		add(layerName(l, "mlp.shared_experts.down_proj.weight"), H, shared)
	}
	add("model.norm.weight", H)

	man := make(map[string]tensorMeta, len(tensors))
	off := 0
	for _, t := range tensors {
		n := 1
		for _, d := range t.shape {
			n *= d
		}
		man[t.name] = tensorMeta{Dtype: "F32", Shape: t.shape, Offset: off, Nbytes: n * 4}
		off += n * 4
	}

	raw := make([]byte, off)
	seed := uint64(0x9E3779B97F4A7C15)
	next := func() float32 {
		seed = seed*6364136223846793005 + 1442695040888963407
		u := float32(seed>>40) / float32(1<<24)
		return u*2 - 1
	}
	for _, t := range tensors {
		mm := man[t.name]
		n := mm.Nbytes / 4
		isOne := strings.HasSuffix(t.name, "layernorm.weight") ||
			strings.HasSuffix(t.name, "q_norm.weight") ||
			strings.HasSuffix(t.name, "k_norm.weight") ||
			t.name == "model.norm.weight"
		isZero := strings.HasSuffix(t.name, "e_score_correction_bias")
		scale := float32(0.1)
		if strings.Contains(t.name, "embed_tokens") {
			scale = 0.2
		}
		for i := 0; i < n; i++ {
			var f float32
			switch {
			case isOne:
				f = 1.0
			case isZero:
				f = 0.0
			default:
				f = next() * scale
			}
			binary.LittleEndian.PutUint32(raw[mm.Offset+i*4:], math.Float32bits(f))
		}
	}
	cfg.TieWordEmbeddings = true
	return &Model{Cfg: cfg, manifest: man, raw: raw}
}

func miniMaxM3TestConfig(layerTypes []string) Config {
	return Config{
		HiddenSize:             32,
		NumLayers:              len(layerTypes),
		NumHeads:               8,
		NumKVHeads:             2,
		HeadDim:                4,
		IntermediateSize:       16,
		SharedIntermediateSize: 8,
		VocabSize:              48,
		RMSNormEps:             1e-5,
		RopeTheta:              10000,
		PartialRotaryFactor:    0.5,
		QKNorm:                 true,
		NumExperts:             4,
		NumExpertsPerTok:       2,
		NormTopKProb:           true,
		RoutedScalingFactor:    1.0,
		NSharedExperts:         1,
		SwigluAlpha:            1.702,
		SwigluLimit:            7.0,
		IndexNHeads:            2, // == NumKVHeads: one index head per GQA group
		IndexHeadDim:           4,
		IndexBlockSize:         2,
		IndexTopKBlocks:        1,
		IndexLocalBlocks:       1,
		EOSTokenID:             -1,
		ModelType:              "minimax_m3",
		Architectures:          []string{"MiniMaxM3ForCausalLM"},
		LayerTypes:             layerTypes,
	}
}

func TestMiniMaxM3MSAForwardRunsThroughNativeKernel(t *testing.T) {
	cfg := miniMaxM3TestConfig([]string{"full_attention", "minimax_m3_sparse", "minimax_m3_sparse"})
	m := newSyntheticMiniMaxM3(cfg)
	if !m.Cfg.isMiniMax() || !m.Cfg.isMiniMaxSparseAttn() {
		t.Fatalf("synthetic config not recognized as minimax_m3 sparse (key=%q)", m.Cfg.archFamilyKey())
	}
	if m.Cfg.isMSALayer(0) || !m.Cfg.isMSALayer(1) || !m.Cfg.isMSALayer(2) {
		t.Fatalf("isMSALayer split = %v/%v/%v, want false/true/true",
			m.Cfg.isMSALayer(0), m.Cfg.isMSALayer(1), m.Cfg.isMSALayer(2))
	}
	if _, ok := m.ffnForLayer(1).(minimaxMoeFFN); !ok {
		t.Fatalf("layer 1 FFN = %T, want minimaxMoeFFN", m.ffnForLayer(1))
	}

	prompt := []int{3, 17, 5, 23, 11, 7, 41, 2}
	act := m.Forward(prompt)
	if len(act.Hidden) != cfg.NumLayers+1 {
		t.Fatalf("hidden len = %d, want %d", len(act.Hidden), cfg.NumLayers+1)
	}
	if len(act.Logits) != len(prompt) {
		t.Fatalf("logits len = %d, want %d", len(act.Logits), len(prompt))
	}
	for l, h := range act.Hidden {
		for i, v := range h {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("hidden[%d][%d] not finite: %v", l, i, v)
			}
		}
	}
	for pos, row := range act.Logits {
		if len(row) != cfg.VocabSize {
			t.Fatalf("logits[%d] len = %d, want vocab %d", pos, len(row), cfg.VocabSize)
		}
		for i, v := range row {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("logits[%d][%d] not finite: %v", pos, i, v)
			}
		}
	}
}

func TestMiniMaxM3MSASupersetEqualsDenseForward(t *testing.T) {
	cfg := miniMaxM3TestConfig([]string{"minimax_m3_sparse", "minimax_m3_sparse", "minimax_m3_sparse"})
	cfg.IndexTopKBlocks = 64 // >> number of blocks: every causal block is selected
	cfg.IndexLocalBlocks = 64
	m := newSyntheticMiniMaxM3(cfg)

	prompt := []int{3, 17, 5, 23, 11, 7, 41, 2}
	sparse := m.Forward(prompt)

	full := append([]string(nil), cfg.LayerTypes...)
	for i := range full {
		full[i] = "full_attention"
	}
	m.Cfg.LayerTypes = full
	for l := 0; l < m.Cfg.NumLayers; l++ {
		if m.Cfg.isMSALayer(l) {
			t.Fatalf("layer %d still MSA after forcing full_attention", l)
		}
	}
	dense := m.Forward(prompt)

	for pos := range sparse.Logits {
		if d, at := maxAbsDiff(sparse.Logits[pos], dense.Logits[pos]); d != 0 {
			t.Fatalf("saturating-budget MSA != dense GQA at pos %d: max|Δ|=%.3e at %d", pos, d, at)
		}
	}
}

func TestMiniMaxM3MSASparsityIsNonVacuous(t *testing.T) {
	layers := []string{"minimax_m3_sparse", "minimax_m3_sparse", "minimax_m3_sparse"}
	tight := miniMaxM3TestConfig(layers)
	tight.IndexBlockSize = 1
	tight.IndexTopKBlocks = 1
	tight.IndexLocalBlocks = 1
	mTight := newSyntheticMiniMaxM3(tight)

	wide := tight
	wide.IndexTopKBlocks = 64
	wide.IndexLocalBlocks = 64
	mWide := &Model{Cfg: wide, manifest: mTight.manifest, raw: mTight.raw} // identical weights

	prompt := []int{3, 17, 5, 23, 11, 7, 41, 2}
	a := mTight.Forward(prompt)
	b := mWide.Forward(prompt)
	last := len(prompt) - 1
	if d, _ := maxAbsDiff(a.Logits[last], b.Logits[last]); d == 0 {
		t.Fatalf("tight vs saturating MSA budget produced identical logits — selection is vacuous")
	}
}

func TestMiniMaxM3DenseLayerUsesOAIMLPAtDenseWidth(t *testing.T) {
	const H, denseI, moeI = 2, 3, 2 // dense width != routed-expert width on purpose
	cfg := Config{
		HiddenSize:            H,
		NumLayers:             1,
		IntermediateSize:      moeI, // routed-expert width — must NOT be used by the dense layer
		DenseIntermediateSize: denseI,
		VocabSize:             8,
		RMSNormEps:            1e-5,
		NumExperts:            2, // IsMoE() so ffnForLayer enters the MiniMax hybrid branch
		NumExpertsPerTok:      2,
		SwigluAlpha:           1.702,
		SwigluLimit:           7.0,
		ModelType:             "minimax_m3",
		Architectures:         []string{"MiniMaxM3ForCausalLM"},
	}
	tensors := []NamedTensorF32{
		{Name: layerName(0, "mlp.gate_proj.weight"), Shape: []int{denseI, H}, Data: []float32{
			0.5, -0.25,
			0.125, 0.75,
			-0.4, 0.2,
		}},
		{Name: layerName(0, "mlp.up_proj.weight"), Shape: []int{denseI, H}, Data: []float32{
			0.25, 0.5,
			-0.5, 0.125,
			0.3, -0.15,
		}},
		{Name: layerName(0, "mlp.down_proj.weight"), Shape: []int{H, denseI}, Data: []float32{
			0.75, -0.25, 0.5,
			0.5, 0.125, -0.3,
		}},
	}
	m, err := NewFromF32Tensors(cfg, tensors)
	if err != nil {
		t.Fatalf("NewFromF32Tensors: %v", err)
	}
	if _, ok := m.ffnForLayer(0).(minimaxDenseFFN); !ok {
		t.Fatalf("dense MiniMax layer FFN = %T, want minimaxDenseFFN", m.ffnForLayer(0))
	}

	mat := f32Kernel{m}
	xn := []float32{0.75, -0.5}
	g := mat.mul(layerName(0, "mlp.gate_proj.weight"), xn, denseI, H)
	u := mat.mul(layerName(0, "mlp.up_proj.weight"), xn, denseI, H)

	gOAI := append([]float32(nil), g...)
	uOAI := append([]float32(nil), u...)
	swigluOAIInPlace(gOAI, uOAI, cfg)
	wantOAI := mat.mul(layerName(0, "mlp.down_proj.weight"), mat.prep(gOAI), H, denseI)
	assertFloat32BitsEqual(t, "dense OAI MLP delta",
		wantOAI, minimaxDenseFFN{}.apply(m, 0, xn, mat))

	gSiLU := make([]float32, denseI)
	for i := range gSiLU {
		gSiLU[i] = float32(float64(g[i])/(1+math.Exp(float64(-g[i])))) * u[i]
	}
	wantSiLU := mat.mul(layerName(0, "mlp.down_proj.weight"), mat.prep(gSiLU), H, denseI)
	if d, _ := maxAbsDiff(wantOAI, wantSiLU); d == 0 {
		t.Fatalf("dense OAI MLP is bit-identical to plain-SiLU SwiGLU — OAI gate is vacuous")
	}
}

func TestMiniMaxM3MSASessionCacheMatchesCacheless(t *testing.T) {
	cfg := miniMaxM3TestConfig([]string{"full_attention", "minimax_m3_sparse", "minimax_m3_sparse"})
	m := newSyntheticMiniMaxM3(cfg)

	prompt := []int{3, 17, 5, 23, 11, 7, 41, 2}
	last := m.Forward(prompt).Logits[len(prompt)-1]

	check := func(name string, got []float32) {
		t.Helper()
		if d, at := maxAbsDiff(got, last); d > 1e-4 {
			t.Fatalf("%s disagrees with cacheless Forward: max|Δ|=%.3e at %d", name, d, at)
		}
	}

	split := m.NewSession()
	split.Prefill(prompt[:len(prompt)-1])
	got := split.Step(prompt[len(prompt)-1])
	if split.Cache.Len() != len(prompt) {
		t.Fatalf("split cache len = %d, want %d", split.Cache.Len(), len(prompt))
	}
	check("split Prefill/Step", got)

	if split.Cache.msa == nil {
		t.Fatal("MiniMax session did not allocate the MSA index cache")
	}
	if n := len(split.Cache.msa.IndexK[0]); n != 0 {
		t.Fatalf("dense layer 0 has %d index-key floats, want 0", n)
	}
	for _, l := range []int{1, 2} {
		if n, want := len(split.Cache.msa.IndexK[l]), len(prompt)*cfg.IndexHeadDim; n != want {
			t.Fatalf("sparse layer %d index-key floats = %d, want %d", l, n, want)
		}
	}

	noLogits := m.NewSession()
	noLogits.PrefillNoLogits(prompt[:len(prompt)-1])
	got = noLogits.Step(prompt[len(prompt)-1])
	if noLogits.Cache.Len() != len(prompt) {
		t.Fatalf("PrefillNoLogits cache len = %d, want %d", noLogits.Cache.Len(), len(prompt))
	}
	check("PrefillNoLogits/Step", got)

	prefix := m.NewSession()
	prefix.PrefillNoLogits(prompt[:len(prompt)-1])
	reuse := m.SessionFromPrefix(prefix.Cache)
	got = reuse.Step(prompt[len(prompt)-1])
	if reuse.Cache.Len() != len(prompt) {
		t.Fatalf("SessionFromPrefix cache len = %d, want %d", reuse.Cache.Len(), len(prompt))
	}
	check("SessionFromPrefix/Step", got)

	const gen = 6
	wantIDs := cachelessGreedyMiniMax(m, prompt, gen)
	gotIDs := m.NewSession().Generate(prompt, gen)
	if !sameInts(gotIDs, wantIDs) {
		t.Fatalf("session Generate = %v, want cacheless greedy %v", gotIDs, wantIDs)
	}
}

func cachelessGreedyMiniMax(m *Model, prompt []int, n int) []int {
	cur := append([]int(nil), prompt...)
	out := make([]int, 0, n)
	for i := 0; i < n; i++ {
		next := argmax(m.Forward(cur).Logits[len(cur)-1])
		out = append(out, next)
		if m.Cfg.IsEOS(next) {
			break
		}
		cur = append(cur, next)
	}
	return out
}

func TestMiniMaxM3MSASessionEvictionReRoPEs(t *testing.T) {
	cfg := miniMaxM3TestConfig([]string{"full_attention", "minimax_m3_sparse", "minimax_m3_sparse"})
	m := newSyntheticMiniMaxM3(cfg)

	s := m.NewSession()
	s.Prefill([]int{3, 17, 5, 23, 11, 7, 41, 2})
	if removed := s.Cache.Evict(2, 3); removed != 3 || s.Cache.Len() != 5 {
		t.Fatalf("middle evict removed %d (want 3), cache len %d (want 5)", removed, s.Cache.Len())
	}

	c := s.Cache
	if c.msa == nil {
		t.Fatal("evicted MiniMax cache lost its MSA index cache")
	}
	rot := cfg.rotaryDim()
	idxDim := cfg.IndexHeadDim
	for l := 0; l < cfg.NumLayers; l++ {
		if !cfg.isMSALayer(l) {
			if n := len(c.msa.IndexK[l]); n != 0 {
				t.Fatalf("dense layer %d has %d index floats after evict, want 0", l, n)
			}
			continue
		}
		if n, want := len(c.msa.IndexK[l]), c.Len()*idxDim; n != want {
			t.Fatalf("layer %d index floats after evict = %d, want %d", l, n, want)
		}
		for pos := 0; pos < c.Len(); pos++ {
			cos, sin := ropeRowForLayer(cfg, l, pos)
			off := pos * idxDim
			want := append([]float32(nil), c.msa.IndexKraw[l][off:off+idxDim]...)
			applyRopeRow(want[:rot], cos, sin)
			got := c.msa.IndexK[l][off : off+idxDim]
			if d, at := maxAbsDiff(want, got); d != 0 {
				t.Fatalf("layer %d pos %d index key not re-RoPEd: max|Δ|=%.3e at %d", l, pos, d, at)
			}
		}
	}
}

func TestMiniMaxM3SwigluOAIActivation(t *testing.T) {
	cfg := Config{SwigluAlpha: 1.702, SwigluLimit: 7.0}
	g := []float32{2.0, 9.0}
	u := []float32{1.5, 20.0}
	swigluOAIInPlace(g, u, cfg)

	oai := func(gate, up, alpha, limit float32) float32 {
		if gate > limit {
			gate = limit
		}
		if up > limit {
			up = limit
		} else if up < -limit {
			up = -limit
		}
		glu := gate * float32(1/(1+math.Exp(float64(-gate*alpha))))
		return (up + 1) * glu
	}
	for i, want := range []float32{oai(2.0, 1.5, 1.702, 7.0), oai(9.0, 20.0, 1.702, 7.0)} {
		if math.Abs(float64(g[i]-want)) > 1e-6 {
			t.Fatalf("swigluOAI[%d] = %v, want %v", i, g[i], want)
		}
	}
}
