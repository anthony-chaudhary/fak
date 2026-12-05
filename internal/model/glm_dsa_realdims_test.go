package model

import (
	"math"
	"testing"
)

func tinyGLMDsaAsymmetricCfg() Config {
	return Config{
		HiddenSize:        64,
		NumLayers:         2,
		NumHeads:          2,
		NumKVHeads:        2,
		HeadDim:           96, // == vHead for the generic-path sanity; the DSA path uses the *_mla dims
		IntermediateSize:  64,
		VocabSize:         41,
		RMSNormEps:        1e-5,
		RopeTheta:         10000,
		EOSTokenID:        -1,
		ModelType:         "glm_moe_dsa",
		Architectures:     []string{"GlmMoeDsaForCausalLM"},
		QLoraRank:         64,
		KVLoraRank:        32,
		QKNopeHeadDim:     64, // != QKRopeHeadDim — the asymmetry the synthetic fixture lacks
		QKRopeHeadDim:     32,
		VHeadDim:          96, // != QKNopeHeadDim
		IndexNHeads:       2,
		IndexHeadDim:      32, // != qkHead(96) and != vHead(96)
		IndexTopK:         8,
		IndexerTypes:      []string{"full", "shared"},
		TieWordEmbeddings: false,
	}
}

func buildGLMDsaTensorsFromCfg(t *testing.T, dtype string, cfg Config) map[string]tinySTTensor {
	t.Helper()
	tensors := map[string]tinySTTensor{}
	add := func(name string, shape []int, vals []float32) {
		t.Helper()
		n := 1
		for _, d := range shape {
			n *= d
		}
		if len(vals) != n {
			t.Fatalf("tensor %s values = %d, want %d", name, len(vals), n)
		}
		tensors[name] = tinySTTensor{dtype: dtype, shape: shape, data: glmTinyTensorBytes(t, dtype, vals)}
	}
	var lcg uint64 = 0x243F6A8885A308D3
	randf := func() float32 {
		lcg = lcg*6364136223846793005 + 1442695040888963407
		u := float32(lcg>>40) / float32(1<<24)
		return (u - 0.5) * 0.2
	}
	addSeq := func(name string, shape []int) {
		n := 1
		for _, d := range shape {
			n *= d
		}
		vals := make([]float32, n)
		for i := range vals {
			vals[i] = randf()
		}
		add(name, shape, vals)
	}
	addOnes := func(name string, n int) {
		vals := make([]float32, n)
		for i := range vals {
			vals[i] = 1
		}
		add(name, []int{n}, vals)
	}
	addZeros := func(name string, n int) { add(name, []int{n}, make([]float32, n)) }

	H, I, V := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize
	nH := cfg.NumHeads
	qkHead := cfg.QKNopeHeadDim + cfg.QKRopeHeadDim
	addSeq("model.embed_tokens.weight", []int{V, H})
	if !cfg.TieWordEmbeddings {
		addSeq("lm_head.weight", []int{V, H})
	}
	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		ap := p + "self_attn."
		addOnes(p+"input_layernorm.weight", H)
		addSeq(ap+"q_a_proj.weight", []int{cfg.QLoraRank, H})
		addOnes(ap+"q_a_layernorm.weight", cfg.QLoraRank)
		addSeq(ap+"q_b_proj.weight", []int{nH * qkHead, cfg.QLoraRank})
		addSeq(ap+"kv_a_proj_with_mqa.weight", []int{cfg.KVLoraRank + cfg.QKRopeHeadDim, H})
		addOnes(ap+"kv_a_layernorm.weight", cfg.KVLoraRank)
		addSeq(ap+"kv_b_proj.weight", []int{nH * (cfg.QKNopeHeadDim + cfg.VHeadDim), cfg.KVLoraRank})
		addSeq(ap+"o_proj.weight", []int{H, nH * cfg.VHeadDim})
		if cfg.IndexNHeads > 0 && glmDsaIndexerIsFull(cfg, l) {
			addSeq(ap+"indexer.wq_b.weight", []int{cfg.IndexNHeads * cfg.IndexHeadDim, cfg.QLoraRank})
			addSeq(ap+"indexer.wk.weight", []int{cfg.IndexHeadDim, H})
			addOnes(ap+"indexer.k_norm.weight", cfg.IndexHeadDim)
			addZeros(ap+"indexer.k_norm.bias", cfg.IndexHeadDim)
			addSeq(ap+"indexer.weights_proj.weight", []int{cfg.IndexNHeads, H})
		}
		addOnes(p+"post_attention_layernorm.weight", H)
		addSeq(p+"mlp.gate_proj.weight", []int{I, H})
		addSeq(p+"mlp.up_proj.weight", []int{I, H})
		addSeq(p+"mlp.down_proj.weight", []int{H, I})
	}
	addOnes("model.norm.weight", H)
	return tensors
}

func promptCosine(t *testing.T, cfg Config) (float64, int, int) {
	t.Helper()
	tensors := buildGLMDsaTensorsFromCfg(t, "F32", cfg)
	path := writeTinySafetensors(t, tensors)
	lean, err := LoadSafetensorsQuant(path, cfg)
	if err != nil {
		t.Fatalf("LoadSafetensorsQuant: %v", err)
	}
	if !lean.Cfg.isGLMMoeDsa() {
		t.Fatalf("family = %q, want glm_moe_dsa", lean.Cfg.archFamilyKey())
	}
	logitsFor := func(prompt []int) []float32 { return lean.NewSession().Prefill(prompt) }
	lA := logitsFor([]int{3, 17, 5})
	lB := logitsFor([]int{29, 7, 31})
	if len(lA) != cfg.VocabSize || len(lB) != cfg.VocabSize {
		t.Fatalf("logits shape A=%d B=%d want vocab=%d", len(lA), len(lB), cfg.VocabSize)
	}
	if std := stddev(lA); std < 1e-6 {
		t.Fatalf("degenerate logits: prompt-A logit std-dev %.3e ~0 (constant output)", std)
	}
	return realDimsCosine(lA, lB), glmDsaArgmax(lA), glmDsaArgmax(lB)
}

func tinyGLMDsaSymmetricCfg() Config {
	c := tinyGLMDsaAsymmetricCfg()
	c.QKNopeHeadDim = 32 // == QKRopeHeadDim
	c.QKRopeHeadDim = 32
	c.VHeadDim = 32 // == qkNope; qkHead = 64
	return c
}

func TestGLMDsaAsymmetricDimsContextDependent(t *testing.T) {
	symCos, symA, symB := promptCosine(t, tinyGLMDsaSymmetricCfg())
	t.Logf("SYMMETRIC control: argmax A=%d B=%d cosine=%.6f", symA, symB, symCos)
	if symCos > 0.9999 {
		t.Fatalf("the SYMMETRIC control is ALSO context-blind (cosine %.6f) — the fixture is degenerate, not the asymmetric-dim handling; fix the fixture before trusting the asymmetric case", symCos)
	}

	asymCos, aA, aB := promptCosine(t, tinyGLMDsaAsymmetricCfg())
	t.Logf("ASYMMETRIC: argmax A=%d B=%d cosine=%.6f", aA, aB, asymCos)
	if asymCos > 0.9999 {
		t.Fatalf("CONTEXT-BLIND: at ASYMMETRIC dims two different prompts gave cosine %.6f (identical logits) while the symmetric control gave %.6f — the GLM-DSA forward ignores its input at qkNope != qkRope (the real GLM-5.2 'apel' bug)", asymCos, symCos)
	}
}

func realDimsCosine(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

func stddev(v []float32) float64 {
	if len(v) == 0 {
		return 0
	}
	var mean float64
	for _, x := range v {
		mean += float64(x)
	}
	mean /= float64(len(v))
	var s float64
	for _, x := range v {
		d := float64(x) - mean
		s += d * d
	}
	return math.Sqrt(s / float64(len(v)))
}

func TestGLMDsaQuantizedSharedExpertsApplied(t *testing.T) {
	path, cfg := writeTinyGLMDsaSafetensorsFixture(t, "F32", false, false, true, true)
	if cfg.NSharedExperts <= 0 {
		t.Fatalf("fixture NSharedExperts=%d, want >0", cfg.NSharedExperts)
	}
	lean, err := LoadSafetensorsQuant(path, cfg)
	if err != nil {
		t.Fatalf("LoadSafetensorsQuant: %v", err)
	}
	moeLayer := -1
	for l := 0; l < cfg.NumLayers; l++ {
		if lean.hasWeight(layerName(l, "mlp.shared_experts.gate_proj.weight")) {
			moeLayer = l
			break
		}
	}
	if moeLayer < 0 {
		t.Skip("fixture has no quantized shared-expert MoE layer")
	}
	name := layerName(moeLayer, "mlp.shared_experts.gate_proj.weight")
	if lean.has(name) {
		t.Fatalf("quantized shared-expert %s is in the f32 manifest — the m.has-vs-hasWeight bug condition no longer holds", name)
	}
	if !lean.hasWeight(name) {
		t.Fatalf("quantized shared-expert %s not resident in any quant manifest", name)
	}
	s := lean.NewSession()
	s.Quant = true
	mat := s.glmDsaMatKernel()
	xn := make([]float32, cfg.HiddenSize)
	for i := range xn {
		xn[i] = float32((i*3)%7) - 3
	}
	shared := glmSharedExperts(lean, moeLayer, append([]float32(nil), xn...), mat)
	var mag float64
	for _, v := range shared {
		mag += float64(v) * float64(v)
	}
	if mag < 1e-12 {
		t.Fatalf("shared-expert output ~0 (mag=%.3e)", mag)
	}
	full := glmMoeFFN{}.apply(lean, moeLayer, append([]float32(nil), xn...), mat)
	changed := false
	for i := range full {
		if full[i] != full[i]-shared[i] {
			changed = true
			break
		}
	}
	if !changed {
		t.Fatal("glmMoeFFN delta does not reflect the shared experts (skipped by the gate)")
	}
}
