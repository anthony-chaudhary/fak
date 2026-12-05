package model

import (
	"math"
	"testing"
)

func normBiasArchConfig() Config {
	return Config{
		HiddenSize: 64, NumLayers: 3, NumHeads: 4, NumKVHeads: 2, HeadDim: 16,
		IntermediateSize: 128, VocabSize: 200, RMSNormEps: 1e-5, RopeTheta: 10000,
		TieWordEmbeddings: true, EOSTokenID: -1,
		LayerNorm: true,
	}
}

func normBiasExtras(cfg Config) map[string][]int {
	H := cfg.HiddenSize
	extra := map[string][]int{"model.norm.bias": {H}}
	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		extra[p+"input_layernorm.bias"] = []int{H}
		extra[p+"post_attention_layernorm.bias"] = []int{H}
	}
	return extra
}

func requireNonZeroNormBiases(t *testing.T, m *Model, extra map[string][]int) {
	t.Helper()
	for name := range extra {
		nonZero := false
		for _, v := range m.tensor(name) {
			if v != 0 {
				nonZero = true
				break
			}
		}
		if !nonZero {
			t.Fatalf("%s is all zero: a dropped bias would be undetectable, test is vacuous", name)
		}
	}
}

func assertBitEqualF32(t *testing.T, what string, want, got []float32) {
	t.Helper()
	if len(want) != len(got) {
		t.Fatalf("%s: len %d != %d", what, len(want), len(got))
	}
	for i := range want {
		if math.Float32bits(want[i]) != math.Float32bits(got[i]) {
			t.Fatalf("%s[%d]: per-token %v != batched %v (norm bias dropped in the batched lane)",
				what, i, want[i], got[i])
		}
	}
}

func assertCachesBitEqual(t *testing.T, label string, cfg Config, want, got *KVCache) {
	t.Helper()
	if want.Len() != got.Len() {
		t.Fatalf("%s cache len %d != %d", label, want.Len(), got.Len())
	}
	for l := 0; l < cfg.NumLayers; l++ {
		assertBitEqualF32(t, label+" K", want.K[l], got.K[l])
		assertBitEqualF32(t, label+" Kraw", want.Kraw[l], got.Kraw[l])
		assertBitEqualF32(t, label+" V", want.V[l], got.V[l])
	}
	for i := range want.pos {
		if want.pos[i] != got.pos[i] {
			t.Fatalf("%s pos[%d] %d != %d", label, i, want.pos[i], got.pos[i])
		}
	}
}

func TestBatchRectPrefillAndStepNormBias(t *testing.T) {
	cfg := normBiasArchConfig()
	extra := normBiasExtras(cfg)
	m := newSyntheticExtra(cfg, extra)

	if !batchRectFastPathOK(cfg, false) {
		t.Fatal("premise broken: this config no longer routes to prefillEachRectF32, so the test is vacuous")
	}
	if !batchDecodeFastPathOK(cfg, false) {
		t.Fatal("premise broken: this config no longer routes to stepBatchF32, so the test is vacuous")
	}
	requireNonZeroNormBiases(t, m, extra)

	V := cfg.VocabSize
	B, P := 4, 7
	if P > batchRectPrefillMaxTokens {
		t.Fatalf("premise broken: P=%d exceeds the rect-prefill cap %d", P, batchRectPrefillMaxTokens)
	}
	prompts := make([][]int, B)
	for b := 0; b < B; b++ {
		prompts[b] = make([]int, P)
		for i := 0; i < P; i++ {
			prompts[b][i] = (b*41 + i*17 + 5) % V
		}
	}

	ref := make([]*Session, B)
	refLogits := make([][]float32, B)
	for b := 0; b < B; b++ {
		ref[b] = m.NewSession()
		refLogits[b] = ref[b].Prefill(prompts[b])
	}

	bs := m.NewBatchSession(B)
	batLogits := bs.PrefillEach(prompts)
	for b := 0; b < B; b++ {
		assertBitEqualF32(t, "rect-prefill user logits", refLogits[b], batLogits[b])
		assertCachesBitEqual(t, "rect-prefill user", cfg, ref[b].Cache, bs.Seqs[b].Cache)
	}

	for s := 0; s < 6; s++ {
		next := make([]int, B)
		for b := 0; b < B; b++ {
			next[b] = (s*53 + b*17 + 1) % V
		}
		for b := 0; b < B; b++ {
			refLogits[b] = ref[b].Step(next[b])
		}
		batLogits = bs.StepBatch(next)
		for b := 0; b < B; b++ {
			assertBitEqualF32(t, "batched-step user logits", refLogits[b], batLogits[b])
		}
	}
	for b := 0; b < B; b++ {
		assertCachesBitEqual(t, "batched-step user", cfg, ref[b].Cache, bs.Seqs[b].Cache)
	}
}

func TestVerifyForwardNormBias(t *testing.T) {
	cfg := normBiasArchConfig()
	extra := normBiasExtras(cfg)
	m := newSyntheticExtra(cfg, extra)
	requireNonZeroNormBiases(t, m, extra)

	V := cfg.VocabSize
	ids := make([]int, 5)
	for i := range ids {
		ids[i] = (i*1299709 + 17) % V
	}

	got := m.NewSession()
	if !verifyForwardBatchedOK(got) {
		t.Fatal("premise broken: this session no longer routes to verifyForwardBatched, so the test is vacuous")
	}
	gotLogits := got.VerifyForward(ids, nil, nil)
	if len(gotLogits) != len(ids) {
		t.Fatalf("VerifyForward returned %d rows, want %d", len(gotLogits), len(ids))
	}

	ref := m.NewSession()
	for i, id := range ids {
		assertBitEqualF32(t, "verify chain logits", ref.Step(id), gotLogits[i])
	}
	assertCachesBitEqual(t, "verify chain", cfg, ref.Cache, got.Cache)
}

func zeroTensorInPlace(m *Model, name string) {
	v := m.tensor(name)
	for i := range v {
		v[i] = 0
	}
}

func newNormBiasTwin(t *testing.T, cfg Config, extra map[string][]int, zero ...string) *Model {
	t.Helper()
	base := newSyntheticExtra(cfg, extra)
	twin := newSyntheticExtra(cfg, extra)
	zeroed := map[string]bool{}
	for _, name := range zero {
		zeroTensorInPlace(twin, name)
		zeroed[name] = true
	}
	for name := range base.manifest {
		if zeroed[name] {
			continue
		}
		a, b := base.tensor(name), twin.tensor(name)
		if len(a) != len(b) {
			t.Fatalf("twin tensor %s len %d != %d", name, len(a), len(b))
		}
		for i := range a {
			if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
				t.Fatalf("twin differs on %s[%d] (%v vs %v): the probe would not isolate the bias",
					name, i, a[i], b[i])
			}
		}
	}
	return twin
}

func assertFinalNormBiasDelta(t *testing.T, what string, got, base, bias []float32) {
	t.Helper()
	if len(got) != len(bias) || len(base) != len(bias) {
		t.Errorf("%s: len got=%d base=%d bias=%d, want all equal", what, len(got), len(base), len(bias))
		return
	}
	for i := range got {
		want := base[i] + bias[i]
		if math.Float32bits(got[i]) != math.Float32bits(want) {
			t.Errorf("%s hidden[%d] = %v, want %v (= zero-bias %v + model.norm.bias %v): "+
				"this lane dropped the final-norm bias", what, i, got[i], want, base[i], bias[i])
			return
		}
	}
}

func assertZeroingChanged(t *testing.T, what, tensor string, got, zeroed []float32) {
	t.Helper()
	for i := range got {
		if math.Float32bits(got[i]) != math.Float32bits(zeroed[i]) {
			return
		}
	}
	t.Errorf("zeroing every layer's %s did not change %s's output: that lane never reads the bias",
		tensor, what)
}

func TestQuantPrefillDecodeNormBias(t *testing.T) {
	cfg := normBiasArchConfig()
	extra := normBiasExtras(cfg)
	m := newSyntheticExtra(cfg, extra)
	m.Quantize()
	requireNonZeroNormBiases(t, m, extra)

	if q8PrefillNeedsTokenLoop(cfg) {
		t.Fatal("premise broken: this config no longer routes to prefillBatchedQ, so the test is vacuous")
	}
	probe := m.NewSession()
	probe.Quant = true
	if q8FastDecodeSessionOK(probe, cfg) {
		t.Fatal("premise broken: this config now takes the fast Q8 decode loop, so the tokenHiddenQ probe is vacuous")
	}

	V := cfg.VocabSize
	ids := make([]int, 9)
	for i := range ids {
		ids[i] = (i*1299709 + 17) % V
	}

	twin := newNormBiasTwin(t, cfg, extra, "model.norm.bias")
	twin.Quantize()
	bias := append([]float32(nil), m.tensor("model.norm.bias")...)

	quantSession := func(mm *Model) *Session {
		s := mm.NewSession()
		s.Quant = true
		return s
	}

	gotPrefill := quantSession(m).prefillBatchedQ(ids)
	basePrefill := quantSession(twin).prefillBatchedQ(ids)
	if len(gotPrefill) != cfg.HiddenSize || len(basePrefill) != cfg.HiddenSize {
		t.Fatalf("prefillBatchedQ hidden len %d/%d, want %d", len(gotPrefill), len(basePrefill), cfg.HiddenSize)
	}
	assertFinalNormBiasDelta(t, "prefillBatchedQ", gotPrefill, basePrefill, bias)

	gotStep := quantSession(m).tokenHiddenQ(ids[0], 0)
	baseStep := quantSession(twin).tokenHiddenQ(ids[0], 0)
	if len(gotStep) != cfg.HiddenSize || len(baseStep) != cfg.HiddenSize {
		t.Fatalf("tokenHiddenQ hidden len %d/%d, want %d", len(gotStep), len(baseStep), cfg.HiddenSize)
	}
	assertFinalNormBiasDelta(t, "tokenHiddenQ", gotStep, baseStep, bias)
}

func TestResidentQ4KPrefillNormBias(t *testing.T) {
	cfg := Config{
		HiddenSize: 256, NumLayers: 2, NumHeads: 4, NumKVHeads: 2, HeadDim: 64,
		IntermediateSize: 256, VocabSize: 64, RMSNormEps: 1e-6, RopeTheta: 10000,
		LayerNorm: true,
	}
	extra := normBiasExtras(cfg)
	if q8PrefillNeedsTokenLoop(cfg) {
		t.Fatal("premise broken: this config no longer routes to prefillBatchedQ4K, so the test is vacuous")
	}

	q4kProjs := func(cfg Config) [][2]any {
		projs := [][2]any{}
		for l := 0; l < cfg.NumLayers; l++ {
			p := layerPrefix(l)
			projs = append(projs,
				[2]any{p + "self_attn.q_proj.weight", cfg.NumHeads * cfg.HeadDim},
				[2]any{p + "self_attn.k_proj.weight", cfg.NumKVHeads * cfg.HeadDim},
				[2]any{p + "self_attn.v_proj.weight", cfg.NumKVHeads * cfg.HeadDim},
				[2]any{p + "self_attn.o_proj.weight", cfg.HiddenSize},
				[2]any{p + "mlp.gate_proj.weight", cfg.IntermediateSize},
				[2]any{p + "mlp.up_proj.weight", cfg.IntermediateSize},
				[2]any{p + "mlp.down_proj.weight", cfg.HiddenSize},
			)
		}
		return projs
	}

	m := newSyntheticExtra(cfg, extra)
	fillQ4KW(t, m, q4kProjs(cfg), 99)
	requireNonZeroNormBiases(t, m, extra)

	ids := make([]int, 12)
	for i := range ids {
		ids[i] = (i*7 + 3) % cfg.VocabSize
	}
	q4kPrefill := func(mm *Model) []float32 {
		s := mm.NewSession()
		s.Q4K = true
		return append([]float32(nil), s.prefillBatchedQ4K(ids)...)
	}
	got := q4kPrefill(m)
	bias := append([]float32(nil), m.tensor("model.norm.bias")...)

	zeroFinal := newNormBiasTwin(t, cfg, extra, "model.norm.bias")
	fillQ4KW(t, zeroFinal, q4kProjs(cfg), 99)
	assertFinalNormBiasDelta(t, "prefillBatchedQ4K", got, q4kPrefill(zeroFinal), bias)

	for _, suffix := range []string{"input_layernorm.bias", "post_attention_layernorm.bias"} {
		names := make([]string, 0, cfg.NumLayers)
		for l := 0; l < cfg.NumLayers; l++ {
			names = append(names, layerName(l, suffix))
		}
		twin := newNormBiasTwin(t, cfg, extra, names...)
		fillQ4KW(t, twin, q4kProjs(cfg), 99)
		assertZeroingChanged(t, "prefillBatchedQ4K", suffix, got, q4kPrefill(twin))
	}
}

func TestGPTQDecodeFinalNormBias(t *testing.T) {
	cfg := normBiasArchConfig()
	extra := normBiasExtras(cfg)
	m := newSyntheticExtra(cfg, extra)
	requireNonZeroNormBiases(t, m, extra)

	gptqHidden := func(mm *Model) []float32 {
		s := mm.NewSession()
		s.GPTQ = true
		return append([]float32(nil), s.tokenHiddenGPTQ(7%cfg.VocabSize, 0)...)
	}
	got := gptqHidden(m)
	if len(got) != cfg.HiddenSize {
		t.Fatalf("tokenHiddenGPTQ hidden len %d, want %d", len(got), cfg.HiddenSize)
	}
	bias := append([]float32(nil), m.tensor("model.norm.bias")...)
	base := gptqHidden(newNormBiasTwin(t, cfg, extra, "model.norm.bias"))
	assertFinalNormBiasDelta(t, "tokenHiddenGPTQ", got, base, bias)
}

func TestQuantPrefillPerLayerNormBias(t *testing.T) {
	cfg := normBiasArchConfig()
	extra := normBiasExtras(cfg)
	m := newSyntheticExtra(cfg, extra)
	m.Quantize()
	requireNonZeroNormBiases(t, m, extra)
	if q8PrefillNeedsTokenLoop(cfg) {
		t.Fatal("premise broken: this config no longer routes to prefillBatchedQ, so the test is vacuous")
	}

	V := cfg.VocabSize
	ids := make([]int, 9)
	for i := range ids {
		ids[i] = (i*1299709 + 17) % V
	}
	quantPrefill := func(mm *Model) []float32 {
		s := mm.NewSession()
		s.Quant = true
		return append([]float32(nil), s.prefillBatchedQ(ids)...)
	}
	got := quantPrefill(m)

	for _, suffix := range []string{"input_layernorm.bias", "post_attention_layernorm.bias"} {
		names := make([]string, 0, cfg.NumLayers)
		for l := 0; l < cfg.NumLayers; l++ {
			names = append(names, layerName(l, suffix))
		}
		twin := newNormBiasTwin(t, cfg, extra, names...)
		twin.Quantize()
		assertZeroingChanged(t, "prefillBatchedQ", suffix, got, quantPrefill(twin))
	}
}
