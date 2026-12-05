package model

import (
	"math/rand"
	"testing"
)

func fillDownProjQ6KResident(t *testing.T, m *Model, cfg Config) {
	t.Helper()
	if m.kqw == nil {
		m.kqw = map[string]*kQuantTensor{}
	}
	rng := rand.New(rand.NewSource(7))
	bb := kindQ6K.blockBytes()
	for l := 0; l < cfg.NumLayers; l++ {
		name := layerName(l, "mlp.down_proj.weight")
		meta, ok := m.manifest[name]
		if !ok {
			t.Fatalf("fillDownProjQ6KResident: %s missing from manifest", name)
		}
		out, in := meta.Shape[0], meta.Shape[len(meta.Shape)-1]
		if in%qkK != 0 {
			t.Fatalf("fillDownProjQ6KResident: %s reduction dim %d not a multiple of %d", name, in, qkK)
		}
		nblk := in / qkK
		raw := make([]byte, out*nblk*bb)
		for i := range raw {
			raw[i] = byte(rng.Intn(256))
		}
		for o := 0; o < out*nblk; o++ {
			raw[o*bb+bb-1] = 0x2C | (raw[o*bb+bb-1] & 0x03)
		}
		m.kqw[name] = quantizeKQuantFromRaw(raw, out, in, kindQ6K)
	}
}

func TestPrefillQwen35HybridResidentQ6KDownMatchesQ8(t *testing.T) {
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })
	cfg := qwen35HybridQ4KTestCfg()
	prompt := []int{3, 7, 11, 5, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61}

	base := NewSynthetic(cfg)
	base.Quantize()
	fillQ4KMajorityExceptDown(t, base, cfg)
	bs := base.NewSession()
	bs.Q4K = true
	baseLogits := bs.Prefill(prompt)

	res := NewSynthetic(cfg)
	res.Quantize()
	fillQ4KMajorityExceptDown(t, res, cfg)
	fillDownProjQ6KResident(t, res, cfg)

	ref := res.NewSession()
	ref.Q4K = true
	var refHidden []float32
	for _, id := range prompt {
		refHidden = ref.tokenHiddenQ(id, ref.Cache.Len())
	}
	want := ref.headResident(refHidden) // exercises the new kqw head branch

	got := res.NewSession()
	got.Q4K = true
	gotLogits := got.Prefill(prompt) // would panic at proj() before the fix

	assertQuantLogitsClose(t, "hybrid resident-Q6K-down prefill vs decode-loop", want, gotLogits)

	if len(baseLogits) != cfg.VocabSize {
		t.Fatalf("baseline logits len = %d, want %d", len(baseLogits), cfg.VocabSize)
	}
}

func fillQ4KMajorityExceptDown(t *testing.T, m *Model, cfg Config) {
	t.Helper()
	projs := [][2]any{}
	nKVhd := cfg.NumKVHeads * cfg.HeadDim
	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		projs = append(projs,
			[2]any{p + "mlp.gate_proj.weight", cfg.IntermediateSize},
			[2]any{p + "mlp.up_proj.weight", cfg.IntermediateSize},
		)
		if !cfg.isLinearAttnLayer(l) {
			projs = append(projs,
				[2]any{p + "self_attn.v_proj.weight", nKVhd},
				[2]any{p + "self_attn.o_proj.weight", cfg.HiddenSize},
			)
		}
	}
	fillQ4KW(t, m, projs, 99)
}
