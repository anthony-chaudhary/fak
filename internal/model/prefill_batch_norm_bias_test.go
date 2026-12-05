package model

import (
	"math"
	"testing"
)

func TestPrefillBatchedMatchesSerialWithNormBias(t *testing.T) {
	cfg := llamaArchConfig()
	cfg.LayerNorm = true // mean-subtracting LayerNorm — the norm kind that carries a bias
	H := cfg.HiddenSize

	extra := map[string][]int{"model.norm.bias": {H}}
	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		extra[p+"input_layernorm.bias"] = []int{H}
		extra[p+"post_attention_layernorm.bias"] = []int{H}
	}
	m := newSyntheticExtra(cfg, extra)

	if q8PrefillNeedsTokenLoop(cfg) {
		t.Fatal("premise broken: this config no longer routes to prefillBatched, so the test is vacuous")
	}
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

	prompt := make([]int, 12)
	for i := range prompt {
		prompt[i] = (i*1299709 + 17) % cfg.VocabSize
	}

	ref := m.NewSession()
	var refXf []float32
	for _, id := range prompt {
		refXf = ref.tokenHidden(id, ref.Cache.Len())
	}
	refLogits := ref.head(refXf)

	bat := m.NewSession()
	batLogits := bat.head(bat.prefillBatched(prompt))

	if len(refLogits) != len(batLogits) {
		t.Fatalf("logit len %d != %d", len(refLogits), len(batLogits))
	}
	for i := range refLogits {
		if math.Float32bits(refLogits[i]) != math.Float32bits(batLogits[i]) {
			t.Fatalf("logit %d: per-token %v != batched %v (norm bias dropped in the batched lane)",
				i, refLogits[i], batLogits[i])
		}
	}
	for l := 0; l < cfg.NumLayers; l++ {
		for name, pair := range map[string][2][]float32{
			"K":    {ref.Cache.K[l], bat.Cache.K[l]},
			"Kraw": {ref.Cache.Kraw[l], bat.Cache.Kraw[l]},
			"V":    {ref.Cache.V[l], bat.Cache.V[l]},
		} {
			a, b := pair[0], pair[1]
			if len(a) != len(b) {
				t.Fatalf("layer %d %s len %d != %d", l, name, len(a), len(b))
			}
			for i := range a {
				if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
					t.Fatalf("layer %d %s[%d]: per-token %v != batched %v (pre-attn norm bias dropped)",
						l, name, i, a[i], b[i])
				}
			}
		}
	}
}
