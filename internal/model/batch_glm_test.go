package model

import (
	"math"
	"testing"
)

func TestGLMMoeBatchedDecodeMatchesSerial(t *testing.T) {
	cfg := Config{
		HiddenSize: 64, NumLayers: 3, NumHeads: 4, NumKVHeads: 2, HeadDim: 16,
		IntermediateSize: 128, VocabSize: 200, RMSNormEps: 1e-5, RopeTheta: 10000,
		NumExperts: 4, NumExpertsPerTok: 2, NormTopKProb: true,
		TieWordEmbeddings: true, EOSTokenID: -1,
		ModelType: "glm_moe", Architectures: []string{"GlmMoeForCausalLM"},
	}
	m := NewSyntheticMoE(cfg)
	if len(m.q4kw) != 0 || len(m.kqw) != 0 {
		t.Fatalf("synthetic GLM unexpectedly has quantized expert weights")
	}
	if !m.Cfg.IsMoE() {
		t.Fatalf("synthetic GLM config is not MoE; the MoE serial-fallback path is not exercised")
	}
	if batchDecodeFastPathOK(m.Cfg, false) {
		t.Fatalf("GLM MoE unexpectedly on the batch fast path; this test targets the serial fallback")
	}
	V := cfg.VocabSize
	B := 5

	prompts := make([][]int, B)
	for b := 0; b < B; b++ {
		n := 3 + b*2
		p := make([]int, n)
		for i := range p {
			p[i] = (b*97 + i*31 + 5) % V
		}
		prompts[b] = p
	}

	ref := make([]*Session, B)
	refLogits := make([][]float32, B)
	for b := 0; b < B; b++ {
		ref[b] = m.NewSession()
		refLogits[b] = ref[b].Prefill(prompts[b])
	}

	bs := m.NewBatchSession(B)
	batLogits := bs.PrefillEach(prompts)

	assertBitEqual := func(step int, a, c [][]float32) {
		t.Helper()
		for b := 0; b < B; b++ {
			if len(a[b]) != len(c[b]) {
				t.Fatalf("step %d user %d: logit len %d != %d", step, b, len(a[b]), len(c[b]))
			}
			for i := range a[b] {
				if math.Float32bits(a[b][i]) != math.Float32bits(c[b][i]) {
					t.Fatalf("step %d user %d logit[%d]: serial %v != batched %v (NOT bit-identical)",
						step, b, i, a[b][i], c[b][i])
				}
			}
		}
	}
	assertBitEqual(0, refLogits, batLogits)

	for step := 1; step <= 4; step++ {
		ids := make([]int, B)
		for b := 0; b < B; b++ {
			ids[b] = (b*53 + step*29 + 7) % V
		}
		want := make([][]float32, B)
		for b := 0; b < B; b++ {
			want[b] = ref[b].Step(ids[b])
		}
		got := bs.StepBatch(ids)
		assertBitEqual(step, want, got)
	}
}

func TestGLMDsaBatchedDecodeMatchesSerial(t *testing.T) {
	for _, tc := range []struct {
		name    string
		withMoE bool
	}{
		{"dense", false},
		{"moe", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := Config{
				HiddenSize: 32, NumLayers: 3, NumHeads: 4, NumKVHeads: 4, HeadDim: 8,
				IntermediateSize: 64, VocabSize: 41, RMSNormEps: 1e-5, RopeTheta: 10000,
				ModelType: "glm_moe_dsa", Architectures: []string{"GlmMoeDsaForCausalLM"},
				QLoraRank: 32, KVLoraRank: 32, QKNopeHeadDim: 4, QKRopeHeadDim: 4, VHeadDim: 8,
				IndexNHeads: 4, IndexHeadDim: 8, IndexTopK: 2,
				IndexerTypes: []string{"full", "shared", "full"},
				EOSTokenID:   -1,
			}
			if tc.withMoE {
				cfg.NumExperts = 4
				cfg.NumExpertsPerTok = 2
				cfg.NormTopKProb = true
			}
			if !cfg.isGLMMoeDsa() {
				t.Fatalf("config is not glm_moe_dsa")
			}
			if batchDecodeFastPathOK(cfg, false) || batchRectFastPathOK(cfg, false) {
				t.Fatalf("glm_moe_dsa (%s) unexpectedly on a batch fast path; it must take the serial fallback", tc.name)
			}

			m := NewSyntheticGLMDsa(cfg)
			V := cfg.VocabSize
			B := 5

			prompts := make([][]int, B)
			for b := 0; b < B; b++ {
				n := 3 + b*2
				p := make([]int, n)
				for i := range p {
					p[i] = (b*97 + i*31 + 5) % V
				}
				prompts[b] = p
			}

			ref := make([]*Session, B)
			refLogits := make([][]float32, B)
			for b := 0; b < B; b++ {
				ref[b] = m.NewSession()
				refLogits[b] = ref[b].Prefill(prompts[b])
			}

			bs := m.NewBatchSession(B)
			batLogits := bs.PrefillEach(prompts)

			assertBitEqual := func(step int, a, c [][]float32) {
				t.Helper()
				for b := 0; b < B; b++ {
					if len(a[b]) != len(c[b]) {
						t.Fatalf("step %d user %d: logit len %d != %d", step, b, len(a[b]), len(c[b]))
					}
					for i := range a[b] {
						if math.Float32bits(a[b][i]) != math.Float32bits(c[b][i]) {
							t.Fatalf("step %d user %d logit[%d]: serial %v != batched %v (NOT bit-identical)",
								step, b, i, a[b][i], c[b][i])
						}
					}
				}
			}
			assertBitEqual(0, refLogits, batLogits)

			for step := 1; step <= 4; step++ {
				ids := make([]int, B)
				for b := 0; b < B; b++ {
					ids[b] = (b*53 + step*29 + 7) % V
				}
				want := make([][]float32, B)
				for b := 0; b < B; b++ {
					want[b] = ref[b].Step(ids[b])
				}
				got := bs.StepBatch(ids)
				assertBitEqual(step, want, got)
			}
		})
	}
}

func TestGLMDsaGenerateBatchMatchesSerial(t *testing.T) {
	for _, tc := range []struct {
		name    string
		withMoE bool
	}{
		{"dense", false},
		{"moe", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := Config{
				HiddenSize: 32, NumLayers: 3, NumHeads: 4, NumKVHeads: 4, HeadDim: 8,
				IntermediateSize: 64, VocabSize: 41, RMSNormEps: 1e-5, RopeTheta: 10000,
				ModelType: "glm_moe_dsa", Architectures: []string{"GlmMoeDsaForCausalLM"},
				QLoraRank: 32, KVLoraRank: 32, QKNopeHeadDim: 4, QKRopeHeadDim: 4, VHeadDim: 8,
				IndexNHeads: 4, IndexHeadDim: 8, IndexTopK: 2,
				IndexerTypes: []string{"full", "shared", "full"},
				EOSTokenID:   -1, // never early-stop: decode exactly n
			}
			if tc.withMoE {
				cfg.NumExperts = 4
				cfg.NumExpertsPerTok = 2
				cfg.NormTopKProb = true
			}
			m := NewSyntheticGLMDsa(cfg)
			V := cfg.VocabSize
			B := 4

			prompts := make([][]int, B)
			for b := 0; b < B; b++ {
				p := make([]int, 4+b)
				for i := range p {
					p[i] = (b*53 + i*29 + 3) % V
				}
				prompts[b] = p
			}

			const n = 10
			want := make([][]int, B)
			for b := 0; b < B; b++ {
				want[b] = m.NewSession().Generate(prompts[b], n)
			}
			got := m.NewBatchSession(B).GenerateBatch(prompts, n)

			for b := 0; b < B; b++ {
				if len(got[b]) != len(want[b]) {
					t.Fatalf("user %d generated %d tokens, serial generated %d: got=%v want=%v",
						b, len(got[b]), len(want[b]), got[b], want[b])
				}
				for i := range want[b] {
					if got[b][i] != want[b][i] {
						t.Fatalf("user %d token %d: batch %d != serial %d", b, i, got[b][i], want[b][i])
					}
				}
			}
		})
	}
}
