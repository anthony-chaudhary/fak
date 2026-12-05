package model

import (
	"math"
	"testing"
)

func tinyDeepSeek2DenseCfg() Config {
	return Config{
		HiddenSize:        64,
		NumLayers:         2,
		NumHeads:          2,
		NumKVHeads:        2,
		HeadDim:           96,
		IntermediateSize:  64,
		VocabSize:         41,
		RMSNormEps:        1e-5,
		RopeTheta:         10000,
		EOSTokenID:        -1,
		ModelType:         "deepseek2",
		Architectures:     []string{"DeepseekV2ForCausalLM"},
		QLoraRank:         64,
		KVLoraRank:        32,
		QKNopeHeadDim:     64,
		QKRopeHeadDim:     32,
		VHeadDim:          96,
		IndexNHeads:       0, // the dense-MLA seam: no DSA lightning indexer
		TieWordEmbeddings: false,
	}
}

func TestDeepSeek2DenseSeamSelectsFullCausalPrefix(t *testing.T) {
	const seq = 6

	full := glmDsaPositions(seq)
	if len(full) != seq {
		t.Fatalf("glmDsaPositions(%d) len=%d, want %d", seq, len(full), seq)
	}
	for q := 0; q < seq; q++ {
		got, ok := glmDsaSelectedCausalKeys(full, q, seq)
		if !ok {
			t.Fatalf("cacheless selection rejected at queryPos=%d", q)
		}
		if len(got) != q+1 {
			t.Fatalf("cacheless queryPos=%d selected %d keys, want %d (full causal prefix)", q, len(got), q+1)
		}
		for j, kp := range got {
			if kp != j {
				t.Fatalf("cacheless queryPos=%d selected[%d]=%d, want %d (exactly 0..t, in order)", q, j, kp, j)
			}
		}
	}

	for pos := 0; pos < seq; pos++ {
		got, ok := glmDsaSelectedCausalKeys(glmDsaPositions(pos+1), pos, seq)
		if !ok || len(got) != pos+1 {
			t.Fatalf("decode dense selection at pos=%d: ok=%v n=%d, want %d", pos, ok, len(got), pos+1)
		}
		for j, kp := range got {
			if kp != j {
				t.Fatalf("decode pos=%d selected[%d]=%d, want %d", pos, j, kp, j)
			}
		}
	}
}

func TestDeepSeek2DenseMLASeam(t *testing.T) {
	cfg := tinyDeepSeek2DenseCfg()
	tensors := buildGLMDsaTensorsFromCfg(t, "F32", cfg)
	path := writeTinySafetensors(t, tensors)
	lean, err := LoadSafetensorsQuant(path, cfg)
	if err != nil {
		t.Fatalf("LoadSafetensorsQuant: %v", err)
	}

	if !lean.Cfg.usesMLAMoELayout() {
		t.Fatalf("usesMLAMoELayout()=false, want true — deepseek2 must route through the MLA+MoE forward")
	}
	if lean.Cfg.isGLMMoeDsa() {
		t.Fatalf("isGLMMoeDsa()=true, want false — deepseek2 must NOT trip the DSA-indexer gate")
	}

	promptA := []int{3, 17, 5, 29}
	promptB := []int{7, 31, 2, 19}

	whole := lean.NewSession().Prefill(promptA)
	if len(whole) != cfg.VocabSize {
		t.Fatalf("Prefill logits len=%d, want vocab=%d", len(whole), cfg.VocabSize)
	}
	s := lean.NewSession()
	s.PrefillNoLogits(promptA[:len(promptA)-1])
	step := s.Step(promptA[len(promptA)-1])
	if d, at := maxAbsDiff(whole, step); d > 1e-6 {
		t.Fatalf("decode self-consistency: PrefillNoLogits(prefix)+Step vs Prefill(whole) max|Δlogit|=%.3e at vocab %d (>1e-6)", d, at)
	}

	other := lean.NewSession().Prefill(promptB)
	if cos := realDimsCosine(whole, other); cos > 0.9999 {
		t.Fatalf("decode context-blind: two different prompts gave cosine %.6f (~1) — attention ignores input", cos)
	}
	if std := stddev(whole); std < 1e-6 {
		t.Fatalf("degenerate logits: std-dev %.3e ~0 (constant output)", std)
	}

	fa := lean.Forward(promptA).Logits
	fb := lean.Forward(promptB).Logits
	if len(fa) != len(promptA) {
		t.Fatalf("Forward returned %d positions, want %d", len(fa), len(promptA))
	}
	lastA, lastB := fa[len(promptA)-1], fb[len(promptB)-1]
	if len(lastA) != cfg.VocabSize {
		t.Fatalf("Forward last-token logits len=%d, want vocab=%d", len(lastA), cfg.VocabSize)
	}
	for i, v := range lastA {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("cacheless Forward produced non-finite logit at %d: %v", i, v)
		}
	}
	if cos := realDimsCosine(lastA, lastB); cos > 0.9999 {
		t.Fatalf("cacheless context-blind: two different prompts gave cosine %.6f (~1)", cos)
	}
}
