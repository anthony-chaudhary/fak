package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/leakcheck"
)

func allocTestModel() *Model {
	return NewSynthetic(Config{
		HiddenSize:       32,
		NumLayers:        2,
		NumHeads:         4,
		NumKVHeads:       2,
		HeadDim:          8,
		IntermediateSize: 64,
		VocabSize:        64,
		RMSNormEps:       1e-5,
		RopeTheta:        10000,
		EOSTokenID:       63,
	})
}

func pickNext(logits []float32) int {
	bi, bv := 0, logits[0]
	for i, x := range logits {
		if x > bv {
			bv, bi = x, i
		}
	}
	return bi%60 + 1 // keep within vocab, avoid EOS(63)
}

func TestDecodeStepAllocationStaysBounded(t *testing.T) {
	m := allocTestModel()
	setup := func(size int) func() {
		s := m.NewSession()
		prompt := make([]int, size)
		for i := range prompt {
			prompt[i] = i%60 + 1
		}
		tok := pickNext(s.Prefill(prompt))
		return func() { tok = pickNext(s.Step(tok)) }
	}
	ratio := leakcheck.AllocScaling(t, leakcheck.ScalingOpts{
		Small: 32, Large: 4096, Iters: 64, Warmup: 64, MaxRatio: 2.0,
	}, setup)
	t.Logf("decode per-step alloc scaling (deep/shallow) ratio = %.2f (want ≤ 2.0)", ratio)
}

func TestDecodeScoreScratchReused(t *testing.T) {
	m := allocTestModel()
	s := m.NewSession()
	tok := pickNext(s.Prefill([]int{1, 2, 3, 4}))
	const steps = 200
	for i := 0; i < steps; i++ {
		tok = pickNext(s.Step(tok))
	}
	wantAtLeast := s.Cache.Len() - 1
	if len(s.decodeScores) < 1 || cap(s.decodeScores) < wantAtLeast {
		t.Fatalf("decodeScores scratch not reused/grown: len=%d cap=%d, want cap ≥ %d",
			len(s.decodeScores), cap(s.decodeScores), wantAtLeast)
	}
}
