package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/leakcheck"
)

func TestV41DecodeStepAllocationStaysBounded(t *testing.T) {
	m := v41ReducedModel(t)
	vocab := m.Cfg.VocabSize
	if vocab <= 0 {
		vocab = 8
	}
	setup := func(size int) func() {
		s := m.NewSession()
		prompt := make([]int, size)
		for i := range prompt {
			prompt[i] = i % vocab
		}
		tok := pickNextInRange(s.Prefill(prompt), vocab)
		return func() { tok = pickNextInRange(s.Step(tok), vocab) }
	}
	ratio := leakcheck.AllocScaling(t, leakcheck.ScalingOpts{
		Small: 32, Large: 4096, Iters: 64, Warmup: 64, MaxRatio: 2.0,
	}, setup)
	t.Logf("V4.1 decode per-step alloc scaling (deep/shallow) ratio = %.2f (want ≤ 2.0)", ratio)
}

func pickNextInRange(logits []float32, vocab int) int {
	bi, bv := 0, logits[0]
	for i, x := range logits {
		if x > bv {
			bv, bi = x, i
		}
	}
	return bi % vocab
}
