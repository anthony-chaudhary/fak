package model

import (
	"math"
	"testing"
)

func TestQwen35HybridLongHorizonDecodeSelfConsistent(t *testing.T) {
	cfg := qwen35HybridTestCfg()
	m := NewSynthetic(cfg)

	const N = 1300
	const split = 800 // past the last full-attention refresh, so the GDN and KV carries both cross the boundary

	ids := make([]int, N)
	x := uint32(0x9e3779b9)
	for i := range ids {
		x = x*1664525 + 1013904223
		ids[i] = int(x%uint32(cfg.VocabSize-2)) + 1
	}

	assertFinite := func(logits []float32, where string) {
		t.Helper()
		for i, v := range logits {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("#4273: %s logit[%d]=%v non-finite", where, i, v)
			}
		}
	}

	full := m.NewSession().Prefill(ids)
	assertFinite(full, "whole prefill (N=1300)")

	checkpoints := []int{split + 1, split + 50, split + 150, split + 300, N}
	ci := 0
	s := m.NewSession()
	s.Prefill(ids[:split])
	var inc []float32
	for p := split; p < N; p++ {
		inc = s.Step(ids[p])
		pos := p + 1
		assertFinite(inc, "incremental decode")
		if ci < len(checkpoints) && pos == checkpoints[ci] {
			ref := m.Forward(ids[:pos]).Logits[pos-1]
			if d := maxAbsDelta(ref, inc); d > 2e-5 {
				t.Fatalf("#4273: incremental decode diverges from cacheless Forward at pos=%d (%d decoded): max|delta|=%g", pos, pos-split, d)
			}
			ci++
		}
	}

	assertFloat32BitsEqual(t, "#4273 hybrid long-horizon split prefill/decode (N=1300)", full, inc)
}
