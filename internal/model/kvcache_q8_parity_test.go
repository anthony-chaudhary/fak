package model

import (
	"math"
	"testing"
)

func TestQ8KVCacheLogitParityVsF32Synthetic(t *testing.T) {
	cfg := llamaArchConfig()
	cfg.DenseMLP = true
	cfg.HeadDim = 16
	cfg.HiddenSize = 64
	m := NewSynthetic(cfg)

	prompts := [][]int{
		{1, 2, 3, 4, 5},
		{3, 17, 5, 23, 41, 2, 19},
		{2, 5, 11, 23},
		{3, 7, 13, 29},
	}
	for _, p := range prompts {
		for _, id := range p {
			if id < 0 || id >= cfg.VocabSize {
				t.Fatalf("prompt id %d out of vocab range %d", id, cfg.VocabSize)
			}
		}
	}

	for i, ids := range prompts {
		q8 := m.NewSessionWithKVPrecision(KVPrecisionQ8_0)
		f32 := m.NewSessionWithKVPrecision(KVPrecisionFP32)

		if !q8.Cache.quantized() {
			t.Fatalf("prompt %d: q8 arm cache is not quantized (prec=%v); test would be vacuous", i, q8.KVPrecision)
		}
		if f32.Cache.quantized() {
			t.Fatalf("prompt %d: f32 control cache reports quantized", i)
		}

		gotQ8 := q8.Prefill(ids)
		gotF32 := f32.Prefill(ids)

		if n := q8.Cache.kvLen(0); n != len(ids) {
			t.Fatalf("prompt %d: q8 cache kvLen(0)=%d, want %d (prefill did not realize the q8 layout)", i, n, len(ids))
		}
		if n := f32.Cache.kvLen(0); n != len(ids) {
			t.Fatalf("prompt %d: f32 cache kvLen(0)=%d, want %d", i, n, len(ids))
		}

		if len(gotQ8) != cfg.VocabSize || len(gotF32) != cfg.VocabSize {
			t.Fatalf("prompt %d: logits len q8=%d f32=%d, want %d", i, len(gotQ8), len(gotF32), cfg.VocabSize)
		}

		var maxDelta float64
		for j := range gotQ8 {
			d := math.Abs(float64(gotQ8[j]) - float64(gotF32[j]))
			if d > maxDelta {
				maxDelta = d
			}
		}
		cs := cosine(gotQ8, gotF32)
		amQ8, amF32 := argmax(gotQ8), argmax(gotF32)

		t.Logf("prompt %d len=%d: argmax q8=%d f32=%d cosine=%.8f max|dlogit|=%.6g",
			i, len(ids), amQ8, amF32, cs, maxDelta)

		if amQ8 != amF32 {
			t.Errorf("prompt %d: argmax mismatch q8=%d f32=%d", i, amQ8, amF32)
		}
		if cs < 0.999 {
			t.Errorf("prompt %d: cosine(q8,f32)=%.8f below 0.999", i, cs)
		}
		if maxDelta == 0 {
			t.Errorf("prompt %d: q8 and f32 logits are bit-identical; q8 realization did not engage", i)
		}
	}
}
