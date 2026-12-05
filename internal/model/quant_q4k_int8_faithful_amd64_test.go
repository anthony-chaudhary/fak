//go:build amd64

package model

import (
	"math"
	"math/rand"
	"testing"
)

func TestQ4KInt8DecodeFaithfulAMD64(t *testing.T) {
	if !detectAVX2() {
		t.Skip("AVX2 not available — amd64 int8 q4k reducer inactive")
	}
	if qtier < tierAVX2 {
		t.Skip("resolved kernel tier below AVX2 — no asm reducer to witness")
	}
	prev := q4kSDOTForce
	q4kSDOTForce = 1
	t.Cleanup(func() { q4kSDOTForce = prev })
	if !q4kSDOTEnabled() {
		t.Fatalf("forced int8 gate did not take (q4kSDOTForce=%d)", q4kSDOTForce)
	}

	const out, in = 512, 5120 // Qwen3.6-27B hidden reduction dim (5120 = 20 Q4_K super-blocks).
	rng := rand.New(rand.NewSource(20260709))
	nblk := in / qkK
	raw := make([]byte, out*nblk*q4kBlockBytes)
	blk := make([]byte, q4kBlockBytes)
	for o := 0; o < out; o++ {
		for b := 0; b < nblk; b++ {
			randQ4KBlockBounded(rng, blk, 2, 6)
			off := (o*nblk + b) * q4kBlockBytes
			copy(raw[off:off+q4kBlockBytes], blk)
		}
	}
	qt := quantizeQ4KFromRaw(raw, out, in)

	x := make([]float32, in)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}

	yInt8 := make([]float32, out)
	q4kMatRowsInto(qt, x, yInt8) // AVX2 int8 SDOT path (gate forced on)
	yF32 := make([]float32, out)
	q4kMatRowsRange(qt, x, yF32, 0, out) // f32 scalar dequant reference

	var sumSq float64
	for o := 0; o < out; o++ {
		sumSq += float64(yF32[o]) * float64(yF32[o])
	}
	rms := math.Sqrt(sumSq / float64(out))
	if rms < 1e-9 {
		t.Fatalf("f32 reference RMS ~0; bad test data")
	}
	var maxRel float64
	for o := 0; o < out; o++ {
		if rel := math.Abs(float64(yInt8[o]-yF32[o])) / rms; rel > maxRel {
			maxRel = rel
		}
	}
	if maxRel > 0.05 {
		t.Fatalf("amd64 int8 q4k decode vs f32 max-abs/RMS %.4f exceeds 0.05 (tier=%d)", maxRel, qtier)
	}
	t.Logf("amd64 AVX2 int8 q4k decode vs f32: max-abs/RMS = %.4e (out=%d in=%d rms=%.4g tier=%d)", maxRel, out, in, rms, qtier)
}
