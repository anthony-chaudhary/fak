package model

import (
	"math"
	"math/rand"
	"testing"
)

func TestQ4KInt8DotMatchesF32(t *testing.T) {
	if !q4kSDOTEnabled() {
		t.Skip("q4_k int8 SDOT path inactive on this arch (f32 scalar path is current)")
	}
	const out, in = 48, 768 // nblk = 3
	rng := rand.New(rand.NewSource(23))
	nblk := in / qkK
	raw := make([]byte, out*nblk*q4kBlockBytes)
	blk := make([]byte, q4kBlockBytes)
	for o := 0; o < out; o++ {
		for b := 0; b < nblk; b++ {
			randQ4KBlock(rng, blk)
			off := (o*nblk + b) * q4kBlockBytes
			copy(raw[off:off+q4kBlockBytes], blk)
		}
	}
	qt := quantizeQ4KFromRaw(raw, out, in)

	x := make([]float32, in)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	yInt8 := q4kMatRows(qt, x) // SDOT int8 path (quantizeVecQ8 once, reuse)
	yF32 := make([]float32, out)
	q4kMatRowsRange(qt, x, yF32, 0, out) // f32 scalar reference path

	var sumSq, maxRel float64
	for o := 0; o < out; o++ {
		sumSq += float64(yF32[o]) * float64(yF32[o])
	}
	rms := math.Sqrt(sumSq / float64(out))
	if rms < 1e-9 {
		t.Fatalf("f32 reference RMS ~0; bad test data")
	}
	for o := 0; o < out; o++ {
		if rel := math.Abs(float64(yInt8[o]-yF32[o])) / rms; rel > maxRel {
			maxRel = rel
		}
	}
	if maxRel > 0.05 {
		t.Fatalf("q4_k int8 vs f32 max-abs/RMS %.4f exceeds 0.05 (activation-quant tolerance)", maxRel)
	}
	t.Logf("q4_k int8 vs f32 max-abs/RMS = %.4e (in=%d, rms=%.4g)", maxRel, in, rms)
}

func benchQ4KMatRows(b *testing.B, out, in int, int8 bool) {
	rng := rand.New(rand.NewSource(7))
	nblk := in / qkK
	raw := make([]byte, out*nblk*q4kBlockBytes)
	blk := make([]byte, q4kBlockBytes)
	for o := 0; o < out; o++ {
		for k := 0; k < nblk; k++ {
			randQ4KBlock(rng, blk)
			off := (o*nblk + k) * q4kBlockBytes
			copy(raw[off:off+q4kBlockBytes], blk)
		}
	}
	qt := quantizeQ4KFromRaw(raw, out, in)
	x := make([]float32, in)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	y := make([]float32, out)
	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		if int8 {
			q4kMatRowsInto(qt, x, y) // dispatches to the SDOT int8 path when q4kSDOTEnabled
		} else {
			q4kMatRowsRange(qt, x, y, 0, out) // f32 scalar reference path
		}
	}
	weightGiB := float64(out*nblk*q4kBlockBytes) / (1 << 30)
	b.ReportMetric(weightGiB, "weightGiB")
}

func BenchmarkQ4KMatRowsF32(b *testing.B) {
	benchQ4KMatRows(b, 5120, 5120, false)
}

func BenchmarkQ4KMatRowsInt8(b *testing.B) {
	if !q4kSDOTEnabled() {
		b.Skip("q4_k int8 SDOT path inactive on this arch")
	}
	benchQ4KMatRows(b, 5120, 5120, true)
}
