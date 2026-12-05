package model

import (
	"math"
	"math/rand"
	"testing"
)

func TestQ2BlockRoundTrip(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	src := make([]float32, qBlk2)
	got := make([]float32, qBlk2)
	packed := make([]byte, qBlk2/4)
	for trial := 0; trial < 1000; trial++ {
		scale := float32(rng.NormFloat64())
		if scale < 0 {
			scale = -scale
		}
		if scale < 1e-3 {
			scale = 1e-3
		}
		zero := trial%50 == 0
		for i := range src {
			if zero {
				src[i] = 0
			} else {
				src[i] = float32(rng.NormFloat64()) * scale
			}
		}
		d := quantizeQ2Block(packed, src)
		dequantQ2Block(got, d, packed)
		bound := d*0.5 + 1e-5
		for i := range src {
			if math.Abs(float64(src[i]-got[i])) > float64(bound) {
				t.Fatalf("trial %d idx %d: src=%v got=%v d=%v bound=%v", trial, i, src[i], got[i], d, bound)
			}
		}
		if zero && d != 0 {
			t.Fatalf("trial %d: zero block quantized to non-zero scale %v", trial, d)
		}
	}
}

func TestQ2MatRowsMatchesDequant(t *testing.T) {
	const out, in = 64, 512 // in is a multiple of qBlk2
	rng := rand.New(rand.NewSource(7))
	w := make([]float32, out*in)
	for i := range w {
		w[i] = float32(rng.NormFloat64()) * 0.05 // LLM-weight-like magnitude
	}
	x := make([]float32, in)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	qt := quantizeQ2(w, out, in)
	yQ2 := q2MatRows(qt, x)
	yRef := matRows(dequantQ2Tensor(qt), x, out, in) // same int2 values, dense dot

	var sumSq, maxAbs float64
	for o := 0; o < out; o++ {
		sumSq += float64(yRef[o]) * float64(yRef[o])
		if e := math.Abs(float64(yQ2[o] - yRef[o])); e > maxAbs {
			maxAbs = e
		}
	}
	rms := math.Sqrt(sumSq / float64(out))
	if rms < 1e-9 {
		t.Fatalf("reference RMS ~0; bad test data")
	}
	if rel := maxAbs / rms; rel > 1e-4 {
		t.Fatalf("int2 GEMV max-abs/RMS %.6f exceeds 1e-4 (out=%d in=%d rms=%v)", rel, out, in, rms)
	}
}

func TestQ2MemoryReduction(t *testing.T) {
	const out, in = 32, 256
	rng := rand.New(rand.NewSource(11))
	w := make([]float32, out*in)
	for i := range w {
		w[i] = float32(rng.NormFloat64()) * 0.05
	}
	q2 := quantizeQ2(w, out, in)
	q4 := quantizeQ4(w, out, in)
	q8 := quantizeQ8(w, out, in)

	q2Codes, q4Codes, q8Codes := len(q2.q), len(q4.q), len(q8.q)
	if q2Codes*4 != q8Codes {
		t.Fatalf("int2 code bytes %d not exactly 4x smaller than int8 %d", q2Codes, q8Codes)
	}
	if q2Codes*2 != q4Codes {
		t.Fatalf("int2 code bytes %d not exactly 2x smaller than int4 %d", q2Codes, q4Codes)
	}

	q2Bytes := q2.footprintBytes()
	q8Bytes := q8Codes + 4*len(q8.d)
	if q2Bytes*2 > q8Bytes {
		t.Fatalf("int2 footprint %d B not ≥2x smaller than int8 %d B", q2Bytes, q8Bytes)
	}
	if got, want := float64(q8Bytes)/float64(q2Bytes), 3.0; math.Abs(got-want) > 0.05 {
		t.Fatalf("int2-vs-int8 footprint ratio %.3f not ~%.1f", got, want)
	}
}

func q2benchDequantQ8(qt *q8Tensor) []float32 {
	w := make([]float32, qt.out*qt.in)
	for o := 0; o < qt.out; o++ {
		for b := 0; b < qt.nblk; b++ {
			d := qt.d[o*qt.nblk+b]
			base := o*qt.in + b*qBlk
			for i := 0; i < qBlk; i++ {
				w[base+i] = float32(qt.q[base+i]) * d
			}
		}
	}
	return w
}

func q2benchDequantQ4(qt *q4Tensor) []float32 {
	w := make([]float32, qt.out*qt.in)
	half := qBlk4 / 2
	blk := make([]float32, qBlk4)
	for o := 0; o < qt.out; o++ {
		for b := 0; b < qt.nblk; b++ {
			dequantQ4Block(blk, qt.d[o*qt.nblk+b], qt.q[o*qt.nblk*half+b*half:])
			copy(w[o*qt.in+b*qBlk4:], blk)
		}
	}
	return w
}

func TestQ2AccuracyAcrossBitWidths(t *testing.T) {
	const out, in = 96, 1024
	rng := rand.New(rand.NewSource(20))
	w := make([]float32, out*in)
	for i := range w {
		w[i] = float32(rng.NormFloat64()) * 0.05
	}
	x := make([]float32, in)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	yRef := matRows(w, x, out, in)
	acc8 := cosine(yRef, matRows(q2benchDequantQ8(quantizeQ8(w, out, in)), x, out, in))
	acc4 := cosine(yRef, matRows(q2benchDequantQ4(quantizeQ4(w, out, in)), x, out, in))
	acc2 := cosine(yRef, matRows(dequantQ2Tensor(quantizeQ2(w, out, in)), x, out, in))
	t.Logf("GEMV-output cosine vs f32: INT8=%.6f INT4=%.6f INT2=%.6f", acc8, acc4, acc2)

	if acc4 < 0.90*acc8 {
		t.Fatalf("INT4 accuracy %.6f below 90%% of INT8 %.6f", acc4, acc8)
	}
	if !(acc8 >= acc4 && acc4 >= acc2) {
		t.Fatalf("accuracy not monotone in bit width: INT8=%.6f INT4=%.6f INT2=%.6f", acc8, acc4, acc2)
	}
	if acc2 < 0.5 {
		t.Fatalf("INT2 accuracy %.6f below conservative floor 0.5", acc2)
	}
}
