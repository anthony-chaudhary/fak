package model

import (
	"encoding/binary"
	"math"
	"testing"
)

func TestQ5KInt8MatchesF32(t *testing.T) {
	const (
		out = 9   // odd, to exercise the parallel row split's tail
		in  = 512 // 2 super-blocks per row
	)
	nblk := in / qkK
	bb := kindQ5K.blockBytes()
	raw := make([]byte, out*nblk*bb)
	lcgBytes(raw, 0x123456789abcdef0)
	for o := 0; o < out; o++ {
		for b := 0; b < nblk; b++ {
			blk := raw[(o*nblk+b)*bb:]
			binary.LittleEndian.PutUint16(blk[0:], f16One) // d = 1.0
			binary.LittleEndian.PutUint16(blk[2:], 0)      // min = 0 keeps decoded weights finite
		}
	}
	qt := quantizeKQuantFromRaw(raw, out, in, kindQ5K)
	x := make([]float32, in)
	for i := range x {
		x[i] = float32((i*7)%23) - 11
	}

	setKQuantSDOTForTest(false)
	want := kQuantMatRows(qt, x)
	if len(want) != out {
		t.Fatalf("ref len=%d want %d", len(want), out)
	}

	setKQuantSDOTForTest(true)
	t.Cleanup(func() { kQuantSDOTForce = 0 })
	got := kQuantMatRows(qt, x)
	if len(got) != out {
		t.Fatalf("int8 len=%d want %d", len(got), out)
	}

	var dot, ng, nw float64
	var maxRel float64
	for o := 0; o < out; o++ {
		dot += float64(got[o]) * float64(want[o])
		ng += float64(got[o]) * float64(got[o])
		nw += float64(want[o]) * float64(want[o])
		den := math.Abs(float64(want[o]))
		if den < 1 {
			den = 1
		}
		if rel := math.Abs(float64(got[o]-want[o])) / den; rel > maxRel {
			maxRel = rel
		}
	}
	cos := dot / (math.Sqrt(ng)*math.Sqrt(nw) + 1e-12)
	if cos < 0.9999 {
		t.Fatalf("int8 Q5_K vs f32 cosine %.6f < 0.9999 (got=%v want=%v)", cos, got, want)
	}
	if maxRel > 0.02 {
		t.Fatalf("int8 Q5_K vs f32 max rel err %.4f > 0.02", maxRel)
	}
	t.Logf("Q5_K int8 vs f32: cosine=%.8f maxRel=%.5f", cos, maxRel)
}

func TestQ6KInt8MatchesF32(t *testing.T) {
	const (
		out = 9   // odd, to exercise the parallel row split's tail
		in  = 512 // 2 super-blocks per row
	)
	nblk := in / qkK
	bb := kindQ6K.blockBytes()
	raw := make([]byte, out*nblk*bb)
	lcgBytes(raw, 0x0fedcba987654321)
	for o := 0; o < out; o++ {
		for b := 0; b < nblk; b++ {
			blk := raw[(o*nblk+b)*bb:]
			binary.LittleEndian.PutUint16(blk[bb-2:], f16One)
		}
	}
	qt := quantizeKQuantFromRaw(raw, out, in, kindQ6K)
	x := make([]float32, in)
	for i := range x {
		x[i] = float32((i*7)%23) - 11
	}

	setKQuantSDOTForTest(false)
	want := kQuantMatRows(qt, x)
	if len(want) != out {
		t.Fatalf("ref len=%d want %d", len(want), out)
	}

	setKQuantSDOTForTest(true)
	t.Cleanup(func() { kQuantSDOTForce = 0 })
	got := kQuantMatRows(qt, x)
	if len(got) != out {
		t.Fatalf("int8 len=%d want %d", len(got), out)
	}

	var dot, ng, nw float64
	var maxRel float64
	for o := 0; o < out; o++ {
		dot += float64(got[o]) * float64(want[o])
		ng += float64(got[o]) * float64(got[o])
		nw += float64(want[o]) * float64(want[o])
		den := math.Abs(float64(want[o]))
		if den < 1 {
			den = 1
		}
		if rel := math.Abs(float64(got[o]-want[o])) / den; rel > maxRel {
			maxRel = rel
		}
	}
	cos := dot / (math.Sqrt(ng)*math.Sqrt(nw) + 1e-12)
	if cos < 0.9999 {
		t.Fatalf("int8 Q6_K vs f32 cosine %.6f < 0.9999 (got=%v want=%v)", cos, got, want)
	}
	if maxRel > 0.02 {
		t.Fatalf("int8 Q6_K vs f32 max rel err %.4f > 0.02", maxRel)
	}
	t.Logf("Q6_K int8 vs f32: cosine=%.8f maxRel=%.5f", cos, maxRel)
}

func TestKQuantInt8Gate(t *testing.T) {
	if kQuantSDOTForce != 0 {
		t.Fatalf("kQuantSDOTForce must default to 0 (env-decided, not force-on), got %d", kQuantSDOTForce)
	}
	for _, kind := range []kQuantKind{kindQ5K, kindQ6K} {
		if got := kQuantSDOTEnabled(kind); got != kQuantSDOTDefault {
			t.Fatalf("kQuantSDOTEnabled(%s)=%v must track the FAK_KQ_INT8 env default %v", kind, got, kQuantSDOTDefault)
		}
	}
}
