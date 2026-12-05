package model

import (
	"encoding/binary"
	"math"
	"testing"
)

func benchKQuantFixture(b *testing.B, out, in int) (*kQuantTensor, []float32) {
	b.Helper()
	nblk := in / qkK
	bb := kindQ5K.blockBytes()
	raw := make([]byte, out*nblk*bb)
	lcgBytes(raw, 0xfeedface12345678)
	for o := 0; o < out; o++ {
		for bk := 0; bk < nblk; bk++ {
			blk := raw[(o*nblk+bk)*bb:]
			binary.LittleEndian.PutUint16(blk[0:], f16One) // d
			binary.LittleEndian.PutUint16(blk[2:], 0)      // min
		}
	}
	qt := quantizeKQuantFromRaw(raw, out, in, kindQ5K)
	x := make([]float32, in)
	for i := range x {
		x[i] = float32((i*13)%29) - 14
	}
	return qt, x
}

func BenchmarkQ5KF32GEMV(b *testing.B) {
	qt, x := benchKQuantFixture(b, 2048, 6144)
	y := make([]float32, qt.out)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		kQuantMatRowsRange(qt, x, y, 0, qt.out)
	}
}

func BenchmarkQ5KInt8GEMV(b *testing.B) {
	qt, x := benchKQuantFixture(b, 2048, 6144)
	y := make([]float32, qt.out)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		qv := quantizeVecQ8(x)
		q5kMatRowsRangeInt8(qt, qv, y, 0, qt.out)
	}
}

const (
	benchQ2KOut = 12288
	benchQ2KIn  = 5120
)

func benchQ2KFixture(b *testing.B, out, in int) (*kQuantTensor, []float32) {
	b.Helper()
	raw := make([]byte, out*(in/qkK)*q2kBlockBytes)
	lcgBytes(raw, 0xfeedface12345678)
	pinResidentQuantScales(raw, out, in/qkK, kindQ2K)
	qt := quantizeKQuantFromRaw(raw, out, in, kindQ2K)
	x := make([]float32, in)
	for i := range x {
		x[i] = float32((i*13)%29) - 14
	}
	activationNonZero := false
	for _, v := range x {
		if v != 0 {
			activationNonZero = true
			break
		}
	}
	if !activationNonZero {
		b.Fatal("Q2_K fixture activation is all-zero; bench would silently no-op")
	}
	weightNonZero := false
	for _, by := range raw {
		if by != 0 {
			weightNonZero = true
			break
		}
	}
	if !weightNonZero {
		b.Fatal("Q2_K fixture quantized weight is all-zero; bench would silently no-op")
	}
	return qt, x
}

func BenchmarkQ2KF32GEMV(b *testing.B) {
	prev := kQuantSDOTForce
	b.Cleanup(func() { kQuantSDOTForce = prev })
	setKQuantSDOTForTest(false)
	qt, x := benchQ2KFixture(b, benchQ2KOut, benchQ2KIn)
	budget := kQuantDecodeWorkers() // captured ONCE, shared by the timed path and the oracle
	want := make([]float32, qt.out)
	kQuantMatRowsIntoWorkers(qt, x, want, budget)
	nonZero := false
	for _, v := range want {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			b.Fatalf("Q2_K f32 fixture produced non-finite output %v", v)
		}
		if v != 0 {
			nonZero = true
		}
	}
	if !nonZero {
		b.Fatal("Q2_K f32 fixture produced all-zero output; bench would silently no-op")
	}
	y := make([]float32, qt.out)
	for i := range y {
		y[i] = 0
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		kQuantMatRowsIntoWorkers(qt, x, y, budget)
	}
	b.StopTimer()
	if !q2kSameBits(y, want) {
		b.Fatal("Q2_K f32 timed production path != pre-timing f32 oracle")
	}
	nonZero = false
	for _, v := range y {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			b.Fatalf("Q2_K f32 timed loop produced non-finite output %v", v)
		}
		if v != 0 {
			nonZero = true
		}
	}
	if !nonZero {
		b.Fatal("Q2_K f32 timed loop wrote no output; bench would silently no-op")
	}
}

func BenchmarkQ2KInt8KernelGEMV(b *testing.B) {
	prev := kQuantSDOTForce
	b.Cleanup(func() { kQuantSDOTForce = prev })
	setKQuantSDOTForTest(true)
	qt, x := benchQ2KFixture(b, benchQ2KOut, benchQ2KIn)
	qv := quantizeVecQ8(x) // pre-quantized ONCE, outside the timed loop: kernel-only diagnostic
	want := make([]float32, qt.out)
	q2kMatRowsRangeInt8(qt, qv, want, 0, qt.out)
	nonZero := false
	for _, v := range want {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			b.Fatalf("Q2_K int8 kernel fixture produced non-finite output %v", v)
		}
		if v != 0 {
			nonZero = true
		}
	}
	if !nonZero {
		b.Fatal("Q2_K int8 kernel fixture produced all-zero output; bench would silently no-op")
	}
	y := make([]float32, qt.out)
	for i := range y {
		y[i] = 0
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		q2kMatRowsRangeInt8(qt, qv, y, 0, qt.out)
	}
	b.StopTimer()
	if !q2kSameBits(y, want) {
		b.Fatal("Q2_K int8 kernel timed loop != pre-timing kernel oracle")
	}
	nonZero = false
	for _, v := range y {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			b.Fatalf("Q2_K int8 kernel timed loop produced non-finite output %v", v)
		}
		if v != 0 {
			nonZero = true
		}
	}
	if !nonZero {
		b.Fatal("Q2_K int8 kernel timed loop wrote no output; bench would silently no-op")
	}
}

func BenchmarkQ2KInt8EndToEndGEMV(b *testing.B) {
	prev := kQuantSDOTForce
	b.Cleanup(func() { kQuantSDOTForce = prev })
	qt, x := benchQ2KFixture(b, benchQ2KOut, benchQ2KIn)
	budget := kQuantDecodeWorkers() // captured ONCE, shared by both matched arms

	setKQuantSDOTForTest(true)
	gotOn := make([]float32, qt.out)
	kQuantMatRowsIntoWorkers(qt, x, gotOn, budget)
	direct := make([]float32, qt.out)
	q2kMatRowsRangeInt8Raw(qt.raw, qt, quantizeVecQ8(x), direct, 0, qt.out)
	if !q2kSameBits(gotOn, direct) {
		b.Fatal("Q2_K caller reachability: production caller (gate ON) != direct int8 kernel")
	}
	nonZero := false
	for _, v := range gotOn {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			b.Fatalf("Q2_K end-to-end fixture produced non-finite output %v", v)
		}
		if v != 0 {
			nonZero = true
		}
	}
	if !nonZero {
		b.Fatal("Q2_K end-to-end fixture produced all-zero output; bench would silently no-op")
	}

	setKQuantSDOTForTest(false)
	gotOff := make([]float32, qt.out)
	kQuantMatRowsIntoWorkers(qt, x, gotOff, budget)
	ref := make([]float32, qt.out)
	kQuantMatRowsRange(qt, x, ref, 0, qt.out)
	if !q2kSameBits(gotOff, ref) {
		b.Fatal("Q2_K default-off invariant: gate OFF caller != f32 reference")
	}

	setKQuantSDOTForTest(true)
	y := make([]float32, qt.out)
	for i := range y {
		y[i] = 0
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		kQuantMatRowsIntoWorkers(qt, x, y, budget)
	}
	b.StopTimer()
	if !q2kSameBits(y, direct) {
		b.Fatal("Q2_K end-to-end timed production path != pre-timing int8 oracle")
	}
	nonZero = false
	for _, v := range y {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			b.Fatalf("Q2_K end-to-end timed loop produced non-finite output %v", v)
		}
		if v != 0 {
			nonZero = true
		}
	}
	if !nonZero {
		b.Fatal("Q2_K end-to-end timed loop wrote no output; bench would silently no-op")
	}
}
