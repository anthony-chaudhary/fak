package model

import (
	"encoding/binary"
	"testing"
)

func benchQ6KFixture(b *testing.B, out, in int) (*kQuantTensor, []float32) {
	b.Helper()
	nblk := in / qkK
	bb := kindQ6K.blockBytes()
	raw := make([]byte, out*nblk*bb)
	lcgBytes(raw, 0xfeedface12345678)
	for o := 0; o < out; o++ {
		for bk := 0; bk < nblk; bk++ {
			blk := raw[(o*nblk+bk)*bb:]
			binary.LittleEndian.PutUint16(blk[q6kBlockBytes-2:], f16One) // d=1.0
		}
	}
	qt := quantizeKQuantFromRaw(raw, out, in, kindQ6K)
	x := make([]float32, in)
	for i := range x {
		x[i] = float32((i*13)%29) - 14
	}
	return qt, x
}

func BenchmarkQ6KF32GEMV(b *testing.B) {
	qt, x := benchQ6KFixture(b, 6144, 2048)
	y := make([]float32, qt.out)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		kQuantMatRowsRange(qt, x, y, 0, qt.out)
	}
}

func BenchmarkQ6KInt8GEMV(b *testing.B) {
	qt, x := benchQ6KFixture(b, 6144, 2048)
	y := make([]float32, qt.out)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		qv := quantizeVecQ8(x)
		q6kMatRowsRangeInt8(qt, qv, y, 0, qt.out)
	}
}
