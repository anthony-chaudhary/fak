//go:build arm64 && !(fakaccel && darwin && cgo)

package model

import (
	"fmt"
	"testing"
)

func BenchmarkQuantizeRowScalarVsNEON(b *testing.B) {
	for _, width := range []int{576, 1536} {
		x := mkVec(width, uint64(width*131+17))
		nblk := width / qBlk
		q := make([]int8, width)
		d := make([]float32, nblk)

		b.Run(fmt.Sprintf("scalar/width%d", width), func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				quantizeRowQ8scalar(x, q, d, nblk)
			}
			b.StopTimer()
			b.ReportMetric(float64(width)*float64(b.N)/b.Elapsed().Seconds(), "float/s")
		})

		b.Run(fmt.Sprintf("neon/width%d", width), func(b *testing.B) {
			if !detectDotProd() {
				b.Skip("FEAT_DotProd (asimddp) not available — NEON quantizer inactive, scalar path only")
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				quantizeRowAsmNEON(&x[0], &q[0], &d[0], nblk)
			}
			b.StopTimer()
			b.ReportMetric(float64(width)*float64(b.N)/b.Elapsed().Seconds(), "float/s")
		})

		b.Run(fmt.Sprintf("vecneon/width%d", width), func(b *testing.B) {
			if !detectDotProd() {
				b.Skip("FEAT_DotProd (asimddp) not available — NEON quantizer inactive, scalar path only")
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				quantizeVecAsmNEON(&x[0], &q[0], &d[0], nblk)
			}
			b.StopTimer()
			b.ReportMetric(float64(width)*float64(b.N)/b.Elapsed().Seconds(), "float/s")
		})
	}
}
