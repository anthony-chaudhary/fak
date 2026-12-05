//go:build arm64 && !(fakaccel && darwin && cgo)

package model

import (
	"fmt"
	"testing"
)

func BenchmarkPrefillTileVsCell478(b *testing.B) {
	if !detectDotProd() {
		b.Skip("FEAT_DotProd (asimddp) not available — NEON prefill GEMM inactive")
	}
	shapes := []struct {
		name    string
		out, in int
	}{
		{"qkv_1536x1536", 1536, 1536},
		{"gateup_8960x1536", 8960, 1536},
		{"down_1536x8960", 1536, 8960},
	}
	const P = 64 // prefill token block
	for _, s := range shapes {
		w := mkVec(s.out*s.in, uint64(s.out*s.in*131+7))
		qt := quantizeQ8(w, s.out, s.in)
		X := mkVec(P*s.in, uint64(P*s.in*977+3))
		qp := quantizeBatchPanel(X, P, s.in)
		Y := make([]float32, P*s.out)
		macs := float64(s.out) * float64(s.in) * float64(P)
		run := func(b *testing.B, fn func(*q8Tensor, *q8Panel, []float32)) {
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				fn(qt, qp, Y)
			}
			b.StopTimer()
			b.ReportMetric(macs/(float64(b.Elapsed().Nanoseconds())/float64(b.N)), "MAC/ns")
		}
		b.Run(fmt.Sprintf("%s_P%d/default", s.name, P), func(b *testing.B) { run(b, qGemm8Into) })
		b.Run(fmt.Sprintf("%s_P%d/tile4x4", s.name, P), func(b *testing.B) { run(b, qGemm8TileInto) })
		b.Run(fmt.Sprintf("%s_P%d/tile4x2", s.name, P), func(b *testing.B) { run(b, qGemm8Tile4x2Into) })
	}
}
