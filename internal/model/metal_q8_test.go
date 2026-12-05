//go:build darwin && arm64 && cgo

package model

import (
	"fmt"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/metalgemm"
)

func TestMetalQ8GemvMatchesCPU(t *testing.T) {
	if !metalgemm.Available() {
		t.Skip("no Metal device available")
	}
	defer metalgemm.ResetQ8()
	cases := []struct{ out, in int }{
		{256, 256}, {512, 1024}, {5120, 5120}, // hidden-size GEMV
	}
	for _, c := range cases {
		wf := randomVecF(c.out*c.in, 42)
		qt := quantizeQ8(wf, c.out, c.in)
		x := randomVecF(c.in, 7)
		qv := quantizeVecQ8(x)
		ref := qMatRows(qt, qv) // CPU Q8 GEMV (int8×int8 → int32, float-scaled)

		w := metalgemm.UploadQ8(qt.q, qt.d, c.out, c.in)
		if w == nil {
			t.Fatalf("UploadQ8(%d,%d) returned nil", c.out, c.in)
		}
		got := make([]float32, c.out)
		w.GEMV(qv.q, qv.d, got)

		cos, maxRel := cosineAndMaxRel(ref, got)
		if cos < 0.9999 || maxRel > 5e-3 {
			t.Errorf("q8 GEMV [%d,%d]: cosine=%.6f maxRel=%.4g (want cos>=0.9999, maxRel<=5e-3)\n  ref[:4]=%v\n  got[:4]=%v",
				c.out, c.in, cos, maxRel, ref[:4], got[:4])
		} else {
			t.Logf("q8 GEMV [%d,%d]: cosine=%.6f maxRel=%.4g OK", c.out, c.in, cos, maxRel)
		}
		metalgemm.ResetQ8()
	}
}

func TestMetalQ8GemvGroupMatchesSingle(t *testing.T) {
	if !metalgemm.Available() {
		t.Skip("no Metal device available")
	}
	defer metalgemm.ResetQ8()
	in := 1024
	outs := []int{512, 1024, 256, 1536} // different out dims, shared in
	x := randomVecF(in, 9)
	qv := quantizeVecQ8(x)
	ws := make([]*metalgemm.Q8Weight, len(outs))
	singles := make([][]float32, len(outs))
	for i, out := range outs {
		qt := quantizeQ8(randomVecF(out*in, int64(200+i)), out, in)
		w := metalgemm.UploadQ8(qt.q, qt.d, out, in)
		if w == nil {
			t.Fatalf("UploadQ8(%d,%d) returned nil", out, in)
		}
		ws[i] = w
		y := make([]float32, out)
		w.GEMV(qv.q, qv.d, y)
		singles[i] = y
	}
	group := metalgemm.GEMVGroupQ8(ws, qv.q, qv.d)
	if len(group) != len(ws) {
		t.Fatalf("GEMVGroupQ8 returned %d results, want %d", len(group), len(ws))
	}
	for i := range ws {
		if len(group[i]) != outs[i] {
			t.Fatalf("group[%d] len=%d want %d", i, len(group[i]), outs[i])
		}
		for o := 0; o < outs[i]; o++ {
			if d := group[i][o] - singles[i][o]; d > 1e-3 || d < -1e-3 {
				t.Fatalf("group[%d][%d]=%g != single %g", i, o, group[i][o], singles[i][o])
			}
		}
	}
	t.Logf("GEMVGroupQ8 matches single GEMV across %d weights (outs=%v)", len(ws), outs)
}

func TestMetalQ8GemmMatchesCPU(t *testing.T) {
	if !metalgemm.Available() {
		t.Skip("no Metal device available")
	}
	defer metalgemm.ResetQ8()
	cases := []struct{ out, in, P int }{
		{256, 256, 5},
		{512, 1024, 22},
		{5120, 5120, 16},
	}
	for _, c := range cases {
		qt := quantizeQ8(randomVecF(c.out*c.in, 31), c.out, c.in)
		qp := quantizeBatchPanel(randomVecF(c.P*c.in, 37), c.P, c.in)
		ref := qGemm8(qt, qp)

		w := metalgemm.UploadQ8(qt.q, qt.d, c.out, c.in)
		if w == nil {
			t.Fatalf("UploadQ8(%d,%d) returned nil", c.out, c.in)
		}
		got := make([]float32, c.P*c.out)
		w.GEMM(qp.q, qp.d, c.P, got)

		cos, maxRel := cosineAndMaxRel(ref, got)
		if cos < 0.999 || maxRel > 2e-2 {
			t.Errorf("q8 GEMM [%d,%d]x%d: cosine=%.6f maxRel=%.4g (want cos>=0.999, maxRel<=2e-2)\n  ref[:4]=%v\n  got[:4]=%v",
				c.out, c.in, c.P, cos, maxRel, ref[:4], got[:4])
		} else {
			t.Logf("q8 GEMM [%d,%d]x%d: cosine=%.6f maxRel=%.4g OK", c.out, c.in, c.P, cos, maxRel)
		}
		metalgemm.ResetQ8()
	}
}

func TestMetalQ8GemmGroupMatchesSingles(t *testing.T) {
	if !metalgemm.Available() {
		t.Skip("no Metal device available")
	}
	defer metalgemm.ResetQ8()
	const in, P = 1024, 7
	outs := []int{512, 1024, 256, 1536}
	qp := quantizeBatchPanel(randomVecF(P*in, 63), P, in)
	ws := make([]*metalgemm.Q8Weight, len(outs))
	singles := make([][]float32, len(outs))
	for i, out := range outs {
		qt := quantizeQ8(randomVecF(out*in, int64(500+i)), out, in)
		w := metalgemm.UploadQ8(qt.q, qt.d, out, in)
		if w == nil {
			t.Fatalf("UploadQ8(%d,%d) returned nil", out, in)
		}
		ws[i] = w
		y := make([]float32, P*out)
		w.GEMM(qp.q, qp.d, P, y)
		singles[i] = y
	}
	group := metalgemm.GEMMGroupQ8(ws, qp.q, qp.d, P)
	if len(group) != len(ws) {
		t.Fatalf("GEMMGroupQ8 returned %d results, want %d", len(group), len(ws))
	}
	for i := range ws {
		if len(group[i]) != P*outs[i] {
			t.Fatalf("group[%d] len=%d want %d", i, len(group[i]), P*outs[i])
		}
		for j := range group[i] {
			if d := group[i][j] - singles[i][j]; d > 1e-3 || d < -1e-3 {
				t.Fatalf("group[%d][%d]=%g != single %g", i, j, group[i][j], singles[i][j])
			}
		}
	}
	t.Logf("GEMMGroupQ8 matches single GEMM across %d weights (outs=%v P=%d)", len(ws), outs, P)
}

func TestMetalQ8GemmDispatchMatchesCPU(t *testing.T) {
	if !metalgemm.Available() {
		t.Skip("no Metal device available")
	}
	defer metalgemm.ResetQ8()
	cfg := qwen35HybridQ4KTestCfg()
	m := NewSynthetic(cfg)
	m.Quantize()
	s := m.NewSession()
	s.MetalQ4K = true
	name := layerName(0, "linear_attn.in_proj_b.weight")
	qt := m.q8(name)
	P := 9
	qp := quantizeBatchPanel(randomVecF(P*qt.in, 43), P, qt.in)
	ref := qGemm8(qt, qp)
	got := s.q8GemmDispatch(name, qt, qp)
	if len(got) != len(ref) {
		t.Fatalf("dispatch len=%d want %d", len(got), len(ref))
	}
	cos, maxRel := cosineAndMaxRel(ref, got)
	if cos < 0.999 || maxRel > 2e-2 {
		t.Fatalf("dispatch q8 GEMM: cosine=%.6f maxRel=%.4g (want cos>=0.999, maxRel<=2e-2)", cos, maxRel)
	}
}

func BenchmarkMetalQ8Gemv(b *testing.B) {
	if !metalgemm.Available() {
		b.Skip("no Metal device available")
	}
	defer metalgemm.ResetQ8()
	out, in := 5120, 5120
	qt := quantizeQ8(randomVecF(out*in, 1), out, in)
	qv := quantizeVecQ8(randomVecF(in, 2))
	w := metalgemm.UploadQ8(qt.q, qt.d, out, in)
	if w == nil {
		b.Fatal("UploadQ8 returned nil")
	}
	y := make([]float32, out)
	weightBytes := float64(out)*float64(in) + float64(out)*float64(in)/32.0*4.0 // codes + scales
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		w.GEMV(qv.q, qv.d, y)
	}
	b.StopTimer()
	if secs := b.Elapsed().Seconds(); secs > 0 {
		b.ReportMetric(weightBytes*float64(b.N)/secs/1e9, "GB/s")
	}
}

func BenchmarkMetalQ8GemmPSweep(b *testing.B) {
	if !metalgemm.Available() {
		b.Skip("no Metal device available")
	}
	defer metalgemm.ResetQ8()
	out, in := 5120, 5120
	qt := quantizeQ8(randomVecF(out*in, 51), out, in)
	w := metalgemm.UploadQ8(qt.q, qt.d, out, in)
	if w == nil {
		b.Fatal("UploadQ8 returned nil")
	}
	weightBytes := float64(out)*float64(in) + float64(out)*float64(in)/32.0*4.0
	for _, P := range []int{22, 64, 256, 512, 1024} {
		qp := quantizeBatchPanel(randomVecF(P*in, int64(700+P)), P, in)
		Y := make([]float32, P*out)
		b.Run(fmt.Sprintf("P=%d", P), func(b *testing.B) {
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				w.GEMM(qp.q, qp.d, P, Y)
			}
			b.StopTimer()
			if s := b.Elapsed().Seconds(); s > 0 {
				b.ReportMetric(weightBytes*float64(b.N)/s/1e9, "GB/s")
				b.ReportMetric(2*float64(out)*float64(in)*float64(P)*float64(b.N)/s/1e9, "GFLOP/s")
				b.ReportMetric(s/float64(b.N)*1e3, "ms/op")
			}
		})
	}
}
