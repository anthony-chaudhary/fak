//go:build darwin && arm64 && cgo

package model

import (
	"math/rand"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/metalgemm"
)

func randomQ6KTensor(out, in int, seed int64) *kQuantTensor {
	if in%qkK != 0 {
		panic("randomQ6KTensor: in not a multiple of 256")
	}
	nblk := in / qkK
	raw := make([]byte, out*nblk*q6kBlockBytes)
	rng := rand.New(rand.NewSource(seed))
	for i := range raw {
		raw[i] = byte(rng.Intn(256))
	}
	for o := 0; o < out; o++ {
		for b := 0; b < nblk; b++ {
			base := (o*nblk+b)*q6kBlockBytes + (q6kBlockBytes - 1) // high byte of d
			raw[base] = 0x2C | (raw[base] & 0x03)
		}
	}
	return &kQuantTensor{out: out, in: in, nblk: nblk, kind: kindQ6K, raw: raw}
}

func TestMetalQ6KGemmMatchesCPU(t *testing.T) {
	if !metalgemm.Available() {
		t.Skip("no Metal device available")
	}
	defer metalgemm.ResetQ4K()
	cases := []struct {
		out, in, P int
	}{
		{256, 512, 3},
		{1024, 1024, 5},
	}
	for _, c := range cases {
		qt := randomQ6KTensor(c.out, c.in, int64(100+c.out+c.in+c.P))
		X := randomVecF(c.P*c.in, int64(200+c.out+c.in+c.P))
		ref := make([]float32, c.P*c.out)
		kQuantMatRowsIntoBatch(qt, X, c.P, ref)

		w := metalgemm.UploadQ6K(qt.raw, c.out, c.in)
		if w == nil {
			t.Fatalf("UploadQ6K returned nil (out=%d in=%d P=%d)", c.out, c.in, c.P)
		}
		got := make([]float32, c.P*c.out)
		w.GEMM(X, c.P, got)
		cos, maxRel := cosineAndMaxRel(ref, got)
		if cos < 0.9999 || maxRel > 5e-3 {
			t.Fatalf("Q6K GEMM [out=%d in=%d P=%d]: cosine=%.6f maxRel=%.4g (want cos>=0.9999 maxRel<=5e-3)\n  ref[:4]=%v\n  got[:4]=%v",
				c.out, c.in, c.P, cos, maxRel, ref[:4], got[:4])
		}
		metalgemm.ResetQ4K()
	}
}

func TestMetalQ6KGemvMatchesCPU(t *testing.T) {
	if !metalgemm.Available() {
		t.Skip("no Metal device available")
	}
	defer metalgemm.ResetQ4K()
	cases := []struct {
		out, in int
	}{
		{64, 256},
		{96, 512},
		{128, 1024},
	}
	for _, c := range cases {
		qt := randomQ6KTensor(c.out, c.in, int64(7000+c.out+c.in))
		x := randomVecF(c.in, int64(7100+c.out+c.in))
		ref := kQuantMatRows(qt, x)

		w := metalgemm.UploadQ6K(qt.raw, c.out, c.in)
		if w == nil {
			t.Fatalf("UploadQ6K returned nil (out=%d in=%d)", c.out, c.in)
		}
		got := make([]float32, c.out)
		w.GEMV(x, got)

		cos, maxRel := cosineAndMaxRel(ref, got)
		if cos < 0.9999 || maxRel > 5e-3 {
			t.Fatalf("Q6K GEMV [out=%d in=%d]: cosine=%.6f maxRel=%.4g (want cos>=0.9999 maxRel<=5e-3)\n  ref[:4]=%v\n  got[:4]=%v",
				c.out, c.in, cos, maxRel, ref[:4], got[:4])
		}
		metalgemm.ResetQ4K()
	}
}

func TestMetalFusedMLPQ6DownMatchesCPU(t *testing.T) {
	if !metalgemm.Available() {
		t.Skip("no Metal device available")
	}
	defer metalgemm.ResetQ4K()
	cases := []struct{ H, I int }{
		{256, 512},
		{1024, 1024},
		{5120, 17408}, // real Qwen3.6-27B MLP shape (H hidden, I intermediate)
	}
	for _, c := range cases {
		H, I := c.H, c.I
		gateQ := randomQ4KTensor(I, H, 1)
		upQ := randomQ4KTensor(I, H, 2)
		downQ := randomQ6KTensor(H, I, 3) // Q6_K down: [H, I]
		x := randomVecF(H, 4)

		g := make([]float32, I)
		u := make([]float32, I)
		q4kMatRowsRange(gateQ, x, g, 0, I)
		q4kMatRowsRange(upQ, x, u, 0, I)
		inter := make([]float32, I)
		for j := 0; j < I; j++ {
			inter[j] = silu(g[j]) * u[j]
		}
		ref := kQuantMatRows(downQ, inter) // Q6_K resident GEMV (byte-identical to f32, pinned elsewhere)

		gw := metalgemm.UploadQ4K(gateQ.raw, I, H)
		uw := metalgemm.UploadQ4K(upQ.raw, I, H)
		dw := metalgemm.UploadQ6K(downQ.raw, H, I)
		if gw == nil || uw == nil || dw == nil {
			t.Fatalf("upload returned nil (H=%d I=%d): gw=%v uw=%v dw=%v", H, I, gw != nil, uw != nil, dw != nil)
		}
		got := make([]float32, H)
		if !metalgemm.FusedMLPQ6Down(gw, uw, dw, x, got) {
			t.Fatalf("FusedMLPQ6Down declined (H=%d I=%d) — shape gate(%d,%d) up(%d,%d) down(%d,%d)",
				H, I, gw.Out, gw.In, uw.Out, uw.In, dw.Out, dw.In)
		}
		cos, maxRel := cosineAndMaxRel(ref, got)
		if cos < 0.9999 || maxRel > 5e-3 {
			t.Errorf("Q6K-down fused MLP [H=%d I=%d]: cosine=%.6f maxRel=%.4g (want cos>=0.9999, maxRel<=5e-3)\n  ref[:4]=%v\n  got[:4]=%v",
				H, I, cos, maxRel, ref[:4], got[:4])
		} else {
			t.Logf("Q6K-down fused MLP [H=%d I=%d]: cosine=%.6f maxRel=%.4g OK", H, I, cos, maxRel)
		}
		metalgemm.ResetQ4K()
	}
}

func TestMetalQwen35SharedExpertFusedMatchesCPU(t *testing.T) {
	if !metalgemm.Available() {
		t.Skip("no Metal device available")
	}
	defer metalgemm.ResetQ4K()
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })

	const H, I = 256, 512
	gn := qwen35SharedExpertName(0, "gate_proj.weight")
	un := qwen35SharedExpertName(0, "up_proj.weight")
	dn := qwen35SharedExpertName(0, "down_proj.weight")
	sgn := qwen35SharedExpertName(0, "gate.weight")
	scalarGate := make([]float32, H) // sigmoid(0) = 0.5, so the test is not gate-saturation-vacuous.
	m := &Model{
		Cfg: Config{HiddenSize: H, SharedIntermediateSize: I},
		q4kw: map[string]*q4kTensor{
			gn: randomQ4KTensor(I, H, 31),
			un: randomQ4KTensor(I, H, 32),
		},
		kqw: map[string]*kQuantTensor{
			dn: randomQ6KTensor(H, I, 34),
		},
		q8w: map[string]*q8Tensor{
			sgn: quantizeQ8(scalarGate, 1, H),
		},
	}
	x := randomVecF(H, 35)

	cpu := &Session{M: m}
	ref := qwen35SharedExpert(m, 0, x, sessionQ4KKernel{cpu})

	gpu := &Session{M: m, MetalQ4K: true}
	got := qwen35SharedExpert(m, 0, x, sessionQ4KKernel{gpu})

	cos, maxRel := cosineAndMaxRel(ref, got)
	if cos < 0.9999 || maxRel > 5e-3 {
		t.Fatalf("Qwen shared expert fused path: cosine=%.6f maxRel=%.4g (want cos>=0.9999 maxRel<=5e-3)\n  ref[:4]=%v\n  got[:4]=%v",
			cos, maxRel, ref[:4], got[:4])
	}
	t.Logf("Qwen shared expert fused path matches CPU: cosine=%.6f maxRel=%.4g", cos, maxRel)
}

func buildFusedExpertBatch(tb testing.TB, H, I, n int) ([]*metalgemm.Q4KWeight, []*metalgemm.Q4KWeight, []*metalgemm.Q6KWeight, []float32) {
	gws := make([]*metalgemm.Q4KWeight, n)
	uws := make([]*metalgemm.Q4KWeight, n)
	dws := make([]*metalgemm.Q6KWeight, n)
	for e := 0; e < n; e++ {
		gq := randomQ4KTensor(I, H, int64(10*e+1))
		uq := randomQ4KTensor(I, H, int64(10*e+2))
		dq := randomQ6KTensor(H, I, int64(10*e+3))
		gws[e] = metalgemm.UploadQ4K(gq.raw, I, H)
		uws[e] = metalgemm.UploadQ4K(uq.raw, I, H)
		dws[e] = metalgemm.UploadQ6K(dq.raw, H, I)
		if gws[e] == nil || uws[e] == nil || dws[e] == nil {
			tb.Fatalf("expert %d upload returned nil (H=%d I=%d)", e, H, I)
		}
	}
	return gws, uws, dws, randomVecF(H, 99)
}

func TestMetalFusedMLPQ6DownBatchMatchesSingle(t *testing.T) {
	if !metalgemm.Available() {
		t.Skip("no Metal device available")
	}
	defer metalgemm.ResetQ4K()
	const H, I, n = 1024, 1024, 5
	gws, uws, dws, x := buildFusedExpertBatch(t, H, I, n)

	refs := make([][]float32, n)
	for e := 0; e < n; e++ {
		refs[e] = make([]float32, H)
		if !metalgemm.FusedMLPQ6Down(gws[e], uws[e], dws[e], x, refs[e]) {
			t.Fatalf("single FusedMLPQ6Down declined for expert %d", e)
		}
	}

	ycat := make([]float32, n*H)
	if !metalgemm.FusedMLPQ6DownBatch(gws, uws, dws, x, ycat) {
		t.Fatalf("FusedMLPQ6DownBatch declined (H=%d I=%d n=%d)", H, I, n)
	}
	for e := 0; e < n; e++ {
		row := ycat[e*H : (e+1)*H]
		var maxAbs float64
		for j := 0; j < H; j++ {
			if d := float64(row[j] - refs[e][j]); d > maxAbs || -d > maxAbs {
				if d < 0 {
					d = -d
				}
				maxAbs = d
			}
		}
		if maxAbs != 0 {
			t.Fatalf("expert %d: batched row != single FusedMLPQ6Down, max|Δ|=%g (want 0 — same kernel, offset binding)", e, maxAbs)
		}
	}
	t.Logf("FusedMLPQ6DownBatch == n×FusedMLPQ6Down, max|Δ|=0 over %d experts [H=%d I=%d]", n, H, I)
}

func BenchmarkMetalFusedMLPQ6DownSingle(b *testing.B) {
	if !metalgemm.Available() {
		b.Skip("no Metal device available")
	}
	defer metalgemm.ResetQ4K()
	const H, I, n = 5120, 17408, 8
	gws, uws, dws, x := buildFusedExpertBatch(b, H, I, n)
	ys := make([][]float32, n)
	for e := range ys {
		ys[e] = make([]float32, H)
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		for e := 0; e < n; e++ {
			metalgemm.FusedMLPQ6Down(gws[e], uws[e], dws[e], x, ys[e])
		}
	}
	b.StopTimer()
	if secs := b.Elapsed().Seconds(); secs > 0 {
		b.ReportMetric(secs/float64(b.N)*1e3, "ms/layer")
	}
}

func BenchmarkMetalFusedMLPQ6DownBatch(b *testing.B) {
	if !metalgemm.Available() {
		b.Skip("no Metal device available")
	}
	defer metalgemm.ResetQ4K()
	const H, I, n = 5120, 17408, 8
	gws, uws, dws, x := buildFusedExpertBatch(b, H, I, n)
	ycat := make([]float32, n*H)
	single := make([]float32, H)
	metalgemm.FusedMLPQ6Down(gws[0], uws[0], dws[0], x, single)
	metalgemm.FusedMLPQ6DownBatch(gws, uws, dws, x, ycat)
	for o := 0; o < H; o++ {
		if d := ycat[o] - single[o]; d > 1e-3 || d < -1e-3 {
			b.Fatalf("batch row0[%d]=%g != single %g (offset binding wrong)", o, ycat[o], single[o])
		}
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		metalgemm.FusedMLPQ6DownBatch(gws, uws, dws, x, ycat)
	}
	b.StopTimer()
	if secs := b.Elapsed().Seconds(); secs > 0 {
		b.ReportMetric(secs/float64(b.N)*1e3, "ms/layer")
	}
}

func BenchmarkMetalSessionFusedMLPQ6Down(b *testing.B) {
	if !metalgemm.Available() {
		b.Skip("no Metal device available")
	}
	defer metalgemm.ResetQ4K()
	const H, I = 5120, 17408
	gn := layerName(0, "mlp.gate_proj.weight")
	un := layerName(0, "mlp.up_proj.weight")
	dn := layerName(0, "mlp.down_proj.weight")
	m := &Model{
		Cfg: Config{HiddenSize: H, IntermediateSize: I},
		q4kw: map[string]*q4kTensor{
			gn: randomQ4KTensor(I, H, 41),
			un: randomQ4KTensor(I, H, 42),
		},
		kqw: map[string]*kQuantTensor{
			dn: randomQ6KTensor(H, I, 43),
		},
		q8w: map[string]*q8Tensor{},
	}
	s := &Session{M: m, MetalQ4K: true}
	x := randomVecF(H, 44)
	if out := s.q4kFusedMLP(gn, un, dn, x); out == nil || len(out) != H {
		b.Fatalf("q4kFusedMLP declined or returned len %d, want %d", len(out), H)
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if out := s.q4kFusedMLP(gn, un, dn, x); out == nil || len(out) != H {
			b.Fatalf("q4kFusedMLP declined during benchmark")
		}
	}
	b.StopTimer()
	if secs := b.Elapsed().Seconds(); secs > 0 {
		b.ReportMetric(secs/float64(b.N)*1e3, "ms/mlp")
	}
}

func BenchmarkMetalMixedDenseMLPComponents(b *testing.B) {
	if !metalgemm.Available() {
		b.Skip("no Metal device available")
	}
	defer metalgemm.ResetQ4K()
	const H, I = 5120, 17408
	gate := metalgemm.UploadQ4K(randomQ4KTensor(I, H, 51).raw, I, H)
	up := metalgemm.UploadQ4K(randomQ4KTensor(I, H, 52).raw, I, H)
	down := metalgemm.UploadQ6K(randomQ6KTensor(H, I, 53).raw, H, I)
	if gate == nil || up == nil || down == nil {
		b.Fatal("upload returned nil")
	}
	x := randomVecF(H, 54)
	g, u, inter := make([]float32, I), make([]float32, I), make([]float32, I)
	y := make([]float32, H)
	rowQ4Bytes := func(out, in int) float64 { return float64(out) * float64(in) / 256.0 * 144.0 }
	rowQ6Bytes := func(out, in int) float64 { return float64(out) * float64(in) / 256.0 * 210.0 }
	gateUpBytes := 2 * rowQ4Bytes(I, H)
	downBytes := rowQ6Bytes(H, I)
	mlpBytes := gateUpBytes + downBytes

	gate.GEMV(x, g)
	up.GEMV(x, u)
	for j := 0; j < I; j++ {
		inter[j] = silu(g[j]) * u[j]
	}
	ySep := make([]float32, H)
	down.GEMV(inter, ySep)
	if !metalgemm.FusedMLPQ6Down(gate, up, down, x, y) {
		b.Fatal("FusedMLPQ6Down declined")
	}
	cos, maxRel := cosineAndMaxRel(ySep, y)
	if cos < 0.9999 || maxRel > 5e-3 {
		b.Fatalf("FusedMLPQ6Down separate check: cosine=%.6f maxRel=%.4g (want cos>=0.9999 maxRel<=5e-3)", cos, maxRel)
	}

	b.Run("fused_mixed", func(b *testing.B) {
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			metalgemm.FusedMLPQ6Down(gate, up, down, x, y)
		}
		b.StopTimer()
		if s := b.Elapsed().Seconds(); s > 0 {
			b.ReportMetric(mlpBytes*float64(b.N)/s/1e9, "GB/s")
			b.ReportMetric(s/float64(b.N)*1e3, "ms/mlp")
		}
	})
	b.Run("q4_gate_up_separate", func(b *testing.B) {
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			gate.GEMV(x, g)
			up.GEMV(x, u)
		}
		b.StopTimer()
		if s := b.Elapsed().Seconds(); s > 0 {
			b.ReportMetric(gateUpBytes*float64(b.N)/s/1e9, "GB/s")
			b.ReportMetric(s/float64(b.N)*1e3, "ms/gateup")
		}
	})
	b.Run("q6_down", func(b *testing.B) {
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			down.GEMV(inter, y)
		}
		b.StopTimer()
		if s := b.Elapsed().Seconds(); s > 0 {
			b.ReportMetric(downBytes*float64(b.N)/s/1e9, "GB/s")
			b.ReportMetric(s/float64(b.N)*1e3, "ms/down")
		}
	})
	b.Run("separate_host_swiglu", func(b *testing.B) {
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			gate.GEMV(x, g)
			up.GEMV(x, u)
			for j := 0; j < I; j++ {
				inter[j] = silu(g[j]) * u[j]
			}
			down.GEMV(inter, y)
		}
		b.StopTimer()
		if s := b.Elapsed().Seconds(); s > 0 {
			b.ReportMetric(mlpBytes*float64(b.N)/s/1e9, "GB/s")
			b.ReportMetric(s/float64(b.N)*1e3, "ms/mlp")
		}
	})
}
