//go:build arm64 && !(fakaccel && darwin && cgo)

package model

import (
	"fmt"
	"math"
	"path/filepath"
	"testing"
)

func TestQdot8Unroll4Sane(t *testing.T) {
	if !detectDotProd() {
		t.Skip("no FEAT_DotProd")
	}
	for _, in := range []int{32, 64, 576, 1536, 8960} {
		w := mkVec(in, uint64(in*131+7))
		x := mkVec(in, uint64(in*977+3))
		qt := quantizeQ8(w, 1, in)
		qv := quantizeVecQ8(x)
		got := qdot8unroll4NEON(&qt.q[0], &qv.q[0], &qt.d[0], &qv.d[0], qt.nblk)
		want := qdot8scalar(qt.q, qt.d, qv, qt.nblk)
		if math.Abs(float64(got-want)) > 1e-2*(1+math.Abs(float64(want))) {
			t.Fatalf("in=%d: unroll=%v scalar=%v (too far)", in, got, want)
		}
	}
}

func TestQdot8Unroll4Qwen25OracleArgmaxAndCosine(t *testing.T) {
	if !detectDotProd() {
		t.Skip("FEAT_DotProd (asimddp) not available; qdot8unroll4NEON is inactive")
	}
	if qkernelTier != tierNEON {
		t.Skipf("qkernel tier %d does not select the default qdot8unroll4NEON path", qkernelTier)
	}

	const minCosine = 0.99
	m, doc := loadFixtureDir(t, qwen25OracleDir, true)
	m.Quantize()
	resolved, _ := resolveOracleDir(qwen25OracleDir)
	total, matched := 0, 0
	worstCos := 1.0
	for _, p := range doc.Prompts {
		s := m.NewSession()
		s.Quant = true
		logits := s.Prefill(p.Ids[:1])
		var last []float32
		for pos, want := range p.ArgmaxPos {
			got := argmax(logits)
			if got == want {
				matched++
			} else {
				t.Errorf("prompt %d pos %d Q8 argmax=%d, HF oracle=%d", p.Index, pos, got, want)
			}
			total++
			last = logits
			if pos+1 < len(p.Ids) {
				logits = s.Step(p.Ids[pos+1])
			}
		}
		allRef := readF32(t, filepath.Join(resolved, "oracle", itoa(p.Index)+".logits.f32"))
		seq, vocab := len(p.Ids), m.Cfg.VocabSize
		ref := allRef[(seq-1)*vocab : seq*vocab]
		cs := cosine(last, ref)
		if cs < worstCos {
			worstCos = cs
		}
		t.Logf("prompt %d qdot8unroll4NEON Q8-vs-HF last-logit cosine=%.6f argmax=%d",
			p.Index, cs, p.ArgmaxPos[seq-1])
		if cs < minCosine {
			t.Errorf("prompt %d Q8-vs-HF last-logit cosine %.6f < %.4f", p.Index, cs, minCosine)
		}
	}
	if matched != total {
		t.Fatalf("qdot8unroll4NEON Q8 argmax vs HF oracle matched %d/%d positions", matched, total)
	}
	t.Logf("qdot8unroll4NEON Q8 oracle gate: argmax-exact %d/%d, worst last-logit cosine %.6f (floor %.4f)",
		matched, total, worstCos, minCosine)
}

func BenchmarkDotKernelSingleCore(b *testing.B) {
	shapes := []struct{ in, out int }{{1536, 1536}, {8960, 1536}, {1536, 8960}}
	for _, s := range shapes {
		w := mkVec(s.out*s.in, uint64(s.out*s.in*131+7))
		qt := quantizeQ8(w, s.out, s.in)
		x := mkVec(s.in, uint64(s.in*977+3))
		qv := quantizeVecQ8(x)
		nblk := qt.nblk
		run := func(b *testing.B, unroll bool) {
			var sink float32
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				for o := 0; o < s.out; o++ {
					if unroll {
						sink += qdot8unroll4NEON(&qt.q[o*s.in], &qv.q[0], &qt.d[o*nblk], &qv.d[0], nblk)
					} else {
						sink += qdot8asm(&qt.q[o*s.in], &qv.q[0], &qt.d[o*nblk], &qv.d[0], nblk)
					}
				}
			}
			b.StopTimer()
			if sink == 0 {
				b.Fatal("zero")
			}
			b.ReportMetric(float64(s.out)*float64(s.in)/(float64(b.Elapsed().Nanoseconds())/float64(b.N)), "MAC/ns")
		}
		b.Run(fmt.Sprintf("%dx%d/asm", s.out, s.in), func(b *testing.B) { run(b, false) })
		b.Run(fmt.Sprintf("%dx%d/unroll4", s.out, s.in), func(b *testing.B) { run(b, true) })
	}
}

func TestQGemm8Row4Sane(t *testing.T) {
	if !detectDotProd() {
		t.Skip("no FEAT_DotProd")
	}
	for _, in := range []int{32, 64, 576, 1536, 8960} {
		w := mkVec(in, uint64(in*131+7))
		qt := quantizeQ8(w, 1, in)
		X := mkVec(4*in, uint64(in*977+3))
		qp := quantizeBatchPanel(X, 4, in)
		var y [4]float32
		qgemm8row4NEON(&qt.q[0], &qp.q[0], &qt.d[0], &qp.d[0], in, qt.nblk, 1, &y[0])
		for j := 0; j < 4; j++ {
			want := qgemm8cell(qt.q, qt.d, qp.q[j*in:j*in+in], qp.d[j*qt.nblk:j*qt.nblk+qt.nblk], qt.nblk, 4)
			if math.Float32bits(y[j]) != math.Float32bits(want) {
				t.Fatalf("in=%d j=%d: row4 %08x != cell %08x", in, j, math.Float32bits(y[j]), math.Float32bits(want))
			}
		}
	}
}

func BenchmarkGemmKernelSingleCore(b *testing.B) {
	for _, s := range []struct{ out, in, P int }{{512, 1536, 64}, {512, 8960, 64}} {
		w := mkVec(s.out*s.in, uint64(s.out*s.in*131+7))
		qt := quantizeQ8(w, s.out, s.in)
		X := mkVec(s.P*s.in, uint64(s.P*s.in*977+3))
		qp := quantizeBatchPanel(X, s.P, s.in)
		Y := make([]float32, s.P*s.out)
		nblk := qt.nblk
		run := func(b *testing.B, row4 bool) {
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				for o := 0; o < s.out; o++ {
					if row4 {
						for t := 0; t+4 <= s.P; t += 4 {
							qgemm8row4NEON(&qt.q[o*s.in], &qp.q[t*s.in], &qt.d[o*nblk], &qp.d[t*nblk], s.in, nblk, s.out, &Y[t*s.out+o])
						}
					} else {
						for t := 0; t < s.P; t++ {
							Y[t*s.out+o] = qdot8unroll4NEON(&qt.q[o*s.in], &qp.q[t*s.in], &qt.d[o*nblk], &qp.d[t*nblk], nblk)
						}
					}
				}
			}
			b.StopTimer()
			b.ReportMetric(float64(s.out)*float64(s.in)*float64(s.P)/(float64(b.Elapsed().Nanoseconds())/float64(b.N)), "MAC/ns")
		}
		b.Run(fmt.Sprintf("%dx%d_P%d/percell", s.out, s.in, s.P), func(b *testing.B) { run(b, false) })
		b.Run(fmt.Sprintf("%dx%d_P%d/row4", s.out, s.in, s.P), func(b *testing.B) { run(b, true) })
	}
}

func TestQGemm8Tile2x4Sane(t *testing.T) {
	if !detectDotProd() {
		t.Skip("no FEAT_DotProd")
	}
	for _, in := range []int{32, 64, 576, 1536, 8960} {
		w := mkVec(2*in, uint64(in*131+7))
		qt := quantizeQ8(w, 2, in)
		X := mkVec(4*in, uint64(in*977+3))
		qp := quantizeBatchPanel(X, 4, in)
		const out = 2
		var Y [8]float32 // [P=4, out=2]
		qgemm8tile2x4NEON(&qt.q[0], &qp.q[0], &qt.d[0], &qp.d[0], in, qt.nblk, out, &Y[0])
		for i := 0; i < 2; i++ {
			for j := 0; j < 4; j++ {
				want := qgemm8cell(qt.q[i*in:i*in+in], qt.d[i*qt.nblk:i*qt.nblk+qt.nblk],
					qp.q[j*in:j*in+in], qp.d[j*qt.nblk:j*qt.nblk+qt.nblk], qt.nblk, 4)
				if math.Float32bits(Y[j*out+i]) != math.Float32bits(want) {
					t.Fatalf("in=%d (%d,%d): %08x != %08x", in, i, j, math.Float32bits(Y[j*out+i]), math.Float32bits(want))
				}
			}
		}
	}
}

func BenchmarkGemmTile2x4SingleCore(b *testing.B) {
	const out, in, P = 512, 1536, 64
	w := mkVec(out*in, uint64(out*in*131+7))
	qt := quantizeQ8(w, out, in)
	X := mkVec(P*in, uint64(P*in*977+3))
	qp := quantizeBatchPanel(X, P, in)
	Y := make([]float32, P*out)
	nblk := qt.nblk
	b.Run("row4", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			for o := 0; o < out; o++ {
				for t := 0; t+4 <= P; t += 4 {
					qgemm8row4NEON(&qt.q[o*in], &qp.q[t*in], &qt.d[o*nblk], &qp.d[t*nblk], in, nblk, out, &Y[t*out+o])
				}
			}
		}
		b.ReportMetric(float64(out)*float64(in)*float64(P)/(float64(b.Elapsed().Nanoseconds())/float64(b.N)), "MAC/ns")
	})
	b.Run("tile2x4", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			for o := 0; o+2 <= out; o += 2 {
				for t := 0; t+4 <= P; t += 4 {
					qgemm8tile2x4NEON(&qt.q[o*in], &qp.q[t*in], &qt.d[o*nblk], &qp.d[t*nblk], in, nblk, out, &Y[t*out+o])
				}
			}
		}
		b.ReportMetric(float64(out)*float64(in)*float64(P)/(float64(b.Elapsed().Nanoseconds())/float64(b.N)), "MAC/ns")
	})
}
