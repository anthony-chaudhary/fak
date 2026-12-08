package compute

import (
	"math"
	"testing"
)

func TestTrainBackendCapabilityAndMatMulTranspose(t *testing.T) {
	be := &cpuBackend{}
	tb, ok := AsTrainBackend(be)
	if !ok {
		t.Fatalf("expected *cpuBackend to implement TrainBackend")
	}
	if _, ok := AsTrainBackend(nil); ok {
		t.Fatalf("expected AsTrainBackend(nil) to return false")
	}

	t.Run("MatMulTransposeA", func(t *testing.T) {
		a := NewF32(be, []int{2, 3}, []float32{
			1, 2, 3,
			4, 5, 6,
		})
		b := NewF32(be, []int{2, 2}, []float32{
			7, 8,
			9, 10,
		})
		c := tb.MatMulTransposeA(a, b, 3, 2, 2)
		got := be.Read(c)
		want := []float32{
			43, 48,
			59, 66,
			75, 84,
		}
		if len(got) != len(want) {
			t.Fatalf("len=%d, want %d", len(got), len(want))
		}
		for i := range want {
			if math.Abs(float64(got[i]-want[i])) > 1e-5 {
				t.Fatalf("idx %d: got %v, want %v", i, got[i], want[i])
			}
		}
	})

	t.Run("MatMulTransposeB", func(t *testing.T) {
		a := NewF32(be, []int{2, 3}, []float32{
			1, 2, 3,
			4, 5, 6,
		})
		b := NewF32(be, []int{2, 3}, []float32{
			7, 8, 9,
			10, 11, 12,
		})
		c := tb.MatMulTransposeB(a, b, 2, 3, 2)
		got := be.Read(c)
		want := []float32{
			50, 68,
			122, 167,
		}
		if len(got) != len(want) {
			t.Fatalf("len=%d, want %d", len(got), len(want))
		}
		for i := range want {
			if math.Abs(float64(got[i]-want[i])) > 1e-5 {
				t.Fatalf("idx %d: got %v, want %v", i, got[i], want[i])
			}
		}
	})
}

func checkFiniteDiff(t *testing.T, name string, xData []float32, analytic []float32, evalLoss func([]float32) float64, eps, tol float64) {
	t.Helper()
	if len(xData) != len(analytic) {
		t.Fatalf("%s: len mismatch %d vs %d", name, len(xData), len(analytic))
	}
	buf := append([]float32(nil), xData...)
	for i := range buf {
		orig := buf[i]
		buf[i] = float32(float64(orig) + eps)
		lp := evalLoss(buf)
		buf[i] = float32(float64(orig) - eps)
		lm := evalLoss(buf)
		buf[i] = orig
		num := (lp - lm) / (2.0 * eps)
		diff := math.Abs(num - float64(analytic[i]))
		if diff > tol {
			t.Errorf("%s[%d]: analytic=%v numeric=%v diff=%v > tol=%v", name, i, analytic[i], num, diff, tol)
		}
	}
}

func dotF32F64(a, b []float32) float64 {
	var s float64
	for i := range a {
		s += float64(a[i]) * float64(b[i])
	}
	return s
}

func TestRMSNormBackwardFiniteDiff(t *testing.T) {
	be := &cpuBackend{}
	tb, _ := AsTrainBackend(be)
	const eps = 1e-3
	const tol = 5e-3
	const normEps = float32(1e-5)

	xData := []float32{
		0.5, -1.2, 0.8, 1.4,
		-0.3, 0.9, -1.5, 0.2,
	}
	wData := []float32{1.1, 0.7, -0.5, 1.3}
	dyData := []float32{
		0.4, -0.6, 1.2, -0.3,
		0.9, 0.1, -0.8, 0.5,
	}

	x := NewF32(be, []int{2, 4}, xData)
	w := NewF32(be, []int{4}, wData)
	dy := NewF32(be, []int{2, 4}, dyData)
	dx, dw := tb.RMSNormBackward(dy, x, w, normEps)

	t.Run("dx", func(t *testing.T) {
		checkFiniteDiff(t, "dx", xData, be.Read(dx), func(cur []float32) float64 {
			y := be.RMSNorm(NewF32(be, []int{2, 4}, cur), w, normEps)
			return dotF32F64(be.Read(y), dyData)
		}, eps, tol)
	})

	t.Run("dweight", func(t *testing.T) {
		checkFiniteDiff(t, "dweight", wData, be.Read(dw), func(cur []float32) float64 {
			y := be.RMSNorm(x, NewF32(be, []int{4}, cur), normEps)
			return dotF32F64(be.Read(y), dyData)
		}, eps, tol)
	})
}

func TestRoPEBackwardFiniteDiff(t *testing.T) {
	be := &cpuBackend{}
	tb, _ := AsTrainBackend(be)
	const eps = 1e-3
	const tol = 5e-3

	nHeads, headDim, pos := 2, 4, 3
	theta := 10000.0
	xData := []float32{0.3, -0.7, 1.1, -0.2, 0.8, 0.4, -1.3, 0.6}
	dyData := []float32{-0.5, 0.9, 0.2, -1.1, 0.7, -0.4, 0.3, 1.2}

	dx := tb.RoPEBackward(NewF32(be, []int{nHeads, headDim}, dyData), pos, nHeads, headDim, theta)
	t.Run("dx", func(t *testing.T) {
		checkFiniteDiff(t, "dx", xData, be.Read(dx), func(cur []float32) float64 {
			y := be.RoPE(NewF32(be, []int{nHeads, headDim}, cur), pos, nHeads, headDim, theta)
			return dotF32F64(be.Read(y), dyData)
		}, eps, tol)
	})
}

func TestSwiGLUBackwardFiniteDiff(t *testing.T) {
	be := &cpuBackend{}
	tb, _ := AsTrainBackend(be)
	const eps = 1e-3
	const tol = 5e-3

	gateData := []float32{-1.5, -0.2, 0.0, 0.7, 1.8, -0.9}
	upData := []float32{0.4, -1.1, 0.8, 1.3, -0.5, 0.2}
	dyData := []float32{0.9, -0.3, 1.2, -0.7, 0.5, 1.1}

	gate := NewF32(be, []int{2, 3}, gateData)
	up := NewF32(be, []int{2, 3}, upData)
	dy := NewF32(be, []int{2, 3}, dyData)
	dgate, dup := tb.SwiGLUBackward(dy, gate, up)

	t.Run("dgate", func(t *testing.T) {
		checkFiniteDiff(t, "dgate", gateData, be.Read(dgate), func(cur []float32) float64 {
			y := be.SwiGLU(NewF32(be, []int{2, 3}, cur), up)
			return dotF32F64(be.Read(y), dyData)
		}, eps, tol)
	})

	t.Run("dup", func(t *testing.T) {
		checkFiniteDiff(t, "dup", upData, be.Read(dup), func(cur []float32) float64 {
			y := be.SwiGLU(gate, NewF32(be, []int{2, 3}, cur))
			return dotF32F64(be.Read(y), dyData)
		}, eps, tol)
	})
}

func forwardAttentionWithLSE(seqQ, seqKV, nH, nKV, hd int, causal bool, scale float32, qData, kData, vData []float32) (outData, lseData []float32) {
	grp := nH / nKV
	dimQ := nH * hd
	dimKV := nKV * hd
	outData = make([]float32, seqQ*dimQ)
	lseData = make([]float32, seqQ*nH)
	kvOffset := seqKV - seqQ

	for h := 0; h < nH; h++ {
		kvh := h / grp
		for i := 0; i < seqQ; i++ {
			kvLimit := seqKV - 1
			if causal {
				kvLimit = kvOffset + i
				if kvLimit >= seqKV {
					kvLimit = seqKV - 1
				}
			}
			scores := make([]float64, kvLimit+1)
			maxS := math.Inf(-1)
			for j := 0; j <= kvLimit; j++ {
				var s float64
				for d := 0; d < hd; d++ {
					s += float64(qData[i*dimQ+h*hd+d]) * float64(kData[j*dimKV+kvh*hd+d])
				}
				s *= float64(scale)
				scores[j] = s
				if s > maxS {
					maxS = s
				}
			}
			var sumExp float64
			for j := 0; j <= kvLimit; j++ {
				sumExp += math.Exp(scores[j] - maxS)
			}
			lse := maxS + math.Log(sumExp)
			lseData[i*nH+h] = float32(lse)
			for j := 0; j <= kvLimit; j++ {
				p := math.Exp(scores[j] - lse)
				for d := 0; d < hd; d++ {
					outData[i*dimQ+h*hd+d] += float32(p * float64(vData[j*dimKV+kvh*hd+d]))
				}
			}
		}
	}
	return outData, lseData
}

func TestAttentionBackwardFiniteDiff(t *testing.T) {
	be := &cpuBackend{}
	tb, _ := AsTrainBackend(be)
	const eps = 1e-3
	const tol = 5e-3

	seqQ, seqKV := 3, 3
	nH, nKV, hd := 2, 1, 4
	grp := nH / nKV
	scale := float32(1.0 / math.Sqrt(float64(hd)))

	qData := []float32{
		0.2, -0.4, 0.7, 0.1, -0.3, 0.8, 0.2, -0.5,
		0.6, 0.1, -0.8, 0.3, 0.4, -0.2, 0.9, 0.1,
		-0.5, 0.7, 0.3, -0.2, 0.1, 0.6, -0.4, 0.8,
	}
	kData := []float32{
		0.4, 0.2, -0.5, 0.3,
		-0.6, 0.7, 0.1, -0.2,
		0.3, -0.4, 0.8, 0.5,
	}
	vData := []float32{
		0.5, -0.3, 0.2, 0.7,
		-0.1, 0.6, -0.4, 0.8,
		0.9, 0.2, -0.7, 0.1,
	}
	dOutData := []float32{
		0.3, -0.5, 0.8, 0.2, -0.4, 0.6, -0.1, 0.7,
		-0.2, 0.9, 0.1, -0.6, 0.5, -0.3, 0.4, 0.2,
		0.7, -0.1, -0.3, 0.5, 0.2, 0.8, -0.6, 0.4,
	}

	for _, causal := range []bool{true, false} {
		mode := "noncausal"
		if causal {
			mode = "causal"
		}
		t.Run(mode, func(t *testing.T) {
			outData, lseData := forwardAttentionWithLSE(seqQ, seqKV, nH, nKV, hd, causal, scale, qData, kData, vData)
			dq, dk, dv := tb.AttentionBackward(
				NewF32(be, []int{seqQ, nH * hd}, dOutData),
				NewF32(be, []int{seqQ, nH * hd}, qData),
				NewF32(be, []int{seqKV, nKV * hd}, kData),
				NewF32(be, []int{seqKV, nKV * hd}, vData),
				NewF32(be, []int{seqQ, nH * hd}, outData),
				NewF32(be, []int{seqQ, nH}, lseData),
				causal, grp, scale,
			)

			t.Run("dq", func(t *testing.T) {
				checkFiniteDiff(t, "dq", qData, be.Read(dq), func(cur []float32) float64 {
					o, _ := forwardAttentionWithLSE(seqQ, seqKV, nH, nKV, hd, causal, scale, cur, kData, vData)
					return dotF32F64(o, dOutData)
				}, eps, tol)
			})

			t.Run("dk", func(t *testing.T) {
				checkFiniteDiff(t, "dk", kData, be.Read(dk), func(cur []float32) float64 {
					o, _ := forwardAttentionWithLSE(seqQ, seqKV, nH, nKV, hd, causal, scale, qData, cur, vData)
					return dotF32F64(o, dOutData)
				}, eps, tol)
			})

			t.Run("dv", func(t *testing.T) {
				checkFiniteDiff(t, "dv", vData, be.Read(dv), func(cur []float32) float64 {
					o, _ := forwardAttentionWithLSE(seqQ, seqKV, nH, nKV, hd, causal, scale, qData, kData, cur)
					return dotF32F64(o, dOutData)
				}, eps, tol)
			})
		})
	}
}

func TestChunkedCrossEntropyBackwardFiniteDiff(t *testing.T) {
	be := &cpuBackend{}
	tb, _ := AsTrainBackend(be)
	const eps = 1e-3
	const tol = 5e-3

	nTok, H, V := 4, 3, 5
	hData := []float32{
		0.4, -0.5, 0.8,
		-0.2, 0.7, -0.3,
		0.9, 0.1, -0.6,
		-0.7, 0.3, 0.5,
	}
	wData := []float32{
		0.2, -0.4, 0.6,
		-0.3, 0.8, -0.1,
		0.5, 0.2, -0.7,
		-0.6, -0.1, 0.4,
		0.1, 0.5, 0.3,
	}
	targets := []int{2, -100, 0, 4}
	cfg := ChunkedCEConfig{ChunkSize: 2, IgnoreIndex: -100}

	hidden := NewF32(be, []int{nTok, H}, hData)
	lmHead := NewF32(be, []int{V, H}, wData)
	loss, dHidden, dLMHead := tb.ChunkedCrossEntropyBackward(hidden, lmHead, targets, cfg)
	if loss <= 0 {
		t.Fatalf("expected positive cross-entropy loss, got %v", loss)
	}

	t.Run("dHidden", func(t *testing.T) {
		checkFiniteDiff(t, "dHidden", hData, be.Read(dHidden), func(cur []float32) float64 {
			l, _, _ := tb.ChunkedCrossEntropyBackward(NewF32(be, []int{nTok, H}, cur), lmHead, targets, cfg)
			return float64(l)
		}, eps, tol)
	})

	t.Run("dLMHead", func(t *testing.T) {
		checkFiniteDiff(t, "dLMHead", wData, be.Read(dLMHead), func(cur []float32) float64 {
			l, _, _ := tb.ChunkedCrossEntropyBackward(hidden, NewF32(be, []int{V, H}, cur), targets, cfg)
			return float64(l)
		}, eps, tol)
	})
}

func TestAdamWStepConvergenceAndWeightDecay(t *testing.T) {
	be := &cpuBackend{}
	tb, _ := AsTrainBackend(be)

	t.Run("QuadraticConvergenceWithGradClip", func(t *testing.T) {
		p := NewF32(be, []int{3}, []float32{3.0, -4.0, 2.5})
		m := NewF32(be, []int{3}, make([]float32, 3))
		v := NewF32(be, []int{3}, make([]float32, 3))

		initialLoss := func() float64 {
			pf := be.Read(p)
			return float64(pf[0]*pf[0] + pf[1]*pf[1] + pf[2]*pf[2])
		}
		startLoss := initialLoss()

		for step := 1; step <= 200; step++ {
			pf := be.Read(p)
			grad := NewF32(be, []int{3}, []float32{2 * pf[0], 2 * pf[1], 2 * pf[2]})
			tb.AdamWStep(p, grad, m, v, AdamWConfig{
				LR:          0.05,
				Beta1:       0.9,
				Beta2:       0.999,
				Eps:         1e-8,
				WeightDecay: 0.0,
				GradClip:    1.0,
				Step:        step,
			})
		}

		endLoss := initialLoss()
		if endLoss >= 1e-4 || endLoss >= startLoss {
			t.Fatalf("expected convergence near 0, start=%v end=%v", startLoss, endLoss)
		}
	})

	t.Run("DecoupledWeightDecay", func(t *testing.T) {
		p := NewF32(be, []int{2}, []float32{10.0, -10.0})
		g := NewF32(be, []int{2}, []float32{0.0, 0.0})
		m := NewF32(be, []int{2}, []float32{0.0, 0.0})
		v := NewF32(be, []int{2}, []float32{0.0, 0.0})

		tb.AdamWStep(p, g, m, v, AdamWConfig{
			LR:          0.1,
			Beta1:       0.9,
			Beta2:       0.999,
			Eps:         1e-8,
			WeightDecay: 0.05,
			GradClip:    0.0,
			Step:        1,
		})

		got := be.Read(p)
		want0 := float32(10.0 * (1.0 - 0.1*0.05))
		want1 := float32(-10.0 * (1.0 - 0.1*0.05))
		if math.Abs(float64(got[0]-want0)) > 1e-5 || math.Abs(float64(got[1]-want1)) > 1e-5 {
			t.Fatalf("weight decay mismatch: got=%v want=[%v %v]", got, want0, want1)
		}
	})
}
