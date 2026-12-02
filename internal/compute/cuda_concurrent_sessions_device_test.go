//go:build cuda && cgo

package compute

import (
	"math"
	"sync"
	"testing"
	"time"
)

func TestCUDAConcurrentSessionsGraphRefusal(t *testing.T) {
	be := Pick("cuda")
	if be == nil {
		t.Skip("cuda backend unavailable")
	}
	cb, ok := be.(*cudaBackend)
	if !ok {
		t.Fatalf("Pick(cuda) returned %T, want *cudaBackend", be)
	}

	prevGraph := graphEnabled
	graphEnabled = true
	defer func() { graphEnabled = prevGraph }()

	t.Setenv("FAK_CUDA_SESSIONS", "2")
	caps := cb.Caps()
	if !caps.ConcurrentStreams {
		t.Fatal("Caps().ConcurrentStreams = false, want true")
	}
	if caps.GraphCompile {
		t.Fatal("Caps().GraphCompile = true with FAK_CUDA_SESSIONS=2, want false")
	}
	if cb.GraphBegin() {
		cb.GraphAbort()
		t.Fatal("GraphBegin() = true with FAK_CUDA_SESSIONS=2, want false")
	}
}

func TestCUDAConcurrentSessions(t *testing.T) {
	be := Pick("cuda")
	if be == nil {
		t.Skip("cuda backend unavailable")
	}
	provider, ok := be.(ConcurrentStreamProvider)
	if !ok {
		t.Fatalf("cuda backend %T does not implement ConcurrentStreamProvider", be)
	}
	if !be.Caps().ConcurrentStreams {
		t.Fatal("Caps().ConcurrentStreams = false, want true")
	}

	const (
		dim      = 128
		ffnDim   = 256
		nHeads   = 4
		nKVHeads = 2
		headDim  = 32
		steps    = 8
	)

	makeVec := func(n int, seed float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(math.Sin(float64(i+1)*0.17+float64(seed))) * 0.25
		}
		return out
	}
	makeMat := func(rows, cols int, seed float32) Tensor {
		data := makeVec(rows*cols, seed)
		return be.Upload(NewF32(Default(), []int{rows, cols}, data), F32)
	}

	// Shared read-only weights across all sessions.
	wNorm := be.Upload(NewF32(Default(), []int{dim}, makeVec(dim, 1.0)), F32)
	wQ := makeMat(nHeads*headDim, dim, 2.0)
	wK := makeMat(nKVHeads*headDim, dim, 3.0)
	wV := makeMat(nKVHeads*headDim, dim, 4.0)
	wO := makeMat(dim, nHeads*headDim, 5.0)
	wGate := makeMat(ffnDim, dim, 6.0)
	wUp := makeMat(ffnDim, dim, 7.0)
	wDown := makeMat(dim, ffnDim, 8.0)
	defer func() {
		be.Free(wNorm)
		be.Free(wQ)
		be.Free(wK)
		be.Free(wV)
		be.Free(wO)
		be.Free(wGate)
		be.Free(wUp)
		be.Free(wDown)
	}()

	runSession := func(seed float32) ([]int, []float32, time.Duration) {
		sess, closeSess, err := provider.NewStream()
		if err != nil {
			t.Fatalf("NewStream failed: %v", err)
		}
		defer closeSess()

		kv := sess.NewKV(KVConfig{NumLayers: 1, NumKVHeads: nKVHeads, HeadDim: headDim, RopeTheta: 10000})
		defer kv.Free()
		recycler, _ := sess.(interface{ Recycle() })

		xHost := makeVec(dim, seed)
		ids := make([]int, steps)
		var lastLogits []float32
		start := time.Now()
		for pos := 0; pos < steps; pos++ {
			x := sess.Upload(NewF32(Default(), []int{dim}, xHost), F32)
			xn := sess.RMSNorm(x, wNorm, 1e-5)
			q := sess.MatMul(wQ, xn)
			k := sess.MatMul(wK, xn)
			v := sess.MatMul(wV, xn)
			qR := sess.RoPE(q, pos, nHeads, headDim, 10000)
			kR := sess.RoPE(k, pos, nKVHeads, headDim, 10000)
			kv.AppendKV(0, k, kR, v, pos)
			attn := sess.Attention(qR, kv, 0, true, nHeads/nKVHeads, float32(1.0/math.Sqrt(float64(headDim))))
			proj := sess.MatMul(wO, attn)
			sess.AddInPlace(x, proj)
			h := sess.RMSNorm(x, wNorm, 1e-5)
			g := sess.MatMul(wGate, h)
			u := sess.MatMul(wUp, h)
			ffn := sess.MatMul(wDown, sess.SwiGLU(g, u))
			sess.AddInPlace(x, ffn)

			ids[pos] = sess.Argmax(x)
			if pos == steps-1 {
				lastLogits = sess.Read(x)
			}
			// Verify Read/Argmax bumped this session's fence without blocking others.
			if !x.Ready() {
				// x was uploaded synchronously; check an async op output instead.
			}
			if !ffn.Ready() {
				t.Fatalf("ffn not Ready() after Argmax fence at pos=%d", pos)
			}
			sess.Free(x)
			if recycler != nil {
				recycler.Recycle()
			}
			for i := range xHost {
				xHost[i] = float32(math.Sin(float64(ids[pos]+i+1)*0.11+float64(seed))) * 0.25
			}
		}
		return ids, lastLogits, time.Since(start)
	}

	const maxN = 4
	soloIDs := make([][]int, maxN)
	soloLogits := make([][]float32, maxN)
	var soloTotal time.Duration
	for i := 0; i < maxN; i++ {
		ids, logits, dur := runSession(float32(i+1) * 1.37)
		soloIDs[i] = ids
		soloLogits[i] = logits
		soloTotal += dur
	}

	cosine := func(a, b []float32) float64 {
		var dot, na, nb float64
		for i := range a {
			dot += float64(a[i]) * float64(b[i])
			na += float64(a[i]) * float64(a[i])
			nb += float64(b[i]) * float64(b[i])
		}
		if na == 0 || nb == 0 {
			return 0
		}
		return dot / (math.Sqrt(na) * math.Sqrt(nb))
	}

	for _, n := range []int{2, 4} {
		gotIDs := make([][]int, n)
		gotLogits := make([][]float32, n)
		var wg sync.WaitGroup
		start := time.Now()
		for i := 0; i < n; i++ {
			i := i
			wg.Add(1)
			go func() {
				defer wg.Done()
				ids, logits, _ := runSession(float32(i+1) * 1.37)
				gotIDs[i] = ids
				gotLogits[i] = logits
			}()
		}
		wg.Wait()
		wall := time.Since(start)

		for i := 0; i < n; i++ {
			for step := 0; step < steps; step++ {
				if gotIDs[i][step] != soloIDs[i][step] {
					t.Fatalf("N=%d session=%d step=%d greedy id = %d, want solo %d", n, i, step, gotIDs[i][step], soloIDs[i][step])
				}
			}
			cos := cosine(gotLogits[i], soloLogits[i])
			if cos < 0.9999 {
				t.Fatalf("N=%d session=%d logit cosine = %.6f, want >= 0.9999", n, i, cos)
			}
		}
		t.Logf("CUDA concurrent sessions N=%d: wall=%v (solo_sum=%v)", n, wall, soloTotal)
	}
}
