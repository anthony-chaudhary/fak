//go:build cuda && cgo

package compute

import (
	"math"
	"math/rand"
	"testing"
	"time"
	"unsafe"
)

func cascade1DAttendRaw(dq, dpk, dpv, dsk, dsv, dPartOut, dPartML, dOut, dpos unsafe.Pointer, heads, kvHeads, headDim, pLen, sLen int, scale float32, cAgents int) error {
	return cudaCascade1DAttendF32Raw(dq, dpk, dpv, dsk, dsv, dPartOut, dPartML, dOut, dpos, heads, kvHeads, headDim, pLen, sLen, scale, cAgents)
}

// fak-test:runtime gpu est=10s
func TestCUDACascadeAttentionHWParity(t *testing.T) {
	cb := cudaOrSkip(t)

	cases := []struct {
		name    string
		params  CascadeAttentionParams
		prefLen int
		sufCap  int
		cBatch  int
		hasSink bool
		maxDiff float64
	}{
		{
			name: "StandardGQA",
			params: CascadeAttentionParams{
				Heads: 8, KVHeads: 2, KeyDim: 64, ValueDim: 64,
			},
			prefLen: 64, sufCap: 16, cBatch: 8, maxDiff: 1e-5,
		},
		{
			name: "Qwen38_GQA_WithSink",
			params: CascadeAttentionParams{
				Heads: 16, KVHeads: 4, KeyDim: 128, ValueDim: 128, Window: 64,
			},
			prefLen: 64, sufCap: 16, cBatch: 8, hasSink: true, maxDiff: 1e-5,
		},
		{
			name: "MLA_AbsorbedLatent",
			params: CascadeAttentionParams{
				Heads: 8, KVHeads: 1, KeyDim: 192, ValueDim: 128,
			},
			prefLen: 48, sufCap: 16, cBatch: 4, maxDiff: 1e-5,
		},
	}

	rng := rand.New(rand.NewSource(14604))
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			kd := tc.params.effectiveKeyDim()
			vd := tc.params.effectiveValueDim()
			tc.params.PrefLen = tc.prefLen
			tc.params.PrefCap = tc.prefLen
			tc.params.SufCap = tc.sufCap
			tc.params.HasSink = tc.hasSink
			kRowStride := tc.params.KVHeads * kd
			vRowStride := tc.params.KVHeads * vd

			prefK := make([]float32, tc.prefLen*kRowStride)
			prefV := make([]float32, tc.prefLen*vRowStride)
			for i := range prefK {
				prefK[i] = float32(rng.NormFloat64() * 0.25)
			}
			for i := range prefV {
				prefV[i] = float32(rng.NormFloat64() * 0.25)
			}
			pool, err := NewSharedPrefixPool(tc.params.KVHeads, kd, vd, tc.prefLen, tc.prefLen, false)
			if err != nil {
				t.Fatalf("NewSharedPrefixPool: %v", err)
			}
			copy(pool.PrefK, prefK)
			copy(pool.PrefV, prefV)

			sufK := make([]float32, tc.cBatch*tc.sufCap*kRowStride)
			sufV := make([]float32, tc.cBatch*tc.sufCap*vRowStride)
			for i := range sufK {
				sufK[i] = float32(rng.NormFloat64() * 0.25)
			}
			for i := range sufV {
				sufV[i] = float32(rng.NormFloat64() * 0.25)
			}

			q := make([]float32, tc.cBatch*tc.params.Heads*kd)
			for i := range q {
				q[i] = float32(rng.NormFloat64() * 0.25)
			}

			positions := make([]int, tc.cBatch)
			for s := 0; s < tc.cBatch; s++ {
				positions[s] = tc.prefLen + (s % tc.sufCap)
			}

			var sinks []float32
			if tc.hasSink {
				sinks = make([]float32, tc.cBatch*tc.params.Heads)
				for i := range sinks {
					sinks[i] = float32(rng.NormFloat64() * 0.1)
				}
			}

			wantOut := make([]float32, tc.cBatch*tc.params.Heads*vd)
			if err := CascadeAttendBatchCPU(tc.params, pool, sufK, sufV, q, sinks, wantOut, positions); err != nil {
				t.Fatalf("CascadeAttendBatchCPU: %v", err)
			}

			gotOut := make([]float32, tc.cBatch*tc.params.Heads*vd)
			if err := cb.CascadeAttendBatch(tc.params, pool, sufK, sufV, q, sinks, gotOut, positions); err != nil {
				t.Fatalf("cuda CascadeAttendBatch: %v", err)
			}

			var maxD float64
			for i := range wantOut {
				d := math.Abs(float64(wantOut[i] - gotOut[i]))
				if d > maxD {
					maxD = d
				}
			}
			t.Logf("%s: maxDiff=%.3e (limit=%.1e)", tc.name, maxD, tc.maxDiff)
			if maxD > tc.maxDiff || math.IsNaN(maxD) {
				t.Fatalf("%s: maxDiff %.3e > %.1e", tc.name, maxD, tc.maxDiff)
			}
		})
	}
}

func cudaAllocCopyOrFatal(t *testing.T, src unsafe.Pointer, bytes int) unsafe.Pointer {
	t.Helper()
	var ptr unsafe.Pointer
	var err error
	if src == nil {
		ptr, err = cudaCascadeAlloc(bytes)
	} else {
		ptr, err = cudaCascadeAllocCopy(src, bytes)
	}
	if err != nil {
		t.Fatal(err)
	}
	return ptr
}

func cuda2DFloatRef(q, prefK, prefV, sufK, sufV []float32, C, P, S, heads, kvHeads, headDim int, scale float32) []float32 {
	out := make([]float32, C*heads*headDim)
	grp := heads / kvHeads
	kvStride := kvHeads * headDim
	for seq := 0; seq < C; seq++ {
		for h := 0; h < heads; h++ {
			kvh := h / grp
			qh := q[(seq*heads+h)*headDim : (seq*heads+h+1)*headDim]
			m := -1e30
			l := 0.0
			acc := make([]float64, headDim)
			for p := 0; p < P; p++ {
				off := p*kvStride + kvh*headDim
				dot := 0.0
				for d := 0; d < headDim; d++ {
					dot += float64(qh[d]) * float64(prefK[off+d])
				}
				sc := dot * float64(scale)
				mn := math.Max(m, sc)
				a := math.Exp(m - mn)
				b := math.Exp(sc - mn)
				l = l*a + b
				m = mn
				for d := 0; d < headDim; d++ {
					acc[d] = acc[d]*a + b*float64(prefV[off+d])
				}
			}
			for s := 0; s < S; s++ {
				off := (seq*S+s)*kvStride + kvh*headDim
				dot := 0.0
				for d := 0; d < headDim; d++ {
					dot += float64(qh[d]) * float64(sufK[off+d])
				}
				sc := dot * float64(scale)
				mn := math.Max(m, sc)
				a := math.Exp(m - mn)
				b := math.Exp(sc - mn)
				l = l*a + b
				m = mn
				for d := 0; d < headDim; d++ {
					acc[d] = acc[d]*a + b*float64(sufV[off+d])
				}
			}
			dst := out[(seq*heads+h)*headDim : (seq*heads+h+1)*headDim]
			for d := 0; d < headDim; d++ {
				if l > 0 {
					dst[d] = float32(acc[d] / l)
				}
			}
		}
	}
	return out
}

// fak-test:runtime gpu est=15s
func TestCUDACascade2DHWParityAndC128Fit(t *testing.T) {
	_ = cudaOrSkip(t)

	const (
		cAgents = 32
		pLen    = 256
		sLen    = 16
		heads   = 8
		kvHeads = 2
		headDim = 128
		bm      = 32
		nSplits = 16
	)
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	rng := rand.New(rand.NewSource(14606))

	q := make([]float32, cAgents*heads*headDim)
	prefK := make([]float32, pLen*kvHeads*headDim)
	prefV := make([]float32, pLen*kvHeads*headDim)
	sufK := make([]float32, cAgents*sLen*kvHeads*headDim)
	sufV := make([]float32, cAgents*sLen*kvHeads*headDim)
	for i := range q {
		q[i] = float32(rng.NormFloat64() * 0.25)
	}
	for i := range prefK {
		prefK[i] = float32(rng.NormFloat64() * 0.25)
		prefV[i] = float32(rng.NormFloat64() * 0.25)
	}
	for i := range sufK {
		sufK[i] = float32(rng.NormFloat64() * 0.25)
		sufV[i] = float32(rng.NormFloat64() * 0.25)
	}

	ref := cuda2DFloatRef(q, prefK, prefV, sufK, sufV, cAgents, pLen, sLen, heads, kvHeads, headDim, scale)

	rows := cAgents * sLen * kvHeads
	fp8K := make([]uint8, rows*headDim)
	fp8V := make([]uint8, rows*headDim)
	fp8ScK := make([]float32, rows)
	fp8ScV := make([]float32, rows)
	q8RowBytes := (headDim / Cascade2DQ8_0BlockLen) * Cascade2DQ8_0BlockB
	q8K := make([]uint8, rows*q8RowBytes)
	q8V := make([]uint8, rows*q8RowBytes)

	for r := 0; r < rows; r++ {
		srcK := sufK[r*headDim : (r+1)*headDim]
		srcV := sufV[r*headDim : (r+1)*headDim]
		fp8ScK[r] = QuantizeFP8E4M3Row(srcK, fp8K[r*headDim:(r+1)*headDim])
		fp8ScV[r] = QuantizeFP8E4M3Row(srcV, fp8V[r*headDim:(r+1)*headDim])
		QuantizeQ8_0Row(srcK, q8K[r*q8RowBytes:(r+1)*q8RowBytes])
		QuantizeQ8_0Row(srcV, q8V[r*q8RowBytes:(r+1)*q8RowBytes])
	}

	cudaMu.Lock()
	dq := cudaAllocCopyOrFatal(t, unsafe.Pointer(&q[0]), len(q)*4)
	defer cudaCascadeFree(dq)
	dpk := cudaAllocCopyOrFatal(t, unsafe.Pointer(&prefK[0]), len(prefK)*4)
	defer cudaCascadeFree(dpk)
	dpv := cudaAllocCopyOrFatal(t, unsafe.Pointer(&prefV[0]), len(prefV)*4)
	defer cudaCascadeFree(dpv)
	dPartOut := cudaAllocCopyOrFatal(t, nil, cAgents*heads*nSplits*headDim*4)
	defer cudaCascadeFree(dPartOut)
	dPartML := cudaAllocCopyOrFatal(t, nil, cAgents*heads*nSplits*2*4)
	defer cudaCascadeFree(dPartML)
	dOut := cudaAllocCopyOrFatal(t, nil, len(ref)*4)
	defer cudaCascadeFree(dOut)

	dfp8K := cudaAllocCopyOrFatal(t, unsafe.Pointer(&fp8K[0]), len(fp8K))
	defer cudaCascadeFree(dfp8K)
	dfp8V := cudaAllocCopyOrFatal(t, unsafe.Pointer(&fp8V[0]), len(fp8V))
	defer cudaCascadeFree(dfp8V)
	dfp8ScK := cudaAllocCopyOrFatal(t, unsafe.Pointer(&fp8ScK[0]), len(fp8ScK)*4)
	defer cudaCascadeFree(dfp8ScK)
	dfp8ScV := cudaAllocCopyOrFatal(t, unsafe.Pointer(&fp8ScV[0]), len(fp8ScV)*4)
	defer cudaCascadeFree(dfp8ScV)

	if err := cudaCascade2DAttendFP8Raw(dq, dpk, dpv, dfp8K, dfp8V, dfp8ScK, dfp8ScV, dPartOut, dPartML, dOut, cAgents, pLen, sLen, heads, kvHeads, headDim, bm, nSplits, scale); err != nil {
		cudaMu.Unlock()
		t.Fatal(err)
	}
	cudaCascadeSync()
	gotFP8 := make([]float32, len(ref))
	cudaCascadeD2H(unsafe.Pointer(&gotFP8[0]), dOut, len(gotFP8)*4)

	dq8K := cudaAllocCopyOrFatal(t, unsafe.Pointer(&q8K[0]), len(q8K))
	defer cudaCascadeFree(dq8K)
	dq8V := cudaAllocCopyOrFatal(t, unsafe.Pointer(&q8V[0]), len(q8V))
	defer cudaCascadeFree(dq8V)
	if err := cudaCascade2DAttendQ8Raw(dq, dpk, dpv, dq8K, dq8V, dPartOut, dPartML, dOut, cAgents, pLen, sLen, heads, kvHeads, headDim, bm, nSplits, scale); err != nil {
		cudaMu.Unlock()
		t.Fatal(err)
	}
	cudaCascadeSync()
	gotQ8 := make([]float32, len(ref))
	cudaCascadeD2H(unsafe.Pointer(&gotQ8[0]), dOut, len(gotQ8)*4)
	cudaMu.Unlock()

	maxDiffFP8, maxDiffQ8 := 0.0, 0.0
	for i := range ref {
		if d := math.Abs(float64(ref[i] - gotFP8[i])); d > maxDiffFP8 {
			maxDiffFP8 = d
		}
		if d := math.Abs(float64(ref[i] - gotQ8[i])); d > maxDiffQ8 {
			maxDiffQ8 = d
		}
	}
	t.Logf("CUDA 2D parity: fp8MaxDiff=%.3e q8MaxDiff=%.3e", maxDiffFP8, maxDiffQ8)
	if maxDiffFP8 > 5e-2 || math.IsNaN(maxDiffFP8) {
		t.Fatalf("fp8MaxDiff %.3e > 5e-2", maxDiffFP8)
	}
	if maxDiffQ8 > 1e-2 || math.IsNaN(maxDiffQ8) {
		t.Fatalf("q8MaxDiff %.3e > 1e-2", maxDiffQ8)
	}

	sched, err := PlanCascade2D(Cascade2DConfig{
		ConcurrentAgents: 128, PrefixTokens: 16384, SuffixTokens: 256,
		NumHeads: 24, NumKVHeads: 8, HeadDim: 128, NumLayers: 24,
		SuffixFormat: CascadeSuffixFP8E4M3,
	})
	if err != nil {
		t.Fatalf("PlanCascade2D: %v", err)
	}
	cudaMu.Lock()
	dFitPrefix := cudaAllocCopyOrFatal(t, nil, int(sched.SharedPrefixBytes))
	dFitSuffix := cudaAllocCopyOrFatal(t, nil, int(sched.TotalSuffixBytes))
	freeB, totalB, memErr := cudaCascadeMemInfo()
	cudaCascadeFree(dFitSuffix)
	cudaCascadeFree(dFitPrefix)
	cudaMu.Unlock()
	if memErr != nil {
		t.Fatal(memErr)
	}
	t.Logf("C=128 16GB CUDA alloc fit: prefix=%.2f MiB suffix=%.2f MiB (%.2f MiB/agent) freeAfter=%.2f GiB / %.2f GiB",
		float64(sched.SharedPrefixBytes)/(1024*1024),
		float64(sched.TotalSuffixBytes)/(1024*1024),
		float64(sched.PerAgentSuffixBytes)/(1024*1024),
		float64(freeB)/(1024*1024*1024),
		float64(totalB)/(1024*1024*1024))
}

// fak-test:runtime gpu est=20s
func BenchmarkCUDACascade2DVs1D(b *testing.B) {
	if _, _, err := cudaCascadeMemInfo(); err != nil {
		b.Skipf("CUDA not available: %v", err)
	}
	cb := (*cudaBackend)(nil)

	const (
		cAgents = 64
		pLen    = 16384
		sLen    = 64
		heads   = 24
		kvHeads = 8
		headDim = 128
		bm      = 32
		nSplits = 16
	)
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	q := make([]float32, cAgents*heads*headDim)
	prefK := make([]float32, pLen*kvHeads*headDim)
	prefV := make([]float32, pLen*kvHeads*headDim)
	sufK := make([]float32, cAgents*sLen*kvHeads*headDim)
	sufV := make([]float32, cAgents*sLen*kvHeads*headDim)
	positions := make([]int, cAgents)
	for i := range positions {
		positions[i] = pLen + sLen - 1
	}
	rows := cAgents * sLen * kvHeads
	fp8K := make([]uint8, rows*headDim)
	fp8V := make([]uint8, rows*headDim)
	fp8ScK := make([]float32, rows)
	fp8ScV := make([]float32, rows)
	for i := range fp8ScK {
		fp8ScK[i] = 1.0
		fp8ScV[i] = 1.0
	}

	params1D := CascadeAttentionParams{
		Heads: heads, KVHeads: kvHeads, KeyDim: headDim, ValueDim: headDim,
		PrefLen: pLen, PrefCap: pLen, SufCap: sLen, Scale: scale,
	}
	pool, err := NewSharedPrefixPool(kvHeads, headDim, headDim, pLen, pLen, false)
	if err != nil {
		b.Fatal(err)
	}
	out := make([]float32, len(q))

	b.Run("Cascade1D_F32_EndToEnd", func(b *testing.B) {
		start := time.Now()
		for i := 0; i < b.N; i++ {
			if err := cb.CascadeAttendBatch(params1D, pool, sufK, sufV, q, nil, out, positions); err != nil {
				b.Fatal(err)
			}
		}
		elapsed := time.Since(start).Seconds()
		if elapsed > 0 {
			b.ReportMetric(float64(b.N*cAgents)/elapsed, "tok/s")
		}
	})

	cudaMu.Lock()
	dq, _ := cudaCascadeAllocCopy(unsafe.Pointer(&q[0]), len(q)*4)
	dpk, _ := cudaCascadeAllocCopy(unsafe.Pointer(&prefK[0]), len(prefK)*4)
	dpv, _ := cudaCascadeAllocCopy(unsafe.Pointer(&prefV[0]), len(prefV)*4)
	dfp8K, _ := cudaCascadeAllocCopy(unsafe.Pointer(&fp8K[0]), len(fp8K))
	dfp8V, _ := cudaCascadeAllocCopy(unsafe.Pointer(&fp8V[0]), len(fp8V))
	dfp8ScK, _ := cudaCascadeAllocCopy(unsafe.Pointer(&fp8ScK[0]), len(fp8ScK)*4)
	dfp8ScV, _ := cudaCascadeAllocCopy(unsafe.Pointer(&fp8ScV[0]), len(fp8ScV)*4)
	dsk, _ := cudaCascadeAllocCopy(unsafe.Pointer(&sufK[0]), len(sufK)*4)
	dsv, _ := cudaCascadeAllocCopy(unsafe.Pointer(&sufV[0]), len(sufV)*4)
	posI32 := make([]int32, cAgents)
	for i := range posI32 {
		posI32[i] = int32(pLen + sLen - 1)
	}
	dpos, _ := cudaCascadeAllocCopy(unsafe.Pointer(&posI32[0]), len(posI32)*4)
	dPartOut, _ := cudaCascadeAlloc(cAgents * heads * nSplits * headDim * 4)
	dPartML, _ := cudaCascadeAlloc(cAgents * heads * nSplits * 2 * 4)
	dOut, _ := cudaCascadeAlloc(len(q) * 4)
	cudaMu.Unlock()

	defer func() {
		cudaMu.Lock()
		cudaCascadeFree(dOut)
		cudaCascadeFree(dPartML)
		cudaCascadeFree(dPartOut)
		cudaCascadeFree(dpos)
		cudaCascadeFree(dsv)
		cudaCascadeFree(dsk)
		cudaCascadeFree(dfp8ScV)
		cudaCascadeFree(dfp8ScK)
		cudaCascadeFree(dfp8V)
		cudaCascadeFree(dfp8K)
		cudaCascadeFree(dpv)
		cudaCascadeFree(dpk)
		cudaCascadeFree(dq)
		cudaMu.Unlock()
	}()

	b.Run("Cascade1D_F32_Resident", func(b *testing.B) {
		cudaMu.Lock()
		defer cudaMu.Unlock()
		cudaCascadeSync()
		start := time.Now()
		for i := 0; i < b.N; i++ {
			if err := cascade1DAttendRaw(dq, dpk, dpv, dsk, dsv, dPartOut, dPartML, dOut, dpos, heads, kvHeads, headDim, pLen, sLen, scale, cAgents); err != nil {
				b.Fatal(err)
			}
		}
		cudaCascadeSync()
		elapsed := time.Since(start).Seconds()
		if elapsed > 0 {
			b.ReportMetric(float64(b.N*cAgents)/elapsed, "tok/s")
		}
	})

	b.Run("Cascade2D_FP8_Resident", func(b *testing.B) {
		cudaMu.Lock()
		defer cudaMu.Unlock()
		cudaCascadeSync()
		start := time.Now()
		for i := 0; i < b.N; i++ {
			if err := cudaCascade2DAttendFP8Raw(dq, dpk, dpv, dfp8K, dfp8V, dfp8ScK, dfp8ScV, dPartOut, dPartML, dOut, cAgents, pLen, sLen, heads, kvHeads, headDim, bm, nSplits, scale); err != nil {
				b.Fatal(err)
			}
		}
		cudaCascadeSync()
		elapsed := time.Since(start).Seconds()
		if elapsed > 0 {
			b.ReportMetric(float64(b.N*cAgents)/elapsed, "tok/s")
		}
	})
}
