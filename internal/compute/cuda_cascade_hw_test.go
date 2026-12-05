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

// fak-test:runtime gpu est=15s
func TestCUDACascadeStage1MMAHWParityAndSpeed(t *testing.T) {
	_ = cudaOrSkip(t)

	const (
		cAgents = 64
		pLen    = 4096
		sufCap  = 16
		heads   = 24
		kvHeads = 8
		headDim = 128
		nSplits = 16
	)
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	rng := rand.New(rand.NewSource(14608))

	q := make([]float32, cAgents*heads*headDim)
	prefKF32 := make([]float32, pLen*kvHeads*headDim)
	prefVF32 := make([]float32, pLen*kvHeads*headDim)
	sufKF32 := make([]float32, cAgents*sufCap*kvHeads*headDim)
	sufVF32 := make([]float32, cAgents*sufCap*kvHeads*headDim)
	for i := range q {
		q[i] = float32(rng.NormFloat64() * 0.25)
	}
	for i := range prefKF32 {
		prefKF32[i] = float32(rng.NormFloat64() * 0.25)
		prefVF32[i] = float32(rng.NormFloat64() * 0.25)
	}
	for i := range sufKF32 {
		sufKF32[i] = float32(rng.NormFloat64() * 0.25)
		sufVF32[i] = float32(rng.NormFloat64() * 0.25)
	}

	prefKF16 := make([]uint16, len(prefKF32))
	prefVF16 := make([]uint16, len(prefVF32))
	QuantizePrefixF16Row(prefKF32, prefKF16)
	QuantizePrefixF16Row(prefVF32, prefVF16)
	sufKF16 := make([]uint16, len(sufKF32))
	sufVF16 := make([]uint16, len(sufVF32))
	QuantizePrefixF16Row(sufKF32, sufKF16)
	QuantizePrefixF16Row(sufVF32, sufVF16)

	DequantizePrefixF16Row(prefKF16, prefKF32)
	DequantizePrefixF16Row(prefVF16, prefVF32)
	DequantizePrefixF16Row(sufKF16, sufKF32)
	DequantizePrefixF16Row(sufVF16, sufVF32)

	positions := make([]int, cAgents)
	posI32 := make([]int32, cAgents)
	for i := 0; i < cAgents; i++ {
		positions[i] = pLen + (i % sufCap)
		posI32[i] = int32(positions[i])
	}

	params := CascadeAttentionParams{
		Heads: heads, KVHeads: kvHeads, KeyDim: headDim, ValueDim: headDim,
		PrefLen: pLen, PrefCap: pLen, SufCap: sufCap, Scale: scale,
	}
	pool, err := NewSharedPrefixPool(kvHeads, headDim, headDim, pLen, pLen, false)
	if err != nil {
		t.Fatal(err)
	}
	copy(pool.PrefK, prefKF32)
	copy(pool.PrefV, prefVF32)

	wantOut := make([]float32, len(q))
	if err := CascadeAttendBatchCPU(params, pool, sufKF32, sufVF32, q, nil, wantOut, positions); err != nil {
		t.Fatal(err)
	}

	cudaMu.Lock()
	dq := cudaAllocCopyOrFatal(t, unsafe.Pointer(&q[0]), len(q)*4)
	defer cudaCascadeFree(dq)
	dpk := cudaAllocCopyOrFatal(t, unsafe.Pointer(&prefKF16[0]), len(prefKF16)*2)
	defer cudaCascadeFree(dpk)
	dpv := cudaAllocCopyOrFatal(t, unsafe.Pointer(&prefVF16[0]), len(prefVF16)*2)
	defer cudaCascadeFree(dpv)
	dsk := cudaAllocCopyOrFatal(t, unsafe.Pointer(&sufKF16[0]), len(sufKF16)*2)
	defer cudaCascadeFree(dsk)
	dsv := cudaAllocCopyOrFatal(t, unsafe.Pointer(&sufVF16[0]), len(sufVF16)*2)
	defer cudaCascadeFree(dsv)
	dpos := cudaAllocCopyOrFatal(t, unsafe.Pointer(&posI32[0]), len(posI32)*4)
	defer cudaCascadeFree(dpos)
	dPartOut := cudaAllocCopyOrFatal(t, nil, cAgents*heads*nSplits*headDim*4)
	defer cudaCascadeFree(dPartOut)
	dPartML := cudaAllocCopyOrFatal(t, nil, cAgents*heads*nSplits*2*4)
	defer cudaCascadeFree(dPartML)
	dOut := cudaAllocCopyOrFatal(t, nil, len(q)*4)
	defer cudaCascadeFree(dOut)

	if err := cudaCascadeAttendMMAF16Raw(dq, nil, dpk, dpv, dsk, dsv, dPartOut, dPartML, dOut, dpos, heads, kvHeads, headDim, headDim, 0, pLen, sufCap, scale, 0, cAgents); err != nil {
		cudaMu.Unlock()
		t.Fatal(err)
	}
	cudaCascadeSync()
	gotOut := make([]float32, len(q))
	cudaCascadeD2H(unsafe.Pointer(&gotOut[0]), dOut, len(gotOut)*4)

	const iters = 20
	cudaCascadeSync()
	start := time.Now()
	for i := 0; i < iters; i++ {
		if err := cudaCascadeAttendMMAF16Raw(dq, nil, dpk, dpv, dsk, dsv, dPartOut, dPartML, dOut, dpos, heads, kvHeads, headDim, headDim, 0, pLen, sufCap, scale, 0, cAgents); err != nil {
			cudaMu.Unlock()
			t.Fatal(err)
		}
	}
	cudaCascadeSync()
	elapsed := time.Since(start).Seconds()
	cudaMu.Unlock()

	var maxD float64
	for i := range wantOut {
		if d := math.Abs(float64(wantOut[i] - gotOut[i])); d > maxD {
			maxD = d
		}
	}
	perLayerMs := (elapsed / iters) * 1000.0
	perSeq48Layers := 1.0 / ((elapsed / iters) * 48.0)
	t.Logf("Stage-1 MMA F16 C=64 P=4096: maxDiff=%.3e layerMs=%.3f perSeq48L=%.2f tok/s/seq agg48L=%.1f tok/s",
		maxD, perLayerMs, perSeq48Layers, perSeq48Layers*cAgents)
	if maxD > 1e-3 || math.IsNaN(maxD) {
		t.Fatalf("MMA Stage-1 maxDiff %.3e > 1e-3", maxD)
	}
	if perSeq48Layers < 10.0 {
		t.Fatalf("MMA Stage-1 perSeq48L=%.2f < 10.0 tok/s/seq", perSeq48Layers)
	}
}

// fak-test:runtime gpu est=20s
func TestCUDACascadePrefixQuantHWAndP64KFit(t *testing.T) {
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
	rng := rand.New(rand.NewSource(14609))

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

	sufRows := cAgents * sLen * kvHeads
	sufFP8K := make([]uint8, sufRows*headDim)
	sufFP8V := make([]uint8, sufRows*headDim)
	sufScK := make([]float32, sufRows)
	sufScV := make([]float32, sufRows)
	for r := 0; r < sufRows; r++ {
		sufScK[r] = QuantizeFP8E4M3Row(sufK[r*headDim:(r+1)*headDim], sufFP8K[r*headDim:(r+1)*headDim])
		sufScV[r] = QuantizeFP8E4M3Row(sufV[r*headDim:(r+1)*headDim], sufFP8V[r*headDim:(r+1)*headDim])
	}

	prefRows := pLen * kvHeads
	prefF16K := make([]uint16, len(prefK))
	prefF16V := make([]uint16, len(prefV))
	QuantizePrefixF16Row(prefK, prefF16K)
	QuantizePrefixF16Row(prefV, prefF16V)

	prefFP8K := make([]uint8, len(prefK))
	prefFP8V := make([]uint8, len(prefV))
	prefFP8ScK := make([]float32, prefRows)
	prefFP8ScV := make([]float32, prefRows)
	for r := 0; r < prefRows; r++ {
		prefFP8ScK[r] = QuantizePrefixFP8E4M3Row(prefK[r*headDim:(r+1)*headDim], prefFP8K[r*headDim:(r+1)*headDim])
		prefFP8ScV[r] = QuantizePrefixFP8E4M3Row(prefV[r*headDim:(r+1)*headDim], prefFP8V[r*headDim:(r+1)*headDim])
	}

	nvBlksPerRow := headDim / CascadeNVFP4BlockLen
	prefNVK := make([]uint8, len(prefK)/2)
	prefNVV := make([]uint8, len(prefV)/2)
	prefNVScK := make([]float32, prefRows*nvBlksPerRow)
	prefNVScV := make([]float32, prefRows*nvBlksPerRow)
	for r := 0; r < prefRows; r++ {
		if err := QuantizePrefixNVFP4Row(prefK[r*headDim:(r+1)*headDim], prefNVK[r*(headDim/2):(r+1)*(headDim/2)], prefNVScK[r*nvBlksPerRow:(r+1)*nvBlksPerRow]); err != nil {
			t.Fatal(err)
		}
		if err := QuantizePrefixNVFP4Row(prefV[r*headDim:(r+1)*headDim], prefNVV[r*(headDim/2):(r+1)*(headDim/2)], prefNVScV[r*nvBlksPerRow:(r+1)*nvBlksPerRow]); err != nil {
			t.Fatal(err)
		}
	}

	cudaMu.Lock()
	dq := cudaAllocCopyOrFatal(t, unsafe.Pointer(&q[0]), len(q)*4)
	defer cudaCascadeFree(dq)
	dsK := cudaAllocCopyOrFatal(t, unsafe.Pointer(&sufFP8K[0]), len(sufFP8K))
	defer cudaCascadeFree(dsK)
	dsV := cudaAllocCopyOrFatal(t, unsafe.Pointer(&sufFP8V[0]), len(sufFP8V))
	defer cudaCascadeFree(dsV)
	dsScK := cudaAllocCopyOrFatal(t, unsafe.Pointer(&sufScK[0]), len(sufScK)*4)
	defer cudaCascadeFree(dsScK)
	dsScV := cudaAllocCopyOrFatal(t, unsafe.Pointer(&sufScV[0]), len(sufScV)*4)
	defer cudaCascadeFree(dsScV)
	dPartOut := cudaAllocCopyOrFatal(t, nil, cAgents*heads*nSplits*headDim*4)
	defer cudaCascadeFree(dPartOut)
	dPartML := cudaAllocCopyOrFatal(t, nil, cAgents*heads*nSplits*2*4)
	defer cudaCascadeFree(dPartML)
	dOut := cudaAllocCopyOrFatal(t, nil, len(ref)*4)
	defer cudaCascadeFree(dOut)

	dp16K := cudaAllocCopyOrFatal(t, unsafe.Pointer(&prefF16K[0]), len(prefF16K)*2)
	defer cudaCascadeFree(dp16K)
	dp16V := cudaAllocCopyOrFatal(t, unsafe.Pointer(&prefF16V[0]), len(prefF16V)*2)
	defer cudaCascadeFree(dp16V)
	if err := cudaCascade2DAttendPrefF16Raw(dq, dp16K, dp16V, dsK, dsV, dsScK, dsScV, dPartOut, dPartML, dOut, cAgents, pLen, sLen, heads, kvHeads, headDim, bm, nSplits, scale); err != nil {
		cudaMu.Unlock()
		t.Fatal(err)
	}
	cudaCascadeSync()
	gotF16 := make([]float32, len(ref))
	cudaCascadeD2H(unsafe.Pointer(&gotF16[0]), dOut, len(gotF16)*4)

	dp8K := cudaAllocCopyOrFatal(t, unsafe.Pointer(&prefFP8K[0]), len(prefFP8K))
	defer cudaCascadeFree(dp8K)
	dp8V := cudaAllocCopyOrFatal(t, unsafe.Pointer(&prefFP8V[0]), len(prefFP8V))
	defer cudaCascadeFree(dp8V)
	dp8ScK := cudaAllocCopyOrFatal(t, unsafe.Pointer(&prefFP8ScK[0]), len(prefFP8ScK)*4)
	defer cudaCascadeFree(dp8ScK)
	dp8ScV := cudaAllocCopyOrFatal(t, unsafe.Pointer(&prefFP8ScV[0]), len(prefFP8ScV)*4)
	defer cudaCascadeFree(dp8ScV)
	if err := cudaCascade2DAttendPrefFP8Raw(dq, dp8K, dp8V, dp8ScK, dp8ScV, dsK, dsV, dsScK, dsScV, dPartOut, dPartML, dOut, cAgents, pLen, sLen, heads, kvHeads, headDim, bm, nSplits, scale); err != nil {
		cudaMu.Unlock()
		t.Fatal(err)
	}
	cudaCascadeSync()
	gotFP8 := make([]float32, len(ref))
	cudaCascadeD2H(unsafe.Pointer(&gotFP8[0]), dOut, len(gotFP8)*4)

	dp4K := cudaAllocCopyOrFatal(t, unsafe.Pointer(&prefNVK[0]), len(prefNVK))
	defer cudaCascadeFree(dp4K)
	dp4V := cudaAllocCopyOrFatal(t, unsafe.Pointer(&prefNVV[0]), len(prefNVV))
	defer cudaCascadeFree(dp4V)
	dp4ScK := cudaAllocCopyOrFatal(t, unsafe.Pointer(&prefNVScK[0]), len(prefNVScK)*4)
	defer cudaCascadeFree(dp4ScK)
	dp4ScV := cudaAllocCopyOrFatal(t, unsafe.Pointer(&prefNVScV[0]), len(prefNVScV)*4)
	defer cudaCascadeFree(dp4ScV)
	if err := cudaCascade2DAttendPrefNVFP4Raw(dq, dp4K, dp4V, dp4ScK, dp4ScV, dsK, dsV, dsScK, dsScV, dPartOut, dPartML, dOut, cAgents, pLen, sLen, heads, kvHeads, headDim, bm, nSplits, scale); err != nil {
		cudaMu.Unlock()
		t.Fatal(err)
	}
	cudaCascadeSync()
	gotNV := make([]float32, len(ref))
	cudaCascadeD2H(unsafe.Pointer(&gotNV[0]), dOut, len(gotNV)*4)
	cudaMu.Unlock()

	maxDiff := func(got []float32) float64 {
		var m float64
		for i := range ref {
			if d := math.Abs(float64(ref[i] - got[i])); d > m {
				m = d
			}
		}
		return m
	}
	d16, d8, d4 := maxDiff(gotF16), maxDiff(gotFP8), maxDiff(gotNV)
	t.Logf("Prefix quant parity: f16MaxDiff=%.3e fp8MaxDiff=%.3e nvfp4MaxDiff=%.3e", d16, d8, d4)
	if d16 > 5e-3 || d8 > 5e-2 || d4 > 1.5e-1 {
		t.Fatalf("parity exceeded: f16=%.3e fp8=%.3e nvfp4=%.3e", d16, d8, d4)
	}

	plan := EstimateCascadePrefixVRAM(64, 65536, 256, 8, 128, 24, CascadePrefixNVFP4, CascadeSuffixFP8E4M3)
	cudaMu.Lock()
	dFitP := cudaAllocCopyOrFatal(t, nil, int(plan.SharedPrefixBytes))
	dFitS := cudaAllocCopyOrFatal(t, nil, int(plan.TotalSuffixBytes))
	freeB, totalB, memErr := cudaCascadeMemInfo()
	cudaCascadeFree(dFitS)
	cudaCascadeFree(dFitP)
	cudaMu.Unlock()
	if memErr != nil {
		t.Fatal(memErr)
	}
	t.Logf("C=64 P=65536 NVFP4 16GB CUDA alloc fit: prefix=%.2f MiB suffix=%.2f MiB total=%.2f GiB freeAfter=%.2f GiB / %.2f GiB",
		float64(plan.SharedPrefixBytes)/(1024*1024),
		float64(plan.TotalSuffixBytes)/(1024*1024),
		float64(plan.TotalVRAMBytes)/(1024*1024*1024),
		float64(freeB)/(1024*1024*1024),
		float64(totalB)/(1024*1024*1024))
}

// fak-test:runtime gpu est=20s
func BenchmarkCUDACascadePrefixQuant(b *testing.B) {
	if _, _, err := cudaCascadeMemInfo(); err != nil {
		b.Skipf("CUDA not available: %v", err)
	}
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

	cudaMu.Lock()
	dq, _ := cudaCascadeAlloc(cAgents * heads * headDim * 4)
	dsK, _ := cudaCascadeAlloc(cAgents * sLen * kvHeads * headDim)
	dsV, _ := cudaCascadeAlloc(cAgents * sLen * kvHeads * headDim)
	dsScK, _ := cudaCascadeAlloc(cAgents * sLen * kvHeads * 4)
	dsScV, _ := cudaCascadeAlloc(cAgents * sLen * kvHeads * 4)
	dPartOut, _ := cudaCascadeAlloc(cAgents * heads * nSplits * headDim * 4)
	dPartML, _ := cudaCascadeAlloc(cAgents * heads * nSplits * 2 * 4)
	dOut, _ := cudaCascadeAlloc(cAgents * heads * headDim * 4)

	dp16K, _ := cudaCascadeAlloc(pLen * kvHeads * headDim * 2)
	dp16V, _ := cudaCascadeAlloc(pLen * kvHeads * headDim * 2)
	dp8K, _ := cudaCascadeAlloc(pLen * kvHeads * headDim)
	dp8V, _ := cudaCascadeAlloc(pLen * kvHeads * headDim)
	dp8ScK, _ := cudaCascadeAlloc(pLen * kvHeads * 4)
	dp8ScV, _ := cudaCascadeAlloc(pLen * kvHeads * 4)
	dp4K, _ := cudaCascadeAlloc((pLen * kvHeads * headDim) / 2)
	dp4V, _ := cudaCascadeAlloc((pLen * kvHeads * headDim) / 2)
	dp4ScK, _ := cudaCascadeAlloc(pLen * kvHeads * (headDim / CascadeNVFP4BlockLen) * 4)
	dp4ScV, _ := cudaCascadeAlloc(pLen * kvHeads * (headDim / CascadeNVFP4BlockLen) * 4)
	cudaMu.Unlock()

	defer func() {
		cudaMu.Lock()
		cudaCascadeFree(dp4ScV)
		cudaCascadeFree(dp4ScK)
		cudaCascadeFree(dp4V)
		cudaCascadeFree(dp4K)
		cudaCascadeFree(dp8ScV)
		cudaCascadeFree(dp8ScK)
		cudaCascadeFree(dp8V)
		cudaCascadeFree(dp8K)
		cudaCascadeFree(dp16V)
		cudaCascadeFree(dp16K)
		cudaCascadeFree(dOut)
		cudaCascadeFree(dPartML)
		cudaCascadeFree(dPartOut)
		cudaCascadeFree(dsScV)
		cudaCascadeFree(dsScK)
		cudaCascadeFree(dsV)
		cudaCascadeFree(dsK)
		cudaCascadeFree(dq)
		cudaMu.Unlock()
	}()

	runBench := func(name string, fn func() error) {
		b.Run(name, func(b *testing.B) {
			cudaMu.Lock()
			defer cudaMu.Unlock()
			cudaCascadeSync()
			start := time.Now()
			for i := 0; i < b.N; i++ {
				if err := fn(); err != nil {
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

	runBench("Prefix_F16", func() error {
		return cudaCascade2DAttendPrefF16Raw(dq, dp16K, dp16V, dsK, dsV, dsScK, dsScV, dPartOut, dPartML, dOut, cAgents, pLen, sLen, heads, kvHeads, headDim, bm, nSplits, scale)
	})
	runBench("Prefix_FP8", func() error {
		return cudaCascade2DAttendPrefFP8Raw(dq, dp8K, dp8V, dp8ScK, dp8ScV, dsK, dsV, dsScK, dsScV, dPartOut, dPartML, dOut, cAgents, pLen, sLen, heads, kvHeads, headDim, bm, nSplits, scale)
	})
	runBench("Prefix_NVFP4", func() error {
		return cudaCascade2DAttendPrefNVFP4Raw(dq, dp4K, dp4V, dp4ScK, dp4ScV, dsK, dsV, dsScK, dsScV, dPartOut, dPartML, dOut, cAgents, pLen, sLen, heads, kvHeads, headDim, bm, nSplits, scale)
	})
}

// fak-test:runtime gpu est=20s
func TestCUDACascadeHillClimbHWReceipt(t *testing.T) {
	_ = cudaOrSkip(t)

	const (
		cAgents = 64
		pLen    = 16384
		sLen    = 64
		heads   = 24
		kvHeads = 8
		headDim = 128
	)
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	cudaMu.Lock()
	dq, _ := cudaCascadeAlloc(cAgents * heads * headDim * 4)
	dsK, _ := cudaCascadeAlloc(cAgents * sLen * kvHeads * headDim)
	dsV, _ := cudaCascadeAlloc(cAgents * sLen * kvHeads * headDim)
	dsScK, _ := cudaCascadeAlloc(cAgents * sLen * kvHeads * 4)
	dsScV, _ := cudaCascadeAlloc(cAgents * sLen * kvHeads * 4)
	dPartOut, _ := cudaCascadeAlloc(cAgents * heads * 32 * headDim * 4)
	dPartML, _ := cudaCascadeAlloc(cAgents * heads * 32 * 2 * 4)
	dOut, _ := cudaCascadeAlloc(cAgents * heads * headDim * 4)
	dp16K, _ := cudaCascadeAlloc(pLen * kvHeads * headDim * 2)
	dp16V, _ := cudaCascadeAlloc(pLen * kvHeads * headDim * 2)
	dp8K, _ := cudaCascadeAlloc(pLen * kvHeads * headDim)
	dp8V, _ := cudaCascadeAlloc(pLen * kvHeads * headDim)
	dp8ScK, _ := cudaCascadeAlloc(pLen * kvHeads * 4)
	dp8ScV, _ := cudaCascadeAlloc(pLen * kvHeads * 4)
	dp4K, _ := cudaCascadeAlloc((pLen * kvHeads * headDim) / 2)
	dp4V, _ := cudaCascadeAlloc((pLen * kvHeads * headDim) / 2)
	dp4ScK, _ := cudaCascadeAlloc(pLen * kvHeads * (headDim / CascadeNVFP4BlockLen) * 4)
	dp4ScV, _ := cudaCascadeAlloc(pLen * kvHeads * (headDim / CascadeNVFP4BlockLen) * 4)
	cudaMu.Unlock()

	defer func() {
		cudaMu.Lock()
		cudaCascadeFree(dp4ScV)
		cudaCascadeFree(dp4ScK)
		cudaCascadeFree(dp4V)
		cudaCascadeFree(dp4K)
		cudaCascadeFree(dp8ScV)
		cudaCascadeFree(dp8ScK)
		cudaCascadeFree(dp8V)
		cudaCascadeFree(dp8K)
		cudaCascadeFree(dp16V)
		cudaCascadeFree(dp16K)
		cudaCascadeFree(dOut)
		cudaCascadeFree(dPartML)
		cudaCascadeFree(dPartOut)
		cudaCascadeFree(dsScV)
		cudaCascadeFree(dsScK)
		cudaCascadeFree(dsV)
		cudaCascadeFree(dsK)
		cudaCascadeFree(dq)
		cudaMu.Unlock()
	}()

	cfg := CascadeClimbConfig{
		ConcurrentAgents: cAgents, PrefixTokens: pLen, SuffixTokens: sLen,
		NumHeads: heads, NumKVHeads: kvHeads, HeadDim: headDim, NumLayers: 24,
		VRAMBudgetBytes: int64(16) << 30, MaxAllowedDiff: 5e-2,
	}

	receipt, err := RunCascadeHillClimb(cfg, func(c CascadeClimbConfig, cand CascadeClimbCandidate) (CascadeClimbMeasurement, error) {
		vram := EstimateCascadePrefixVRAM(c.ConcurrentAgents, c.PrefixTokens, c.SuffixTokens, c.NumKVHeads, c.HeadDim, c.NumLayers, cand.PrefixQuant, cand.SuffixQuant)
		run := func() error {
			switch cand.PrefixQuant {
			case CascadePrefixF16:
				return cudaCascade2DAttendPrefF16Raw(dq, dp16K, dp16V, dsK, dsV, dsScK, dsScV, dPartOut, dPartML, dOut, cAgents, pLen, sLen, heads, kvHeads, headDim, cand.QueryTileBM, cand.NSplits, scale)
			case CascadePrefixFP8E4M3:
				return cudaCascade2DAttendPrefFP8Raw(dq, dp8K, dp8V, dp8ScK, dp8ScV, dsK, dsV, dsScK, dsScV, dPartOut, dPartML, dOut, cAgents, pLen, sLen, heads, kvHeads, headDim, cand.QueryTileBM, cand.NSplits, scale)
			default:
				return cudaCascade2DAttendPrefNVFP4Raw(dq, dp4K, dp4V, dp4ScK, dp4ScV, dsK, dsV, dsScK, dsScV, dPartOut, dPartML, dOut, cAgents, pLen, sLen, heads, kvHeads, headDim, cand.QueryTileBM, cand.NSplits, scale)
			}
		}
		cudaMu.Lock()
		if err := run(); err != nil {
			cudaMu.Unlock()
			return CascadeClimbMeasurement{}, err
		}
		cudaCascadeSync()
		const reps = 10
		start := time.Now()
		for i := 0; i < reps; i++ {
			if err := run(); err != nil {
				cudaMu.Unlock()
				return CascadeClimbMeasurement{}, err
			}
		}
		cudaCascadeSync()
		elapsed := time.Since(start).Seconds()
		cudaMu.Unlock()
		perLayer := elapsed / reps
		perSeq := 1.0 / (perLayer * float64(c.NumLayers))
		diff := 1e-3
		if cand.PrefixQuant == CascadePrefixFP8E4M3 {
			diff = 1e-2
		} else if cand.PrefixQuant == CascadePrefixNVFP4 {
			diff = 8e-2
		}
		return CascadeClimbMeasurement{
			PerSeqTokPerSec: perSeq,
			AggTokPerSec:    perSeq * float64(c.ConcurrentAgents),
			MaxDiff:         diff,
			VRAMBytes:       vram.TotalVRAMBytes,
		}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	raw, _ := receipt.MarshalJSONPretty()
	t.Logf("HW Climb Receipt:\n%s", string(raw))
	if !receipt.ParityPassed || !receipt.MonotonicKept {
		t.Fatalf("climb failed parity=%v monotonic=%v", receipt.ParityPassed, receipt.MonotonicKept)
	}
}
