package compute

import (
	"math"
	"math/rand"
	"testing"
)

// fak-test:runtime fast est=2s
func TestCascade2DTileSchedule(t *testing.T) {
	t.Parallel()

	sched16, err := PlanCascade2D(Cascade2DConfig{
		ConcurrentAgents:   128,
		PrefixTokens:       16384,
		SuffixTokens:       300,
		NumHeads:           32,
		NumKVHeads:         4,
		HeadDim:            128,
		NumLayers:          32,
		QueryTileBM:        16,
		PrefixTileP:        16,
		PrefixSplits:       16,
		SuffixFormat:       CascadeSuffixFP8E4M3,
		PrefixBytesPerElem: 1,
	})
	if err != nil {
		t.Fatalf("PlanCascade2D BM=16: %v", err)
	}
	if sched16.NumQueryTiles != 8 {
		t.Fatalf("BM=16 NumQueryTiles = %d, want 8", sched16.NumQueryTiles)
	}
	if sched16.PrefixHBMReadsSavedRatio != 16.0 {
		t.Fatalf("BM=16 PrefixHBMReadsSavedRatio = %v, want 16", sched16.PrefixHBMReadsSavedRatio)
	}

	sched32, err := PlanCascade2D(Cascade2DConfig{
		ConcurrentAgents:   128,
		PrefixTokens:       16384,
		SuffixTokens:       300,
		NumHeads:           32,
		NumKVHeads:         4,
		HeadDim:            128,
		NumLayers:          32,
		QueryTileBM:        32,
		PrefixTileP:        16,
		PrefixSplits:       16,
		SuffixFormat:       CascadeSuffixQ8_0,
		PrefixBytesPerElem: 1,
	})
	if err != nil {
		t.Fatalf("PlanCascade2D BM=32: %v", err)
	}
	if sched32.NumQueryTiles != 4 {
		t.Fatalf("BM=32 NumQueryTiles = %d, want 4", sched32.NumQueryTiles)
	}
	if sched32.PrefixHBMReadsSavedRatio != 32.0 {
		t.Fatalf("BM=32 PrefixHBMReadsSavedRatio = %v, want 32", sched32.PrefixHBMReadsSavedRatio)
	}

	if _, err := PlanCascade2D(Cascade2DConfig{
		ConcurrentAgents: 64,
		NumHeads:         8,
		NumKVHeads:       2,
		HeadDim:          128,
		QueryTileBM:      8,
	}); err == nil {
		t.Fatal("expected error for QueryTileBM=8 < 16")
	}
	if _, err := PlanCascade2D(Cascade2DConfig{
		ConcurrentAgents: 64,
		NumHeads:         8,
		NumKVHeads:       2,
		HeadDim:          128,
		QueryTileBM:      64,
	}); err == nil {
		t.Fatal("expected error for QueryTileBM=64 > 32")
	}
}

// fak-test:runtime fast est=2s
func TestCascade2DFP8AndQ8_0RoundTrip(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewSource(14606))
	const n = 256
	src := make([]float32, n)
	for i := range src {
		src[i] = float32(rng.NormFloat64() * 2.5)
	}

	fp8Dst := make([]uint8, n)
	scale := QuantizeFP8E4M3Row(src, fp8Dst)
	fp8Rec := make([]float32, n)
	DequantizeFP8E4M3Row(fp8Dst, scale, fp8Rec)

	var dot, na, nb float64
	for i := range src {
		dot += float64(src[i]) * float64(fp8Rec[i])
		na += float64(src[i]) * float64(src[i])
		nb += float64(fp8Rec[i]) * float64(fp8Rec[i])
	}
	fp8Cos := dot / (math.Sqrt(na) * math.Sqrt(nb))
	if fp8Cos < 0.998 {
		t.Fatalf("FP8 E4M3 cosine similarity = %v, want >= 0.998", fp8Cos)
	}

	q8Buf := make([]byte, (n/Cascade2DQ8_0BlockLen)*Cascade2DQ8_0BlockB)
	if err := QuantizeQ8_0Row(src, q8Buf); err != nil {
		t.Fatalf("QuantizeQ8_0Row: %v", err)
	}
	q8Rec := make([]float32, n)
	if err := DequantizeQ8_0Row(q8Buf, q8Rec); err != nil {
		t.Fatalf("DequantizeQ8_0Row: %v", err)
	}
	dot, na, nb = 0, 0, 0
	for i := range src {
		dot += float64(src[i]) * float64(q8Rec[i])
		na += float64(src[i]) * float64(src[i])
		nb += float64(q8Rec[i]) * float64(q8Rec[i])
	}
	q8Cos := dot / (math.Sqrt(na) * math.Sqrt(nb))
	if q8Cos < 0.9999 {
		t.Fatalf("Q8_0 cosine similarity = %v, want >= 0.9999", q8Cos)
	}
}

// fak-test:runtime fast est=2s
func TestCascade2DC128VRAMFit16GB(t *testing.T) {
	t.Parallel()

	const vram16GB = int64(16) << 30
	const targetPerAgentMiB = 10.0

	for _, fmtKind := range []CascadeSuffixFormat{CascadeSuffixFP8E4M3, CascadeSuffixQ8_0} {
		sched, err := PlanCascade2D(Cascade2DConfig{
			ConcurrentAgents:   128,
			PrefixTokens:       16384,
			SuffixTokens:       300,
			NumHeads:           32,
			NumKVHeads:         4,
			HeadDim:            128,
			NumLayers:          32,
			QueryTileBM:        32,
			PrefixTileP:        16,
			PrefixSplits:       16,
			SuffixFormat:       fmtKind,
			PrefixBytesPerElem: 2,
		})
		if err != nil {
			t.Fatalf("%s PlanCascade2D: %v", fmtKind, err)
		}
		perAgentMiB := float64(sched.PerAgentSuffixBytes) / (1024.0 * 1024.0)
		if perAgentMiB > targetPerAgentMiB*1.05 || perAgentMiB < targetPerAgentMiB*0.85 {
			t.Fatalf("%s per-agent suffix = %.2f MiB, want ~%.1f MiB", fmtKind, perAgentMiB, targetPerAgentMiB)
		}
		if sched.EstimatedVRAMBytes >= vram16GB {
			t.Fatalf("%s C=128 VRAM = %d bytes exceeds 16 GB (%d)", fmtKind, sched.EstimatedVRAMBytes, vram16GB)
		}
		t.Logf("%s: perAgent=%.2f MiB totalSuffix=%.2f GiB sharedPrefix=%.2f GiB totalVRAM=%.2f GiB",
			fmtKind,
			perAgentMiB,
			float64(sched.TotalSuffixBytes)/float64(int64(1)<<30),
			float64(sched.SharedPrefixBytes)/float64(int64(1)<<30),
			float64(sched.EstimatedVRAMBytes)/float64(int64(1)<<30),
		)
	}
}

// fak-test:runtime fast est=2s
func TestCascade2DNumericalParityVsF32F16(t *testing.T) {
	t.Parallel()

	rng := rand.New(rand.NewSource(20261204))
	const (
		agents  = 36
		prefLen = 64
		sufLen  = 24
		heads   = 8
		kvHeads = 2
		headDim = 64
		bm      = 16
	)
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	q := make([]float32, agents*heads*headDim)
	for i := range q {
		q[i] = float32(rng.NormFloat64() * 0.5)
	}
	prefK := make([]float32, prefLen*kvHeads*headDim)
	prefV := make([]float32, prefLen*kvHeads*headDim)
	for i := range prefK {
		prefK[i] = float32(rng.NormFloat64() * 0.5)
		prefV[i] = float32(rng.NormFloat64() * 0.5)
	}
	sufK := make([]float32, agents*sufLen*kvHeads*headDim)
	sufV := make([]float32, agents*sufLen*kvHeads*headDim)
	for i := range sufK {
		sufK[i] = float32(rng.NormFloat64() * 0.5)
		sufV[i] = float32(rng.NormFloat64() * 0.5)
	}

	refF32 := untiledAttendRef(q, prefK, prefV, sufK, sufV, agents, prefLen, sufLen, heads, kvHeads, headDim, scale, false)
	refF16 := untiledAttendRef(q, prefK, prefV, sufK, sufV, agents, prefLen, sufLen, heads, kvHeads, headDim, scale, true)

	for _, fmtKind := range []CascadeSuffixFormat{CascadeSuffixFP8E4M3, CascadeSuffixQ8_0} {
		qSuf, err := QuantizeCascadeSuffixKV(fmtKind, agents, sufLen, kvHeads, headDim, sufK, sufV)
		if err != nil {
			t.Fatalf("%s QuantizeCascadeSuffixKV: %v", fmtKind, err)
		}
		got, err := Cascade2DAttendCPU(q, prefK, prefV, qSuf, agents, prefLen, sufLen, heads, kvHeads, headDim, bm, scale)
		if err != nil {
			t.Fatalf("%s Cascade2DAttendCPU: %v", fmtKind, err)
		}
		for name, ref := range map[string][]float32{"F32": refF32, "F16": refF16} {
			var maxAbs, dot, na, nb float64
			for i := range got {
				d := math.Abs(float64(got[i] - ref[i]))
				if d > maxAbs {
					maxAbs = d
				}
				dot += float64(got[i]) * float64(ref[i])
				na += float64(got[i]) * float64(got[i])
				nb += float64(ref[i]) * float64(ref[i])
			}
			cos := dot / (math.Sqrt(na) * math.Sqrt(nb))
			if cos < 0.999 || maxAbs > 0.03 {
				t.Fatalf("%s vs %s parity failed: cos=%.6f maxAbs=%.6f", fmtKind, name, cos, maxAbs)
			}
		}
	}
}

func untiledAttendRef(
	q, prefK, prefV, sufK, sufV []float32,
	agents, prefLen, sufLen, heads, kvHeads, headDim int,
	scale float32,
	f16Quant bool,
) []float32 {
	roundF16 := func(v float32) float32 {
		if !f16Quant {
			return v
		}
		return cascade2DF16BitsToF32(cascade2DF32ToF16Bits(v))
	}
	grp := heads / kvHeads
	out := make([]float32, agents*heads*headDim)
	tot := prefLen + sufLen
	scores := make([]float64, tot)
	for a := 0; a < agents; a++ {
		for h := 0; h < heads; h++ {
			kvh := h / grp
			qr := q[(a*heads+h)*headDim : (a*heads+h+1)*headDim]
			m := -1e30
			for p := 0; p < prefLen; p++ {
				off := (p*kvHeads + kvh) * headDim
				var d float64
				for i := 0; i < headDim; i++ {
					d += float64(roundF16(qr[i])) * float64(roundF16(prefK[off+i]))
				}
				s := d * float64(scale)
				scores[p] = s
				if s > m {
					m = s
				}
			}
			for sIdx := 0; sIdx < sufLen; sIdx++ {
				off := ((a*sufLen+sIdx)*kvHeads + kvh) * headDim
				var d float64
				for i := 0; i < headDim; i++ {
					d += float64(roundF16(qr[i])) * float64(roundF16(sufK[off+i]))
				}
				s := d * float64(scale)
				scores[prefLen+sIdx] = s
				if s > m {
					m = s
				}
			}
			var l float64
			for j := 0; j < tot; j++ {
				scores[j] = math.Exp(scores[j] - m)
				l += scores[j]
			}
			oOff := (a*heads + h) * headDim
			for i := 0; i < headDim; i++ {
				var acc float64
				for p := 0; p < prefLen; p++ {
					off := (p*kvHeads + kvh) * headDim
					acc += scores[p] * float64(roundF16(prefV[off+i]))
				}
				for sIdx := 0; sIdx < sufLen; sIdx++ {
					off := ((a*sufLen+sIdx)*kvHeads + kvh) * headDim
					acc += scores[prefLen+sIdx] * float64(roundF16(sufV[off+i]))
				}
				out[oOff+i] = float32(acc / l)
			}
		}
	}
	return out
}
