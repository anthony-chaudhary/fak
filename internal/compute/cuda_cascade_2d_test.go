package compute

import (
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// fak-test:runtime fast est=2s
func TestCascade2DCUDACuhContract(t *testing.T) {
	t.Parallel()

	srcBytes, err := os.ReadFile(filepath.Join("cuda", "cascade_2d_tile.cuh"))
	if err != nil {
		t.Fatalf("read cuda/cascade_2d_tile.cuh: %v", err)
	}
	src := string(srcBytes)

	if dups := fcudaDupDefs(src); len(dups) > 0 {
		t.Fatalf("duplicate fcuda_ definitions in cascade_2d_tile.cuh: %v", dups)
	}
	if defects := preflightHeaderTypes(src); len(defects) > 0 {
		t.Fatalf("header type preflight defects: %v", defects)
	}

	for _, tok := range []string{
		"k_cascade_2d_attend_split",
		"k_cascade_2d_reduce",
		"fcuda_cascade_2d_attend_fp8",
		"fcuda_cascade_2d_attend_q8_0",
		"__shared__",
		"BM >= 16 && BM <= 32",
		"cascade2d_e4m3fn_decode",
		"cascade2d_q8_0_decode",
	} {
		if !strings.Contains(src, tok) {
			t.Errorf("cuda/cascade_2d_tile.cuh missing %q", tok)
		}
	}
}

// fak-test:runtime fast est=2s
func TestCascade2DMetalBridgeContract(t *testing.T) {
	t.Parallel()

	bridge, err := NewMetalCascade2DBridge(MetalCascade2DConfig{
		Cascade2DConfig: Cascade2DConfig{
			ConcurrentAgents: 64,
			PrefixTokens:     16384,
			SuffixTokens:     256,
			NumHeads:         8,
			NumKVHeads:       2,
			HeadDim:          64,
			NumLayers:        1,
			QueryTileBM:      32,
			SuffixFormat:     CascadeSuffixFP8E4M3,
		},
		ThreadsPerGroup: 256,
	})
	if err != nil {
		t.Fatalf("NewMetalCascade2DBridge: %v", err)
	}
	plan := bridge.Plan()
	if plan.GridY != 2 || plan.Schedule.PrefixHBMReadsSavedRatio != 32.0 {
		t.Fatalf("unexpected Metal plan: %+v", plan)
	}
	src := bridge.ShaderSource()
	for _, tok := range []string{
		"cascade_2d_attend_f32_fp8",
		"threadgroup float sK",
		"simd_sum",
		"threadgroup_barrier",
		"decode_fp8_e4m3fn",
		"decode_q8_0_elem",
	} {
		if !strings.Contains(src, tok) {
			t.Errorf("metal shader missing %q", tok)
		}
	}
}

func BenchmarkCascade2D(b *testing.B) {
	const (
		agents  = 64
		prefLen = 16384
		sufLen  = 64
		heads   = 1
		kvHeads = 1
		headDim = 64
		bm      = 32
	)
	rng := rand.New(rand.NewSource(14606))
	q := make([]float32, agents*heads*headDim)
	for i := range q {
		q[i] = float32(rng.NormFloat64() * 0.25)
	}
	prefK := make([]float32, prefLen*kvHeads*headDim)
	prefV := make([]float32, prefLen*kvHeads*headDim)
	for i := range prefK {
		prefK[i] = float32(rng.NormFloat64() * 0.25)
		prefV[i] = float32(rng.NormFloat64() * 0.25)
	}
	sufK := make([]float32, agents*sufLen*kvHeads*headDim)
	sufV := make([]float32, agents*sufLen*kvHeads*headDim)
	for i := range sufK {
		sufK[i] = float32(rng.NormFloat64() * 0.25)
		sufV[i] = float32(rng.NormFloat64() * 0.25)
	}
	qSuf, err := QuantizeCascadeSuffixKV(CascadeSuffixFP8E4M3, agents, sufLen, kvHeads, headDim, sufK, sufV)
	if err != nil {
		b.Fatalf("QuantizeCascadeSuffixKV: %v", err)
	}
	sched, err := PlanCascade2D(Cascade2DConfig{
		ConcurrentAgents: agents,
		PrefixTokens:     prefLen,
		SuffixTokens:     sufLen,
		NumHeads:         heads,
		NumKVHeads:       kvHeads,
		HeadDim:          headDim,
		QueryTileBM:      bm,
		SuffixFormat:     CascadeSuffixFP8E4M3,
	})
	if err != nil {
		b.Fatalf("PlanCascade2D: %v", err)
	}
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out, err := Cascade2DAttendCPU(q, prefK, prefV, qSuf, agents, prefLen, sufLen, heads, kvHeads, headDim, bm, scale)
		if err != nil {
			b.Fatalf("Cascade2DAttendCPU: %v", err)
		}
		if len(out) != agents*heads*headDim {
			b.Fatalf("unexpected out len %d", len(out))
		}
	}
	b.ReportMetric(float64(agents), "queries/op")
	b.ReportMetric(float64(sched.TiledPrefixHBMReads), "prefix_hbm_reads/op")
}
