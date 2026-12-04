package model

import (
	"testing"
)

func TestGLM5ClampedSwigluZeroLimit(t *testing.T) {
	x := []float32{1, 1, 1, 1}
	gateW := make([]float32, 16)
	upW := make([]float32, 16)
	downW := make([]float32, 16)
	for i := range gateW {
		gateW[i] = 0.5
		upW[i] = 0.5
		downW[i] = 0.5
	}
	dims := glm5NextDimsFromCfg(Config{GLM5Next: true, HiddenSize: 4, IntermediateSize: 4, SwigluLimit: 0})
	out := glm5ClampedSwiglu(x, gateW, upW, downW, dims.inter, dims.hidden, dims.swigluLimit)
	nonZero := false
	for _, v := range out {
		if v != 0 {
			nonZero = true
			break
		}
	}
	if !nonZero {
		t.Fatalf("glm5ClampedSwiglu returned all zeros with SwigluLimit=0: %v", out)
	}
}

func TestKVCacheTruncateSideCaches(t *testing.T) {
	t.Run("glm", func(t *testing.T) {
		cfg := Config{
			ModelType:     "deepseek2",
			NumLayers:     1,
			NumHeads:      2,
			NumKVHeads:    2,
			HeadDim:       4,
			QKNopeHeadDim: 2,
			QKRopeHeadDim: 2,
			VHeadDim:      4,
			IndexHeadDim:  4,
		}
		kv := NewKVCache(cfg)
		if kv.glm == nil {
			t.Fatal("expected non-nil glm side cache")
		}
		kStride := glmDsaAttentionKStride(cfg)
		vStride := glmDsaAttentionVStride(cfg)
		idxStride := cfg.IndexHeadDim
		kv.pos = []int{0, 1, 2, 3}
		kv.glm.K[0] = make([]float32, 4*kStride)
		kv.glm.Kraw[0] = make([]float32, 4*kStride)
		kv.glm.V[0] = make([]float32, 4*vStride)
		kv.glm.IndexK[0] = make([]float64, 4*idxStride)
		kv.glm.IndexKraw[0] = make([]float64, 4*idxStride)
		kv.Truncate(2)
		if len(kv.pos) != 2 {
			t.Fatalf("pos len = %d, want 2", len(kv.pos))
		}
		if got := len(kv.glm.K[0]); got != 2*kStride {
			t.Fatalf("glm.K[0] len = %d, want %d", got, 2*kStride)
		}
		if got := len(kv.glm.Kraw[0]); got != 2*kStride {
			t.Fatalf("glm.Kraw[0] len = %d, want %d", got, 2*kStride)
		}
		if got := len(kv.glm.V[0]); got != 2*vStride {
			t.Fatalf("glm.V[0] len = %d, want %d", got, 2*vStride)
		}
		if got := len(kv.glm.IndexK[0]); got != 2*idxStride {
			t.Fatalf("glm.IndexK[0] len = %d, want %d", got, 2*idxStride)
		}
		if got := len(kv.glm.IndexKraw[0]); got != 2*idxStride {
			t.Fatalf("glm.IndexKraw[0] len = %d, want %d", got, 2*idxStride)
		}
	})

	t.Run("msa", func(t *testing.T) {
		cfg := Config{
			ModelType:    "minimax",
			LayerTypes:   []string{"minimax_m3_sparse"},
			NumLayers:    1,
			NumHeads:     1,
			NumKVHeads:   1,
			HeadDim:      4,
			IndexHeadDim: 4,
		}
		kv := NewKVCache(cfg)
		if kv.msa == nil {
			t.Fatal("expected non-nil msa side cache")
		}
		idxStride := cfg.IndexHeadDim
		kv.pos = []int{0, 1, 2, 3}
		kv.msa.IndexK[0] = make([]float32, 4*idxStride)
		kv.msa.IndexKraw[0] = make([]float32, 4*idxStride)
		kv.Truncate(2)
		if got := len(kv.msa.IndexK[0]); got != 2*idxStride {
			t.Fatalf("msa.IndexK[0] len = %d, want %d", got, 2*idxStride)
		}
		if got := len(kv.msa.IndexKraw[0]); got != 2*idxStride {
			t.Fatalf("msa.IndexKraw[0] len = %d, want %d", got, 2*idxStride)
		}
	})

	t.Run("msa2", func(t *testing.T) {
		cfg := Config{
			ModelType:    "minimax",
			UseMSA2:      true,
			NumLayers:    1,
			NumHeads:     1,
			NumKVHeads:   1,
			HeadDim:      4,
			IndexHeadDim: 4,
		}
		kv := NewKVCache(cfg)
		if kv.msa2 == nil {
			t.Fatal("expected non-nil msa2 side cache")
		}
		hd := cfg.HeadDim
		idxStride := cfg.IndexHeadDim
		kv.pos = []int{0, 1, 2, 3}
		kv.msa2.C[0] = make([]float32, 4*hd)
		kv.msa2.Craw[0] = make([]float32, 4*hd)
		kv.msa2.IndexK[0] = make([]float32, 4*idxStride)
		kv.msa2.IndexKraw[0] = make([]float32, 4*idxStride)
		kv.msa2.IndexKComp[0] = make([]float32, 2*idxStride)
		kv.Truncate(2)
		if got := len(kv.msa2.C[0]); got != 2*hd {
			t.Fatalf("msa2.C[0] len = %d, want %d", got, 2*hd)
		}
		if got := len(kv.msa2.Craw[0]); got != 2*hd {
			t.Fatalf("msa2.Craw[0] len = %d, want %d", got, 2*hd)
		}
		if got := len(kv.msa2.IndexK[0]); got != 2*idxStride {
			t.Fatalf("msa2.IndexK[0] len = %d, want %d", got, 2*idxStride)
		}
		if got := len(kv.msa2.IndexKraw[0]); got != 2*idxStride {
			t.Fatalf("msa2.IndexKraw[0] len = %d, want %d", got, 2*idxStride)
		}
		if kv.msa2.IndexKComp[0] != nil {
			t.Fatalf("msa2.IndexKComp[0] = %v, want nil", kv.msa2.IndexKComp[0])
		}
	})
}

func TestKVQ8NonMultiple32Stride(t *testing.T) {
	cfg := Config{
		NumLayers:  1,
		NumHeads:   1,
		NumKVHeads: 1,
		HeadDim:    16,
	}
	kv := NewKVCacheWithPrecision(cfg, KVPrecisionQ8_0)
	row0 := make([]float32, 16)
	row1 := make([]float32, 16)
	row2 := make([]float32, 16)
	for i := 0; i < 16; i++ {
		row0[i] = 1.0
		row1[i] = 100.0
		row2[i] = 1000.0
	}
	kv.kQ8[0].appendRow(row0)
	kv.kQ8[0].appendRow(row1)
	kv.kQ8[0].appendRow(row2)

	got := make([]float32, 16)
	kv.kQ8[0].decodeRowInto(got, 1)
	if got[0] < 90 || got[0] > 110 {
		t.Fatalf("decodeRowInto row 1 = %v, want ~100", got[0])
	}
	rangeDst := make([]float32, 8)
	kv.kQ8[0].decodeRangeInto(rangeDst, 2, 4, 8)
	if rangeDst[0] < 900 || rangeDst[0] > 1100 {
		t.Fatalf("decodeRangeInto row 2 = %v, want ~1000", rangeDst[0])
	}
	kv.kQ8[0].dropSpan(0, 1)
	kv.kQ8[0].decodeRowInto(got, 1)
	if got[0] < 900 || got[0] > 1100 {
		t.Fatalf("after dropSpan row 1 = %v, want ~1000", got[0])
	}
	kv.kQ8[0].truncate(1)
	if len(kv.kQ8[0].scales) != 1 {
		t.Fatalf("after truncate(1) scales len = %d, want 1", len(kv.kQ8[0].scales))
	}
}
