package model

import (
	"math"
	"testing"
)

func TestMiniMaxM4DevicePlanWorkspaceAndPDL(t *testing.T) {
	cfg := Config{
		ModelType:           "minimax_m4",
		UseMSA2:             true,
		NumLayers:           8,
		NumHeads:            16,
		HeadDim:             256,
		IndexHeadDim:        64,
		IndexBlockSize:      64,
		IndexCompressFactor: 4,
	}

	t.Run("default_pdl_off_zero_sync", func(t *testing.T) {
		t.Setenv("FAK_M4_PDL", "")
		plan := NewM4DevicePlan(cfg, 4096)
		if plan.PDLEnabled {
			t.Fatalf("PDLEnabled = true, want false by default")
		}
		if !plan.ZeroSync {
			t.Fatalf("ZeroSync = false, want true")
		}
		if plan.WorkspaceBytes <= 0 {
			t.Fatalf("WorkspaceBytes = %d, want > 0", plan.WorkspaceBytes)
		}
		wantShared := int64(8) * 4096 * 256 * 4
		if plan.SharedKVBytes != wantShared {
			t.Fatalf("SharedKVBytes = %d, want %d", plan.SharedKVBytes, wantShared)
		}
		if plan.MaxBlocks != 64 {
			t.Fatalf("MaxBlocks = %d, want 64", plan.MaxBlocks)
		}
	})

	t.Run("pdl_opt_in", func(t *testing.T) {
		t.Setenv("FAK_M4_PDL", "1")
		plan := NewM4DevicePlan(cfg, 1024)
		if !plan.PDLEnabled {
			t.Fatalf("PDLEnabled = false with FAK_M4_PDL=1, want true")
		}
	})
}

func TestMiniMaxM4DevicePackMSA2ScoreIDOrdering(t *testing.T) {
	scores := []float32{
		float32(math.Inf(-1)),
		-100.0,
		-1.5,
		-0.0625,
		0.0,
		0.0625,
		1.5,
		100.0,
		float32(math.Inf(1)),
	}
	for i := 1; i < len(scores); i++ {
		pLo := PackMSA2ScoreID(scores[i-1], 65535)
		pHi := PackMSA2ScoreID(scores[i], 0)
		if pLo >= pHi {
			t.Fatalf("order violation: score[%d]=%v (%#08x) >= score[%d]=%v (%#08x)",
				i-1, scores[i-1], pLo, i, scores[i], pHi)
		}
	}

	for _, bid := range []uint16{0, 1, 1024, 65535} {
		p := PackMSA2ScoreID(3.25, bid)
		gotScore, gotBID := UnpackMSA2ScoreID(p)
		if gotBID != bid {
			t.Fatalf("UnpackMSA2ScoreID blockID = %d, want %d", gotBID, bid)
		}
		if math.Abs(float64(gotScore-3.25)) > 1e-3 {
			t.Fatalf("UnpackMSA2ScoreID score = %v, want ~3.25", gotScore)
		}
	}
}

func TestMiniMaxM4DeviceSpeculativeOnlineSoftmax(t *testing.T) {
	t.Run("speculative_hit_zero_fallbacks", func(t *testing.T) {
		scores := make([]float32, 192)
		for i := range scores {
			scores[i] = float32(192-i) * 0.05
		}
		ref := append([]float32(nil), scores...)
		softmaxInPlace(ref)

		got, fallbacks := SpeculativeOnlineSoftmax(scores, 64)
		if fallbacks != 0 {
			t.Fatalf("fallbacks = %d, want 0", fallbacks)
		}
		for i := range ref {
			if diff := math.Abs(float64(got[i] - ref[i])); diff > 1e-5 {
				t.Fatalf("idx %d: got=%v ref=%v diff=%g > 1e-5", i, got[i], ref[i], diff)
			}
		}
	})

	t.Run("speculative_fallback_exact_rescaling", func(t *testing.T) {
		scores := make([]float32, 192)
		for i := range scores {
			scores[i] = float32(i) * 0.05
		}
		ref := append([]float32(nil), scores...)
		softmaxInPlace(ref)

		got, fallbacks := SpeculativeOnlineSoftmax(scores, 64)
		if fallbacks != 2 {
			t.Fatalf("fallbacks = %d, want 2", fallbacks)
		}
		for i := range ref {
			if diff := math.Abs(float64(got[i] - ref[i])); diff > 1e-5 {
				t.Fatalf("idx %d: got=%v ref=%v diff=%g > 1e-5", i, got[i], ref[i], diff)
			}
		}
	})
}
