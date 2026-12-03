package model

import "testing"

func TestAssessModelFit_TypedVerdicts(t *testing.T) {
	t.Run("fits_vram", func(t *testing.T) {
		got, err := AssessModelFit(ModelAssessmentInput{
			ModelID:            "qwen3.8-30b-a3b",
			Supported:          true,
			RequestedContext:   8192,
			MaxModelContext:    32768,
			AvailableVRAMBytes: 24 << 30,
			Placement:          "gpu0",
			Memory: MemoryBreakdown{
				WeightsBytes:   16 << 30,
				KVCacheBytes:   2 << 30,
				WorkspaceBytes: 512 << 20,
				OverheadBytes:  256 << 20,
			},
		})
		if err != nil {
			t.Fatalf("AssessModelFit failed: %v", err)
		}
		if !got.IsFit() || got.Verdict != AssessmentFits {
			t.Fatalf("expected Fits, got %+v", got)
		}
		if got.ServedContext != 8192 || got.DeficitBytes != 0 || got.LimitingResource != ResourceNone {
			t.Fatalf("unexpected fit fields: %+v", got)
		}
	})

	t.Run("does_not_fit_vram_deficit", func(t *testing.T) {
		got, err := AssessModelFit(ModelAssessmentInput{
			ModelID:            "qwen3.8-70b",
			Supported:          true,
			RequestedContext:   4096,
			MaxModelContext:    32768,
			AvailableVRAMBytes: 24 << 30,
			Placement:          "gpu0",
			Memory: MemoryBreakdown{
				WeightsBytes: 25 << 30,
				KVCacheBytes: 1 << 30,
			},
		})
		if err != nil {
			t.Fatalf("AssessModelFit failed: %v", err)
		}
		if got.IsFit() || got.Verdict != AssessmentDoesNotFit {
			t.Fatalf("expected DoesNotFit, got %+v", got)
		}
		if got.LimitingResource != ResourceVRAM || got.DeficitBytes != (2<<30) {
			t.Fatalf("expected vram deficit 2GiB, got %+v", got)
		}
	})

	t.Run("does_not_fit_ram_and_context", func(t *testing.T) {
		ramFail, err := AssessModelFit(ModelAssessmentInput{
			ModelID:           "cpu-model",
			Supported:         true,
			RequestedContext:  2048,
			AvailableRAMBytes: 8 << 30,
			Placement:         "cpu",
			Memory:            MemoryBreakdown{WeightsBytes: 10 << 30},
		})
		if err != nil {
			t.Fatalf("AssessModelFit failed: %v", err)
		}
		if ramFail.Verdict != AssessmentDoesNotFit || ramFail.LimitingResource != ResourceRAM || ramFail.DeficitBytes != (2<<30) {
			t.Fatalf("unexpected ram fail: %+v", ramFail)
		}

		ctxFail, err := AssessModelFit(ModelAssessmentInput{
			ModelID:          "ctx-model",
			Supported:        true,
			RequestedContext: 65536,
			MaxModelContext:  32768,
		})
		if err != nil {
			t.Fatalf("AssessModelFit failed: %v", err)
		}
		if ctxFail.Verdict != AssessmentDoesNotFit || ctxFail.LimitingResource != ResourceContext {
			t.Fatalf("unexpected context fail: %+v", ctxFail)
		}
	})

	t.Run("unsupported", func(t *testing.T) {
		got, err := AssessModelFit(ModelAssessmentInput{
			ModelID:           "unknown-arch",
			Supported:         false,
			UnsupportedReason: "missing kernel",
		})
		if err != nil {
			t.Fatalf("AssessModelFit failed: %v", err)
		}
		if got.Verdict != AssessmentUnsupported || got.LimitingResource != ResourceUnsupported || got.Reason != "missing kernel" {
			t.Fatalf("unexpected unsupported assessment: %+v", got)
		}
	})
}

func TestAssessModelFit_RejectsNegativeInputs(t *testing.T) {
	if _, err := AssessModelFit(ModelAssessmentInput{RequestedContext: -1}); err == nil {
		t.Fatalf("expected error for negative RequestedContext")
	}
	if _, err := AssessModelFit(ModelAssessmentInput{AvailableVRAMBytes: -1}); err == nil {
		t.Fatalf("expected error for negative AvailableVRAMBytes")
	}
	if _, err := AssessModelFit(ModelAssessmentInput{Memory: MemoryBreakdown{WeightsBytes: -1}}); err == nil {
		t.Fatalf("expected error for negative WeightsBytes")
	}
}
