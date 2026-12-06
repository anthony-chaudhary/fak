package engine

import (
	"testing"
	"time"
)

type stubKVQuantBackend struct {
	compressed bool
}

func (s *stubKVQuantBackend) QuantizeKV(string, KVPrecision, KVPrecision) error {
	return nil
}

func (s *stubKVQuantBackend) CompressColdKV(string, KVColdCodec) error {
	s.compressed = true
	return nil
}

func TestKVQuantizationThresholdsDefaultsAndEnvOverrides(t *testing.T) {
	t.Run("defaults", func(t *testing.T) {
		t.Setenv(envEngineKVDemotePressure, "")
		t.Setenv(envEngineKVPromotePressure, "")
		got := DefaultKVQuantizationThresholds()
		if got.DemotePressure != defaultKVDemotePressure {
			t.Fatalf("DemotePressure = %v, want %v", got.DemotePressure, defaultKVDemotePressure)
		}
		if got.PromotePressure != defaultKVPromotePressure {
			t.Fatalf("PromotePressure = %v, want %v", got.PromotePressure, defaultKVPromotePressure)
		}
	})

	t.Run("env_overrides", func(t *testing.T) {
		t.Setenv(envEngineKVDemotePressure, "0.85")
		t.Setenv(envEngineKVPromotePressure, "0.55")
		got := DefaultKVQuantizationThresholds()
		if got.DemotePressure != 0.85 || got.PromotePressure != 0.55 {
			t.Fatalf("got %+v, want demote=0.85 promote=0.55", got)
		}
	})

	t.Run("invalid_env_falls_back", func(t *testing.T) {
		t.Setenv(envEngineKVDemotePressure, "1.5")
		t.Setenv(envEngineKVPromotePressure, "-0.1")
		got := DefaultKVQuantizationThresholds()
		if got.DemotePressure != defaultKVDemotePressure || got.PromotePressure != defaultKVPromotePressure {
			t.Fatalf("got %+v, want defaults", got)
		}
	})

	t.Run("promote_clamped_below_demote", func(t *testing.T) {
		t.Setenv(envEngineKVDemotePressure, "0.60")
		t.Setenv(envEngineKVPromotePressure, "")
		got := DefaultKVQuantizationThresholds()
		if got.DemotePressure != 0.60 || got.PromotePressure >= got.DemotePressure {
			t.Fatalf("expected PromotePressure < DemotePressure, got %+v", got)
		}
	})
}

func TestKVColdAfterDefaultAndEnvOverride(t *testing.T) {
	t.Setenv(envEngineKVColdAfter, "")
	if got := defaultKVColdAfterDuration(); got != defaultKVColdAfter {
		t.Fatalf("got %v, want %v", got, defaultKVColdAfter)
	}

	t.Setenv(envEngineKVColdAfter, "2m")
	if got := defaultKVColdAfterDuration(); got != 2*time.Minute {
		t.Fatalf("got %v, want 2m", got)
	}

	now := time.Unix(1000, 0)
	backend := &stubKVQuantBackend{}
	span := KVQuantizationSpan{
		ID:         "span-1",
		FP16Bytes:  1024,
		LastAccess: now.Add(-3 * time.Minute),
		State: KVQuantizationState{
			Precision: KVPrecisionINT8,
			Eligible:  true,
		},
	}
	out := ApplyKVQuantization(now, 0.80, span, KVQuantizationOptions{
		EnableColdCompression: true,
	}, backend)
	if !backend.compressed || out.Candidate.ColdCodec != KVColdCodecSequence {
		t.Fatalf("expected cold compression after 2m override, got %+v", out)
	}
}
