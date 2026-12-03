package mtpbench

import (
	"errors"
	"math"
	"testing"
)

func TestB5ServedDepthSpecAndLedger(t *testing.T) {
	t.Run("refuses_unadvertised_decoder", func(t *testing.T) {
		_, err := ResolveServedDepthSpec(ServedDepthSpec{
			RequestedDepth:     4,
			RequestedDecoder:   "dflash2",
			AdvertisedDecoders: []string{"mtp", "serial"},
			MaxSupportedDepth:  4,
			RefuseUnadvertised: true,
		})
		if !errors.Is(err, ErrUnadvertisedDecoder) {
			t.Fatalf("err = %v, want ErrUnadvertisedDecoder", err)
		}
	})

	t.Run("clamps_with_reasons_and_keys_ledger_on_effective_depth", func(t *testing.T) {
		dec, err := ResolveServedDepthSpec(ServedDepthSpec{
			RequestedDepth:     8,
			RequestedDecoder:   "mtp",
			AdvertisedDecoders: []string{"mtp"},
			MaxSupportedDepth:  4,
			RefuseUnadvertised: true,
		})
		if err != nil {
			t.Fatalf("ResolveServedDepthSpec failed: %v", err)
		}
		if !dec.Clamped || dec.EffectiveDepth != 4 {
			t.Fatalf("decision = %+v, want EffectiveDepth=4 Clamped=true", dec)
		}
		if len(dec.ClampReasons) == 0 || dec.ClampReasons[0] != "exceeds_max_supported_depth" {
			t.Fatalf("clamp reasons = %v, want [exceeds_max_supported_depth]", dec.ClampReasons)
		}

		ledger := NewServedDepthLedger()
		ledger.Record(ServedDepthRow{Decision: dec, TokensPerSecond: 42.5})
		if len(ledger.RowsByEffectiveDepth[8]) != 0 {
			t.Fatalf("clamped run must not be keyed under requested depth 8")
		}
		if len(ledger.RowsByEffectiveDepth[4]) != 1 {
			t.Fatalf("expected 1 row keyed under effective depth 4, got %d", len(ledger.RowsByEffectiveDepth[4]))
		}
	})
}

func TestB26LaunchCensusByWindowDifferencing(t *testing.T) {
	// Fixed prefill overhead: 20 command buffers, 1 decode step, 1 verify op.
	// Steady-state decode: 2 command buffers/tok, 0.25 decode steps/tok, 0.5 verify ops/tok.
	shortObs := Observation{
		Receipt: &NativeReceipt{
			CommandBuffers:               20 + 64*2,
			TargetDecodeSteps:            1 + 16,
			TargetVerificationOperations: 1 + 32,
		},
	}
	longObs := Observation{
		Receipt: &NativeReceipt{
			CommandBuffers:               20 + 128*2,
			TargetDecodeSteps:            1 + 32,
			TargetVerificationOperations: 1 + 64,
		},
	}

	shortWin, err := WindowLaunchCountersFromObservation(64, shortObs)
	if err != nil {
		t.Fatalf("short WindowLaunchCountersFromObservation failed: %v", err)
	}
	longWin, err := WindowLaunchCountersFromObservation(128, longObs)
	if err != nil {
		t.Fatalf("long WindowLaunchCountersFromObservation failed: %v", err)
	}

	census, err := ComputeLaunchCensusByWindowDifferencing(shortWin, longWin)
	if err != nil {
		t.Fatalf("ComputeLaunchCensusByWindowDifferencing failed: %v", err)
	}
	if census.DeltaTokens != 64 || census.DeltaCommandBuffers != 128 {
		t.Fatalf("census = %+v, want DeltaTokens=64 DeltaCommandBuffers=128", census)
	}
	if math.Abs(census.CommandBuffersPerToken-2.0) > 1e-9 {
		t.Fatalf("CommandBuffersPerToken = %v, want 2.0", census.CommandBuffersPerToken)
	}
	if math.Abs(census.TargetDecodeStepsPerToken-0.25) > 1e-9 {
		t.Fatalf("TargetDecodeStepsPerToken = %v, want 0.25", census.TargetDecodeStepsPerToken)
	}
	if math.Abs(census.TargetVerificationOpsPerToken-0.5) > 1e-9 {
		t.Fatalf("TargetVerificationOpsPerToken = %v, want 0.5", census.TargetVerificationOpsPerToken)
	}
}
