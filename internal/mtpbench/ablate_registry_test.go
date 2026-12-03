package mtpbench

import (
	"errors"
	"math"
	"testing"
)

func TestB15AblationRegistryLeaveOneOutNPlusOne(t *testing.T) {
	reg := NewAblationRegistry()
	switches := []OptimizationSwitch{
		{
			ID:             "fused_resnorm",
			EnvVar:         "FAK_FUSED_RESNORM",
			Description:    "Fused residual add + RMSNorm kernel",
			DefaultEnabled: true,
			Exactness:      ExactnessNumericallyEquivalent,
		},
		{
			ID:             "verify_slices",
			EnvVar:         "FAK_VERIFY_SLICES",
			Description:    "Batched speculative verification slices",
			DefaultEnabled: true,
			Exactness:      ExactnessBitExact,
		},
		{
			ID:             "draft_spec_cache",
			EnvVar:         "FAK_DRAFT_SPEC_CACHE",
			Description:    "Approximate draft KV reuse",
			DefaultEnabled: true,
			Exactness:      ExactnessApproximate,
		},
	}
	for _, sw := range switches {
		if err := reg.Register(sw); err != nil {
			t.Fatalf("Register(%s) failed: %v", sw.ID, err)
		}
	}

	arms, err := reg.BuildLeaveOneOutArms()
	if err != nil {
		t.Fatalf("BuildLeaveOneOutArms failed: %v", err)
	}
	if len(arms) != len(switches)+1 {
		t.Fatalf("got %d arms, want %d (N+1)", len(arms), len(switches)+1)
	}
	if arms[0].Name != "all_on" || arms[0].DisabledID != "" {
		t.Fatalf("first arm = %+v, want all_on", arms[0])
	}
	if arms[1].EnvOverrides["FAK_FUSED_RESNORM"] != "0" || arms[1].EnvOverrides["FAK_VERIFY_SLICES"] != "1" {
		t.Fatalf("unexpected leave-one-out env overrides in arm[1]: %+v", arms[1].EnvOverrides)
	}
	if arms[1].Exactness != ExactnessNumericallyEquivalent {
		t.Fatalf("arm[1].Exactness = %q, want numerically_equivalent", arms[1].Exactness)
	}

	results := []AblationArmResult{
		{Arm: arms[0], WindowTokensPerSec: 120.0},
		{Arm: arms[1], WindowTokensPerSec: 100.0}, // fused_resnorm gave +20 tok/s (+20%)
		{Arm: arms[2], WindowTokensPerSec: 80.0},  // verify_slices gave +40 tok/s (+50%)
		{Arm: arms[3], WindowTokensPerSec: 125.0}, // draft_spec_cache hurt by -5 tok/s (-4%)
	}
	deltas, err := ComputeLeaveOneOutAttribution(results)
	if err != nil {
		t.Fatalf("ComputeLeaveOneOutAttribution failed: %v", err)
	}
	if len(deltas) != 3 {
		t.Fatalf("got %d deltas, want 3", len(deltas))
	}
	if math.Abs(deltas[0].GainPct-20.0) > 1e-9 {
		t.Fatalf("fused_resnorm GainPct = %v, want 20.0", deltas[0].GainPct)
	}
	if deltas[2].DeltaTokPerSec >= 0 {
		t.Fatalf("expected negative delta for hurting optimization, got %v", deltas[2].DeltaTokPerSec)
	}
}

func TestB15AblationRegistryValidation(t *testing.T) {
	reg := NewAblationRegistry()
	err := reg.Register(OptimizationSwitch{
		ID:        "bad_exactness",
		EnvVar:    "FAK_BAD",
		Exactness: ExactnessClass("magic"),
	})
	if !errors.Is(err, ErrInvalidSwitch) {
		t.Fatalf("err = %v, want ErrInvalidSwitch", err)
	}

	valid := OptimizationSwitch{
		ID:        "fused_resnorm",
		EnvVar:    "FAK_FUSED_RESNORM",
		Exactness: ExactnessBitExact,
	}
	if err := reg.Register(valid); err != nil {
		t.Fatalf("Register failed: %v", err)
	}
	if err := reg.Register(valid); !errors.Is(err, ErrDuplicateSwitch) {
		t.Fatalf("duplicate err = %v, want ErrDuplicateSwitch", err)
	}
}
