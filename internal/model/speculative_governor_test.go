// fak-test:runtime fast est=1s lane=default
package model

import (
	"testing"
	"time"
)

func TestSpeculativeGovernorMultiModel(t *testing.T) {
	families := []struct {
		name string
		cfg  SpeculativeGovernorConfig
	}{
		{
			name: "qwen38_mtp",
			cfg:  DefaultSpeculativeGovernorConfig(),
		},
		{
			name: "inkling2_dspark",
			cfg: SpeculativeGovernorConfig{
				MaxDepth:             6,
				ColdStartDepth:       3,
				AlphaEMA:             0.2,
				HysteresisSteps:      2,
				ProbeInterval:        5,
				SpeedupThresholdHigh: 1.25,
				SpeedupThresholdLow:  1.05,
				TargetOnlyThreshold:  1.00,
				MinAcceptanceRate:    0.35,
			},
		},
	}

	for _, fam := range families {
		t.Run(fam.name, func(t *testing.T) {
			gov, err := NewSpeculativeDepthGovernor(fam.cfg)
			if err != nil {
				t.Fatalf("NewSpeculativeDepthGovernor: %v", err)
			}
			var _ SpeculativeGovernor = gov
			if gov.CurrentDepth() != fam.cfg.ColdStartDepth {
				t.Fatalf("initial depth=%d, want %d", gov.CurrentDepth(), fam.cfg.ColdStartDepth)
			}

			for i := 0; i < fam.cfg.HysteresisSteps; i++ {
				gov.ObserveStep(SpeculativeStepObservation{
					ProposedTokens: gov.CurrentDepth(),
					AcceptedTokens: gov.CurrentDepth(),
					StepLatency:    10 * time.Millisecond,
					TargetLatency:  8 * time.Millisecond,
				})
			}
			if gov.CurrentDepth() <= fam.cfg.ColdStartDepth {
				t.Fatalf("expected depth ramp up from %d, got %d", fam.cfg.ColdStartDepth, gov.CurrentDepth())
			}

			gov.Engage()
			if !gov.IsEngaged() || gov.CurrentDepth() != 0 {
				t.Fatalf("expected engaged governor to force depth 0, got engaged=%v depth=%d", gov.IsEngaged(), gov.CurrentDepth())
			}
			gov.Disengage()
			if gov.IsEngaged() {
				t.Fatal("expected disengaged governor")
			}
		})
	}
}
