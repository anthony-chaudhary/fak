package quality

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/logitoracle"
)

// fak-test:runtime fast est=5ms lane=default
func TestFlipCurveToMetricComparisons(t *testing.T) {
	flips := []logitoracle.PositionFlip{
		{Position: 0, ServedToken: 1, RefArgmaxToken: 1, LogPRefArgmax: -0.1, LogPServed: -0.1},
		{Position: 1, ServedToken: 2, RefArgmaxToken: 1, LogPRefArgmax: -0.1, LogPServed: -0.8},
	}
	cfg := logitoracle.FlipGateConfig{
		Rungs:      []float64{0.5, 1.0},
		LambdaUp:   []float64{0.5, 0.5},
		QMax:       0.6,
		Multiplier: 1.0,
		Delta:      0.05,
	}
	rep, err := logitoracle.EvaluateFlipCurve(flips, cfg)
	if err != nil {
		t.Fatal(err)
	}
	ev := Evidence{
		CaseID: "flipcurve-test",
		Provenance: EvidenceProvenance{
			Model:     "Qwen3.8-4B",
			Tokenizer: "qwen3.8",
			Engine:    "fak-native",
			Oracle:    "flipcurve",
			Revision:  "rev1",
			Baseline:  "ref",
		},
	}
	comps := FlipCurveToMetricComparisons(rep, "Qwen3.8-4B", "default", TierPR, 0.1, ev)
	dec, err := ControlMultiplicity(MultiplicityPolicy{
		Alpha:      0.05,
		Correction: CorrectionHolm,
		Primary:    []string{"flip_rung_0.50", "flip_rung_1.00"},
	}, comps)
	if err != nil {
		t.Fatal(err)
	}
	if !dec.Pass {
		t.Fatalf("expected multiplicity pass, got blocks=%v refusals=%v", dec.Blocks, dec.Refusals)
	}
}
