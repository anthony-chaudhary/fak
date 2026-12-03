package mtpeval

import (
	"errors"
	"testing"
)

func TestB12ToleranceTierNeverClaimsLossless(t *testing.T) {
	cfg := EvalConfig{
		Tier: TierSimilarNotLossless,
		PerWidthGoldens: map[int]WidthGolden{
			8: {
				Width:           8,
				Tokens:          []int{10, 20, 30, 40, 50},
				MaxMismatchRate: 0.25,
				MaxAbsLogitDiff: 0.05,
			},
		},
	}

	// Even with 100% token match and 0 logit diff, tolerance tier must never
	// emit a lossless claim.
	res, err := Evaluate(cfg, 8, []int{10, 20, 30, 40, 50}, 0.0)
	if err != nil {
		t.Fatalf("Evaluate: %v", err)
	}
	if !res.Passed {
		t.Fatalf("Passed = false, want true")
	}
	if res.Label != SimilarNotLosslessLabel {
		t.Fatalf("Label = %q, want %q", res.Label, SimilarNotLosslessLabel)
	}
	if res.Lossless || CanClaimLossless(res) {
		t.Fatalf("tolerance-tier result must never claim lossless: %+v", res)
	}

	// Within priced tolerance (1/5 = 0.20 <= 0.25) still passes with same label.
	res2, err := Evaluate(cfg, 8, []int{10, 20, 99, 40, 50}, 0.03)
	if err != nil {
		t.Fatalf("Evaluate within tolerance: %v", err)
	}
	if !res2.Passed || res2.Label != SimilarNotLosslessLabel || CanClaimLossless(res2) {
		t.Fatalf("unexpected tolerance-tier result: %+v", res2)
	}

	// Exceeding logit diff fails the tolerance tier.
	res3, err := Evaluate(cfg, 8, []int{10, 20, 30, 40, 50}, 0.10)
	if err != nil {
		t.Fatalf("Evaluate over logit diff: %v", err)
	}
	if res3.Passed {
		t.Fatalf("expected failure when logit diff exceeds MaxAbsLogitDiff: %+v", res3)
	}
}

func TestB12ExactGateRequiresZeroMismatch(t *testing.T) {
	cfg := EvalConfig{
		Tier: TierExactLossless,
		PerWidthGoldens: map[int]WidthGolden{
			4: {Width: 4, Tokens: []int{1, 2, 3, 4}},
		},
	}

	passRes, err := Evaluate(cfg, 4, []int{1, 2, 3, 4}, 0)
	if err != nil {
		t.Fatalf("Evaluate exact pass: %v", err)
	}
	if !CanClaimLossless(passRes) || passRes.Label != LosslessLabel {
		t.Fatalf("exact pass should claim lossless: %+v", passRes)
	}

	failRes, err := Evaluate(cfg, 4, []int{1, 2, 9, 4}, 0)
	if err != nil {
		t.Fatalf("Evaluate exact fail: %v", err)
	}
	if failRes.Passed || CanClaimLossless(failRes) {
		t.Fatalf("exact gate must fail on single token mismatch: %+v", failRes)
	}
}

func TestB12MissingWidthGoldenErrors(t *testing.T) {
	cfg := EvalConfig{
		Tier:            TierSimilarNotLossless,
		PerWidthGoldens: map[int]WidthGolden{},
	}
	_, err := Evaluate(cfg, 16, []int{1, 2}, 0)
	if !errors.Is(err, ErrMissingWidthGolden) {
		t.Fatalf("Evaluate missing width = %v, want ErrMissingWidthGolden", err)
	}
}
