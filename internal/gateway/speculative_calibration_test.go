package gateway

import (
	"errors"
	"testing"
)

func TestSpeculativeCalibrationWitness(t *testing.T) {

	targetLogits := [][]float32{
		{0.1, 5.0, 0.2, -1.0, 0.5}, // argmax = 1
		{1.0, 0.2, 8.0, 0.5, 0.1},  // argmax = 2
		{0.0, 0.1, 0.2, 6.0, 0.3},  // argmax = 3
		{10.0, 1.0, 0.5, 0.2, 0.1}, // argmax = 0
	}

	draftTokens := []int{1, 2, 0, 0}
	draftProbs := []float32{0.9, 0.9, 0.9, 0.9}

	greedyRec, err := EvaluateSpeculativeAcceptance(targetLogits, draftTokens, draftProbs, SpecAcceptGreedy, 0)
	if err != nil {
		t.Fatalf("greedy evaluation failed: %v", err)
	}
	if greedyRec.AcceptedTokens != 2 {
		t.Fatalf("expected 2 accepted tokens for greedy, got %d", greedyRec.AcceptedTokens)
	}
	if greedyRec.IsSyntheticCalibration {
		t.Fatal("greedy arm should not be synthetic calibration")
	}
	if !greedyRec.QualityClaimAllowed {
		t.Fatal("greedy arm should be allowed for quality claims")
	}
	if err := CertifyQualityClaim(greedyRec); err != nil {
		t.Fatalf("certify greedy quality failed: %v", err)
	}

	syntheticRate := 0.75
	synthRec, err := EvaluateSpeculativeAcceptance(targetLogits, draftTokens, draftProbs, SpecAcceptSynthetic, syntheticRate)
	if err != nil {
		t.Fatalf("synthetic evaluation failed: %v", err)
	}
	if !synthRec.IsSyntheticCalibration {
		t.Fatal("expected IsSyntheticCalibration = true for synthetic arm")
	}
	if synthRec.QualityClaimAllowed {
		t.Fatal("expected QualityClaimAllowed = false for synthetic arm")
	}
	if synthRec.AcceptanceRate != syntheticRate {
		t.Fatalf("expected rate %v, got %v", syntheticRate, synthRec.AcceptanceRate)
	}

	err = CertifyQualityClaim(synthRec)
	if !errors.Is(err, ErrSyntheticQualityClaimProhibited) {
		t.Fatalf("expected ErrSyntheticQualityClaimProhibited, got %v", err)
	}
}
