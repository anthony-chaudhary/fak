package model

import (
	"math"
	"testing"
)

func TestMagnitude3RoundingCellWidthAndAdmission(t *testing.T) {
	wFP16, err := RoundingCellWidth(1.0, DTypeFP16)
	if err != nil {
		t.Fatalf("RoundingCellWidth fp16: %v", err)
	}
	if wFP16 != math.Ldexp(1, -10) {
		t.Fatalf("fp16 w_T(1.0) = %g, want %g", wFP16, math.Ldexp(1, -10))
	}

	baseline := []float64{1.0, -2.0, 0.5, 4.0}
	// Small perturbation within ~1 ULP of FP16: ratio ~ sqrt(12) ≈ 3.46 <= 8.0.
	within := []float64{
		1.0 + wFP16*0.5,
		-2.0 - wFP16*0.5,
		0.5 + wFP16*0.25,
		4.0 - wFP16*0.5,
	}
	res, err := AdmitNumericalCandidate(within, baseline, DTypeFP16, 0)
	if err != nil {
		t.Fatalf("AdmitNumericalCandidate within: %v", err)
	}
	if !res.Admitted || res.Alpha != DefaultAdmissionAlpha {
		t.Fatalf("expected admitted with default alpha, got %+v", res)
	}

	// Large perturbation: should be rejected.
	outside := []float64{1.1, -2.0, 0.5, 4.0}
	resBad, err := AdmitNumericalCandidate(outside, baseline, DTypeFP16, DefaultAdmissionAlpha)
	if err != nil {
		t.Fatalf("AdmitNumericalCandidate outside: %v", err)
	}
	if resBad.Admitted || resBad.ErrorRatio <= DefaultAdmissionAlpha {
		t.Fatalf("expected rejection, got %+v", resBad)
	}
}

func TestMagnitude3NonFiniteAndExactDTypes(t *testing.T) {
	// Matching NaN/Inf bit patterns are admitted.
	nan := math.NaN()
	inf := math.Inf(1)
	resMatch, err := AdmitNumericalCandidate([]float64{nan, inf, 1.0}, []float64{nan, inf, 1.0}, DTypeBF16, 8)
	if err != nil {
		t.Fatalf("AdmitNumericalCandidate nonfinite match: %v", err)
	}
	if !resMatch.Admitted || resMatch.NonFiniteMismatch {
		t.Fatalf("expected non-finite match to admit, got %+v", resMatch)
	}

	// Mismatched Inf vs finite must reject.
	resMismatch, err := AdmitNumericalCandidate([]float64{inf, 1.0}, []float64{1.0, 1.0}, DTypeBF16, 8)
	if err != nil {
		t.Fatalf("AdmitNumericalCandidate nonfinite mismatch: %v", err)
	}
	if resMismatch.Admitted || !resMismatch.NonFiniteMismatch {
		t.Fatalf("expected non-finite mismatch rejection, got %+v", resMismatch)
	}

	// Int8 requires exact equality.
	resIntBad, err := AdmitNumericalCandidate([]float64{1, 2}, []float64{1, 3}, DTypeInt8, 8)
	if err != nil {
		t.Fatalf("AdmitNumericalCandidate int8: %v", err)
	}
	if resIntBad.Admitted {
		t.Fatalf("expected int8 mismatch rejection")
	}
}
