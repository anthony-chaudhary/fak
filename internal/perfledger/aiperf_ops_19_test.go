package perfledger

import (
	"math"
	"testing"
)

func TestAiperfOps19BenchmarkPointCIContract(t *testing.T) {
	valid := BenchmarkPoint{
		XMean:         10.0,
		YMean:         20.0,
		XCILow:        8.0,
		XCIHigh:       12.0,
		YCILow:        18.0,
		YCIHigh:       22.0,
		CovXY:         1.5,
		Label:         "c=8",
		NRuns:         2,
		LowConfidence: true,
	}
	if err := ValidateBenchmarkPointCI(valid); err != nil {
		t.Fatalf("ValidateBenchmarkPointCI(valid): %v", err)
	}

	badBounds := valid
	badBounds.XCILow = 11.0
	if err := ValidateBenchmarkPointCI(badBounds); err == nil {
		t.Fatalf("expected error for x_ci_low > x_mean")
	}

	badFlag := valid
	badFlag.LowConfidence = false
	if err := ValidateBenchmarkPointCI(badFlag); err == nil {
		t.Fatalf("expected error for low_confidence mismatch with n_runs=2")
	}

	major, minor, angle, err := ConfidenceEllipseGeometry(4.0, 1.0, 0.0, 5.991)
	if err != nil {
		t.Fatalf("ConfidenceEllipseGeometry: %v", err)
	}
	if math.Abs(major-2*math.Sqrt(5.991)) > 1e-9 || math.Abs(minor-math.Sqrt(5.991)) > 1e-9 || angle != 0 {
		t.Fatalf("unexpected ellipse geometry: major=%v minor=%v angle=%v", major, minor, angle)
	}
}
