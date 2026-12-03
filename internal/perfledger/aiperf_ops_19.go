package perfledger

import (
	"errors"
	"fmt"
	"math"
)

// BenchmarkPointLowConfidenceMinRuns is the minimum run count required before
// a BenchmarkPoint is considered statistically reliable.
const BenchmarkPointLowConfidenceMinRuns = 3

// ValidateBenchmarkPointCI enforces the BenchmarkPoint CI data contract:
// finite means and bounds, ci_low <= mean <= ci_high on both axes, finite
// covariance, n_runs >= 1, and LowConfidence == (n_runs < 3).
func ValidateBenchmarkPointCI(pt BenchmarkPoint) error {
	vals := []struct {
		name string
		val  float64
	}{
		{"x_mean", pt.XMean},
		{"y_mean", pt.YMean},
		{"x_ci_low", pt.XCILow},
		{"x_ci_high", pt.XCIHigh},
		{"y_ci_low", pt.YCILow},
		{"y_ci_high", pt.YCIHigh},
		{"cov_xy", pt.CovXY},
	}
	for _, v := range vals {
		if math.IsNaN(v.val) || math.IsInf(v.val, 0) {
			return fmt.Errorf("perfledger: %s must be finite, got %v", v.name, v.val)
		}
	}
	if pt.XCILow > pt.XMean || pt.XMean > pt.XCIHigh {
		return fmt.Errorf("perfledger: x CI invariant violated: %v <= %v <= %v", pt.XCILow, pt.XMean, pt.XCIHigh)
	}
	if pt.YCILow > pt.YMean || pt.YMean > pt.YCIHigh {
		return fmt.Errorf("perfledger: y CI invariant violated: %v <= %v <= %v", pt.YCILow, pt.YMean, pt.YCIHigh)
	}
	if pt.NRuns < 1 {
		return fmt.Errorf("perfledger: n_runs must be >= 1, got %d", pt.NRuns)
	}
	wantLowConf := pt.NRuns < BenchmarkPointLowConfidenceMinRuns
	if pt.LowConfidence != wantLowConf {
		return fmt.Errorf("perfledger: low_confidence=%v inconsistent with n_runs=%d", pt.LowConfidence, pt.NRuns)
	}
	return nil
}

// ConfidenceEllipseGeometry computes the semi-major axis, semi-minor axis, and
// rotation angle (radians) of a 2D confidence ellipse from a 2x2 covariance
// matrix scaled by chi2Scale (e.g. 5.991 for 95% 2-DOF). Negative numerical
// eigenvalues are clamped to zero.
func ConfidenceEllipseGeometry(covXX, covYY, covXY, chi2Scale float64) (major, minor, angleRad float64, err error) {
	if math.IsNaN(covXX) || math.IsNaN(covYY) || math.IsNaN(covXY) || math.IsNaN(chi2Scale) ||
		math.IsInf(covXX, 0) || math.IsInf(covYY, 0) || math.IsInf(covXY, 0) || math.IsInf(chi2Scale, 0) {
		return 0, 0, 0, errors.New("perfledger: covariance and scale must be finite")
	}
	if chi2Scale <= 0 {
		return 0, 0, 0, fmt.Errorf("perfledger: chi2Scale must be > 0, got %v", chi2Scale)
	}
	if covXX < 0 || covYY < 0 {
		return 0, 0, 0, errors.New("perfledger: diagonal variances must be non-negative")
	}
	trace := covXX + covYY
	diff := covXX - covYY
	disc := math.Sqrt(diff*diff + 4*covXY*covXY)
	lambda1 := (trace + disc) / 2
	lambda2 := (trace - disc) / 2
	if lambda1 < 0 {
		lambda1 = 0
	}
	if lambda2 < 0 {
		lambda2 = 0
	}
	major = math.Sqrt(lambda1 * chi2Scale)
	minor = math.Sqrt(lambda2 * chi2Scale)
	angleRad = 0.5 * math.Atan2(2*covXY, diff)
	return major, minor, angleRad, nil
}
