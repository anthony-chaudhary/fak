package model

import (
	"fmt"
	"math"
)

// DefaultAdmissionAlpha is the default rounding-step error-ratio threshold.
const DefaultAdmissionAlpha = 8.0

// ActivationDType identifies the activation precision governing rounding-cell width.
type ActivationDType string

const (
	DTypeFP32    ActivationDType = "fp32"
	DTypeFP16    ActivationDType = "fp16"
	DTypeBF16    ActivationDType = "bf16"
	DTypeFP8E4M3 ActivationDType = "fp8_e4m3"
	DTypeFP8E5M2 ActivationDType = "fp8_e5m2"
	DTypeInt8    ActivationDType = "int8"
	DTypeBool    ActivationDType = "bool"
)

// NumericalAdmissionResult captures the outcome of a rounding-step error-ratio check.
type NumericalAdmissionResult struct {
	Admitted          bool
	ErrorRatio        float64
	Alpha             float64
	NonFiniteMismatch bool
	Reason            string
}

// RoundingCellWidth returns the rounding-cell width w_T(d) for value d under dtype.
func RoundingCellWidth(d float64, dtype ActivationDType) (float64, error) {
	if math.IsNaN(d) || math.IsInf(d, 0) {
		return 0, nil
	}
	absD := math.Abs(d)
	var mantBits int
	var minExp int
	switch dtype {
	case DTypeFP32:
		mantBits, minExp = 23, -126
	case DTypeFP16:
		mantBits, minExp = 10, -14
	case DTypeBF16:
		mantBits, minExp = 7, -126
	case DTypeFP8E4M3:
		mantBits, minExp = 3, -6
	case DTypeFP8E5M2:
		mantBits, minExp = 2, -14
	case DTypeInt8, DTypeBool:
		return 0, nil
	default:
		return 0, fmt.Errorf("model: unsupported activation dtype %q", dtype)
	}

	exp := minExp
	if absD > 0 {
		if e := math.Ilogb(absD); e > minExp {
			exp = e
		}
	}
	return math.Ldexp(1.0, exp-mantBits), nil
}

// AdmitNumericalCandidate evaluates sqrt(sum((c-d)^2) / sum(w_T(d)^2 / 12)) <= alpha.
// Integer, boolean, and non-finite values require exact bit-for-bit equality.
func AdmitNumericalCandidate(candidate, baseline []float64, dtype ActivationDType, alpha float64) (NumericalAdmissionResult, error) {
	if len(candidate) != len(baseline) {
		return NumericalAdmissionResult{}, fmt.Errorf("model: length mismatch candidate=%d baseline=%d", len(candidate), len(baseline))
	}
	if alpha == 0 {
		alpha = DefaultAdmissionAlpha
	}
	if alpha < 0 || math.IsNaN(alpha) {
		return NumericalAdmissionResult{}, fmt.Errorf("model: invalid alpha %v", alpha)
	}

	exactOnly := dtype == DTypeInt8 || dtype == DTypeBool
	var sumSqErr float64
	var sumVar float64

	for i := range baseline {
		c := candidate[i]
		d := baseline[i]
		cNonFinite := math.IsNaN(c) || math.IsInf(c, 0)
		dNonFinite := math.IsNaN(d) || math.IsInf(d, 0)

		if cNonFinite || dNonFinite {
			if math.Float64bits(c) != math.Float64bits(d) {
				return NumericalAdmissionResult{
					Admitted:          false,
					ErrorRatio:        math.Inf(1),
					Alpha:             alpha,
					NonFiniteMismatch: true,
					Reason:            fmt.Sprintf("non-finite mismatch at index %d", i),
				}, nil
			}
			continue
		}

		if exactOnly {
			if c != d {
				return NumericalAdmissionResult{
					Admitted:   false,
					ErrorRatio: math.Inf(1),
					Alpha:      alpha,
					Reason:     fmt.Sprintf("exact mismatch for %s at index %d", dtype, i),
				}, nil
			}
			continue
		}

		w, err := RoundingCellWidth(d, dtype)
		if err != nil {
			return NumericalAdmissionResult{}, err
		}
		diff := c - d
		sumSqErr += diff * diff
		sumVar += (w * w) / 12.0
	}

	if exactOnly {
		return NumericalAdmissionResult{
			Admitted:   true,
			ErrorRatio: 0,
			Alpha:      alpha,
			Reason:     "exact match",
		}, nil
	}

	var ratio float64
	switch {
	case sumSqErr == 0:
		ratio = 0
	case sumVar == 0:
		ratio = math.Inf(1)
	default:
		ratio = math.Sqrt(sumSqErr / sumVar)
	}

	admitted := ratio <= alpha
	reason := "admitted within rounding-step error ratio"
	if !admitted {
		reason = fmt.Sprintf("error ratio %.4f exceeds alpha %.4f", ratio, alpha)
	}
	return NumericalAdmissionResult{
		Admitted:   admitted,
		ErrorRatio: ratio,
		Alpha:      alpha,
		Reason:     reason,
	}, nil
}
