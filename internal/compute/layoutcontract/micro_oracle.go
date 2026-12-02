package layoutcontract

import (
	"fmt"
	"math"
	"time"
)

// DefaultMicroOracleShape is the standard tiny [2,4,8] tensor geometry for
// fast differential micro-oracle checks.
var DefaultMicroOracleShape = []int{2, 4, 8}

// DefaultMicroOracleTimeout is the hard execution budget for RunMicroOracle.
const DefaultMicroOracleTimeout = 2 * time.Second

// TensorKernelFn evaluates a tensor operation over inputs with the given shape.
type TensorKernelFn func(shape []int, inputs ...[]float32) ([]float32, error)

// MicroOracleConfig configures a differential scalar-vs-candidate micro-oracle
// run.
type MicroOracleConfig struct {
	OpName     string
	Shape      []int
	Inputs     [][]float32
	Tolerances ToleranceSpec
	Timeout    time.Duration
}

// MicroOracleReport summarizes the differential comparison between the scalar
// reference and candidate kernel.
type MicroOracleReport struct {
	OpName           string        `json:"op_name"`
	Shape            []int         `json:"shape"`
	NumElements      int           `json:"num_elements"`
	Passed           bool          `json:"passed"`
	FirstMismatchIdx int           `json:"first_mismatch_idx"`
	MaxAbsErr        float64       `json:"max_abs_err"`
	MaxRelErr        float64       `json:"max_rel_err"`
	MaxULPErr        uint64        `json:"max_ulp_err"`
	Elapsed          time.Duration `json:"elapsed_ns"`
	FailureReason    string        `json:"failure_reason,omitempty"`
}

// Float32ULPDiff returns the IEEE-754 ULP distance between a and b, treating
// +0.0 and -0.0 as distance 0.
func Float32ULPDiff(a, b float32) uint64 {
	if a == b {
		return 0
	}
	oa := float32OrderedBits(a)
	ob := float32OrderedBits(b)
	if oa > ob {
		return uint64(oa - ob)
	}
	return uint64(ob - oa)
}

func float32OrderedBits(x float32) uint32 {
	bits := math.Float32bits(x)
	if bits&0x80000000 != 0 {
		return 0x80000000 - bits
	}
	return bits + 0x80000000
}

// DeterministicMicroInputs generates a deterministic [2,4,8] (or custom shape)
// float32 input tensor covering positive, negative, fractional, and zero values.
func DeterministicMicroInputs(shape []int) []float32 {
	n := 1
	for _, d := range shape {
		n *= d
	}
	out := make([]float32, n)
	for i := range out {
		// Deterministic pattern spanning [-3.75, +3.75] with zero at i==0.
		if i == 0 {
			out[i] = 0
			continue
		}
		sign := float32(1.0)
		if i%2 == 1 {
			sign = -1.0
		}
		out[i] = sign * float32((i%15)+1) * 0.25
	}
	return out
}

// RunMicroOracle executes scalarRef and candidate on the configured shape and
// inputs, compares their outputs element-by-element against cfg.Tolerances, and
// enforces the <2s execution budget.
func RunMicroOracle(cfg MicroOracleConfig, scalarRef, candidate TensorKernelFn) MicroOracleReport {
	start := time.Now()
	shape := cfg.Shape
	if len(shape) == 0 {
		shape = append([]int(nil), DefaultMicroOracleShape...)
	}
	timeout := cfg.Timeout
	if timeout <= 0 {
		timeout = DefaultMicroOracleTimeout
	}

	report := MicroOracleReport{
		OpName:           cfg.OpName,
		Shape:            append([]int(nil), shape...),
		FirstMismatchIdx: -1,
	}

	if scalarRef == nil || candidate == nil {
		report.Elapsed = time.Since(start)
		report.FailureReason = "scalarRef and candidate must both be non-nil"
		return report
	}
	if err := cfg.Tolerances.Validate(); err != nil {
		report.Elapsed = time.Since(start)
		report.FailureReason = err.Error()
		return report
	}
	n := 1
	for _, d := range shape {
		if d <= 0 {
			report.Elapsed = time.Since(start)
			report.FailureReason = fmt.Sprintf("invalid shape dim %d in %v", d, shape)
			return report
		}
		n *= d
	}
	report.NumElements = n

	inputs := cfg.Inputs
	if len(inputs) == 0 {
		inputs = [][]float32{DeterministicMicroInputs(shape)}
	}

	refOut, err := scalarRef(shape, inputs...)
	if err != nil {
		report.Elapsed = time.Since(start)
		report.FailureReason = fmt.Sprintf("scalar reference failed: %v", err)
		return report
	}
	candOut, err := candidate(shape, inputs...)
	if err != nil {
		report.Elapsed = time.Since(start)
		report.FailureReason = fmt.Sprintf("candidate kernel failed: %v", err)
		return report
	}

	if len(refOut) != n {
		report.Elapsed = time.Since(start)
		report.FirstMismatchIdx = 0
		report.FailureReason = fmt.Sprintf("scalar reference output len %d != expected %d", len(refOut), n)
		return report
	}
	if len(candOut) != n {
		report.Elapsed = time.Since(start)
		report.FirstMismatchIdx = 0
		report.FailureReason = fmt.Sprintf("candidate output len %d != expected %d", len(candOut), n)
		return report
	}

	exact := cfg.Tolerances.MaxULP == 0 && cfg.Tolerances.MaxAbs == 0 && cfg.Tolerances.MaxRel == 0
	passed := true

	for i := 0; i < n; i++ {
		r := float64(refOut[i])
		c := float64(candOut[i])

		if math.IsNaN(r) || math.IsNaN(c) || math.IsInf(r, 0) || math.IsInf(c, 0) {
			if math.IsInf(r, 1) && math.IsInf(c, 1) || math.IsInf(r, -1) && math.IsInf(c, -1) {
				continue
			}
			passed = false
			if report.FirstMismatchIdx == -1 {
				report.FirstMismatchIdx = i
				report.FailureReason = fmt.Sprintf("non-finite value at idx %d: ref=%v cand=%v", i, r, c)
			}
			continue
		}

		absErr := math.Abs(r - c)
		relErr := 0.0
		if absErr > 0 {
			denom := math.Abs(r)
			if denom < 1e-12 {
				denom = 1e-12
			}
			relErr = absErr / denom
		}
		ulpErr := Float32ULPDiff(refOut[i], candOut[i])

		if absErr > report.MaxAbsErr {
			report.MaxAbsErr = absErr
		}
		if relErr > report.MaxRelErr {
			report.MaxRelErr = relErr
		}
		if ulpErr > report.MaxULPErr {
			report.MaxULPErr = ulpErr
		}

		elemFail := false
		if exact {
			elemFail = ulpErr > 0
		} else {
			if cfg.Tolerances.MaxULP > 0 && ulpErr > cfg.Tolerances.MaxULP {
				elemFail = true
			}
			if cfg.Tolerances.MaxAbs > 0 && absErr > cfg.Tolerances.MaxAbs {
				elemFail = true
			}
			if cfg.Tolerances.MaxRel > 0 && relErr > cfg.Tolerances.MaxRel {
				elemFail = true
			}
		}

		if elemFail {
			passed = false
			if report.FirstMismatchIdx == -1 {
				report.FirstMismatchIdx = i
			}
		}
	}

	report.Elapsed = time.Since(start)
	if report.Elapsed > timeout {
		passed = false
		if report.FailureReason == "" {
			report.FailureReason = fmt.Sprintf("elapsed %v exceeded budget %v", report.Elapsed, timeout)
		}
	}
	report.Passed = passed
	if !passed && report.FailureReason == "" {
		report.FailureReason = fmt.Sprintf("mismatch at idx %d (max_abs=%g max_rel=%g max_ulp=%d)",
			report.FirstMismatchIdx, report.MaxAbsErr, report.MaxRelErr, report.MaxULPErr)
	}
	return report
}
