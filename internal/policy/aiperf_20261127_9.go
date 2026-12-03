package policy

import (
	"errors"
	"fmt"
	"math"
	"math/rand"
	"time"
)

// DistributionKind identifies a statistical distribution for synthetic turn count and delay sampling.
type DistributionKind string

const (
	DistFixed       DistributionKind = "fixed"
	DistUniform     DistributionKind = "uniform"
	DistNormal      DistributionKind = "normal"
	DistLogNormal   DistributionKind = "lognormal"
	DistExponential DistributionKind = "exponential"
)

// DistributionSpec parameterizes a synthetic turn-count or delay distribution.
type DistributionSpec struct {
	Kind   DistributionKind
	Mean   float64
	StdDev float64
	Min    float64
	Max    float64
}

// IsFinite reports whether v is neither NaN nor +/-Inf.
func IsFinite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

// Validate checks that all distribution parameters are finite and well-formed.
func (s DistributionSpec) Validate() error {
	if !IsFinite(s.Mean) || !IsFinite(s.StdDev) || !IsFinite(s.Min) || !IsFinite(s.Max) {
		return errors.New("distribution parameters must be finite")
	}
	if s.StdDev < 0 {
		return errors.New("distribution stddev must be non-negative")
	}
	if s.Max > 0 && s.Min > s.Max {
		return errors.New("distribution min cannot exceed max")
	}
	return nil
}

// Sample draws one finite sample from the distribution and clamps it to [Min, Max] when configured.
func (s DistributionSpec) Sample(rng *rand.Rand) (float64, error) {
	if err := s.Validate(); err != nil {
		return 0, err
	}
	if rng == nil {
		return 0, errors.New("rng must not be nil")
	}

	var val float64
	switch s.Kind {
	case "", DistFixed:
		val = s.Mean
	case DistUniform:
		val = s.Min + rng.Float64()*(s.Max-s.Min)
	case DistNormal:
		val = s.Mean + rng.NormFloat64()*s.StdDev
	case DistLogNormal:
		val = math.Exp(s.Mean + rng.NormFloat64()*s.StdDev)
	case DistExponential:
		if s.Mean < 0 {
			return 0, errors.New("exponential mean must be non-negative")
		}
		val = rng.ExpFloat64() * s.Mean
	default:
		return 0, fmt.Errorf("unsupported distribution kind %q", s.Kind)
	}

	if !IsFinite(val) {
		return 0, errors.New("sampled value is not finite")
	}
	if s.Min > 0 && val < s.Min {
		val = s.Min
	}
	if s.Max > 0 && val > s.Max {
		val = s.Max
	}
	return val, nil
}

// SampleTurnCount samples a synthetic turn count (>= 1) using spec.
func SampleTurnCount(spec DistributionSpec, rng *rand.Rand) (int, error) {
	v, err := spec.Sample(rng)
	if err != nil {
		return 0, err
	}
	n := int(math.Round(v))
	if n < 1 {
		n = 1
	}
	return n, nil
}

// SampleTurnDelay samples a non-negative synthetic turn delay in seconds using spec.
func SampleTurnDelay(spec DistributionSpec, rng *rand.Rand) (time.Duration, error) {
	v, err := spec.Sample(rng)
	if err != nil {
		return 0, err
	}
	if v < 0 {
		v = 0
	}
	ns := v * float64(time.Second)
	if !IsFinite(ns) {
		return 0, errors.New("sampled delay overflows finite duration")
	}
	return time.Duration(ns), nil
}
