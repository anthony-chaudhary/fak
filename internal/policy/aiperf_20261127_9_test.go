package policy

import (
	"math"
	"math/rand"
	"testing"
	"time"
)

func TestDistributionSamplingAndFiniteGuard(t *testing.T) {
	rng := rand.New(rand.NewSource(42))

	if IsFinite(math.NaN()) || IsFinite(math.Inf(1)) || IsFinite(math.Inf(-1)) {
		t.Fatalf("IsFinite returned true for non-finite value")
	}
	if !IsFinite(1.5) {
		t.Fatalf("IsFinite returned false for 1.5")
	}

	nonFiniteSpecs := []DistributionSpec{
		{Kind: DistFixed, Mean: math.NaN()},
		{Kind: DistNormal, Mean: 1, StdDev: math.Inf(1)},
		{Kind: DistUniform, Min: math.Inf(-1), Max: 10},
	}
	for _, spec := range nonFiniteSpecs {
		if _, err := spec.Sample(rng); err == nil {
			t.Errorf("expected error for non-finite spec %+v", spec)
		}
	}

	// LogNormal with huge Mean overflows to +Inf and must be caught by isfinite guard.
	overflow := DistributionSpec{Kind: DistLogNormal, Mean: 1000, StdDev: 1}
	if _, err := overflow.Sample(rng); err == nil {
		t.Errorf("expected non-finite overflow error for LogNormal Mean=1000")
	}

	turns, err := SampleTurnCount(DistributionSpec{Kind: DistUniform, Min: 2, Max: 6}, rng)
	if err != nil || turns < 2 || turns > 6 {
		t.Fatalf("SampleTurnCount = (%d, %v), want [2,6]", turns, err)
	}

	delay, err := SampleTurnDelay(DistributionSpec{Kind: DistExponential, Mean: 0.25, Min: 0.01, Max: 2.0}, rng)
	if err != nil || delay < 10*time.Millisecond || delay > 2*time.Second {
		t.Fatalf("SampleTurnDelay = (%v, %v), want [10ms, 2s]", delay, err)
	}
}
