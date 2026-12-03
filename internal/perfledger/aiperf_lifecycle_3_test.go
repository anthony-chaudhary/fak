package perfledger

import (
	"math"
	"testing"
)

func TestIntervalGeneratorsAndLiveSetRate(t *testing.T) {
	// Constant pattern: exact 1/rate and live SetRate update.
	cGen, err := NewIntervalGenerator(IntervalConfig{
		Pattern: ArrivalPatternConstant,
		Rate:    10,
		Seed:    42,
	})
	if err != nil {
		t.Fatalf("NewIntervalGenerator(constant) failed: %v", err)
	}
	if got := cGen.NextInterval(); math.Abs(got-0.1) > 1e-12 {
		t.Fatalf("expected 0.1s at rate=10, got %v", got)
	}
	if err := cGen.SetRate(25); err != nil {
		t.Fatalf("SetRate(25) failed: %v", err)
	}
	if got := cGen.NextInterval(); math.Abs(got-0.04) > 1e-12 {
		t.Fatalf("expected 0.04s after SetRate(25), got %v", got)
	}
	if err := cGen.SetRate(0); err == nil {
		t.Fatalf("expected SetRate(0) to fail")
	}

	// ConcurrencyBurst: always 0, SetRate is a no-op.
	bGen, err := NewIntervalGenerator(IntervalConfig{
		Pattern: ArrivalPatternConcurrencyBurst,
	})
	if err != nil {
		t.Fatalf("NewIntervalGenerator(concurrency_burst) failed: %v", err)
	}
	if err := bGen.SetRate(100); err != nil {
		t.Fatalf("burst SetRate should be no-op, got %v", err)
	}
	if got := bGen.NextInterval(); got != 0 || bGen.Rate() != 0 {
		t.Fatalf("expected 0 interval and 0 rate for burst, got %v, %v", got, bGen.Rate())
	}

	// Poisson: seeded reproducibility and empirical mean near 1/rate.
	p1, err := NewIntervalGenerator(IntervalConfig{
		Pattern: ArrivalPatternPoisson,
		Rate:    20,
		Seed:    7,
	})
	if err != nil {
		t.Fatalf("NewIntervalGenerator(poisson) failed: %v", err)
	}
	p2, _ := NewIntervalGenerator(IntervalConfig{
		Pattern: ArrivalPatternPoisson,
		Rate:    20,
		Seed:    7,
	})
	var sum float64
	const n = 4000
	for i := 0; i < n; i++ {
		v1 := p1.NextInterval()
		v2 := p2.NextInterval()
		if v1 != v2 {
			t.Fatalf("poisson generator not reproducible at step %d: %v != %v", i, v1, v2)
		}
		sum += v1
	}
	mean := sum / n
	if math.Abs(mean-0.05) > 0.005 {
		t.Fatalf("poisson mean out of expected range around 0.05: %v", mean)
	}

	// Gamma: smoothness < 1 and > 1 both preserve mean 1/rate.
	for _, smooth := range []float64{0.5, 4.0} {
		gGen, err := NewIntervalGenerator(IntervalConfig{
			Pattern:    ArrivalPatternGamma,
			Rate:       10,
			Smoothness: smooth,
			Seed:       99,
		})
		if err != nil {
			t.Fatalf("NewIntervalGenerator(gamma, smoothness=%v) failed: %v", smooth, err)
		}
		var gSum float64
		for i := 0; i < n; i++ {
			gSum += gGen.NextInterval()
		}
		gMean := gSum / n
		if math.Abs(gMean-0.1) > 0.015 {
			t.Fatalf("gamma(smoothness=%v) mean out of range around 0.1: %v", smooth, gMean)
		}
	}
}
