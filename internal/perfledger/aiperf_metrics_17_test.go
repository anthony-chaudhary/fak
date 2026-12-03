package perfledger

import (
	"math"
	"testing"
)

func TestAIPerfMetrics17ComputePhaseSignalCoverage(t *testing.T) {
	cov := ComputePhaseSignalCoverage("ttft", 1000, 2000, []int64{1100, 1500, 1800})
	if cov.SampleCount != 3 {
		t.Fatalf("expected 3 samples, got %d", cov.SampleCount)
	}
	if math.Abs(cov.DurationCoverageRatio-0.8) > 1e-9 {
		t.Fatalf("expected duration coverage 0.8, got %v", cov.DurationCoverageRatio)
	}
	if math.Abs(cov.SpanCoverageRatio-0.7) > 1e-9 {
		t.Fatalf("expected span coverage 0.7, got %v", cov.SpanCoverageRatio)
	}
}

func TestAIPerfMetrics17IgnoresOutOfPhaseAndEmpty(t *testing.T) {
	cov := ComputePhaseSignalCoverage("itl", 100, 200, []int64{50, 250})
	if cov.SampleCount != 0 || cov.DurationCoverageRatio != 0 || cov.SpanCoverageRatio != 0 {
		t.Fatalf("expected zero coverage when all samples are out of phase, got %+v", cov)
	}

	invalidPhase := ComputePhaseSignalCoverage("ttft", 200, 100, []int64{150})
	if invalidPhase.DurationCoverageRatio != 0 {
		t.Fatalf("expected zero coverage for invalid phase bounds, got %+v", invalidPhase)
	}
}

func TestAIPerfMetrics17TTFTITLPair(t *testing.T) {
	pair := ComputeTTFTITLPhaseCoverage(0, 1000, []int64{0, 1000}, []int64{250, 500})
	if math.Abs(pair.TTFT.DurationCoverageRatio-1.0) > 1e-9 {
		t.Fatalf("expected TTFT duration coverage 1.0, got %v", pair.TTFT.DurationCoverageRatio)
	}
	if math.Abs(pair.ITL.DurationCoverageRatio-0.5) > 1e-9 {
		t.Fatalf("expected ITL duration coverage 0.5, got %v", pair.ITL.DurationCoverageRatio)
	}
	if math.Abs(pair.ITL.SpanCoverageRatio-0.25) > 1e-9 {
		t.Fatalf("expected ITL span coverage 0.25, got %v", pair.ITL.SpanCoverageRatio)
	}
}
