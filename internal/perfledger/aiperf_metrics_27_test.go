package perfledger

import (
	"math"
	"testing"
)

func TestUsageDiffComputeAndZeroBaseline(t *testing.T) {
	exact := ComputeUsageDiffSample(UsageDiffSample{
		PromptAPITokens:    100,
		PromptClientTokens: 100,
		OutputAPITokens:    50,
		OutputClientTokens: 50,
	})
	if exact.PromptDiffTokens != 0 || exact.OutputDiffTokens != 0 || exact.TotalDiffPct != 0 {
		t.Fatalf("expected zero diff, got %+v", exact)
	}

	over := ComputeUsageDiffSample(UsageDiffSample{
		PromptAPITokens:    110,
		PromptClientTokens: 100,
		OutputAPITokens:    40,
		OutputClientTokens: 50,
	})
	if !over.HasPromptBaseline || math.Abs(over.PromptDiffPct-10.0) > 1e-9 {
		t.Fatalf("PromptDiffPct = %v, want 10.0", over.PromptDiffPct)
	}
	if !over.HasOutputBaseline || math.Abs(over.OutputDiffPct-(-20.0)) > 1e-9 {
		t.Fatalf("OutputDiffPct = %v, want -20.0", over.OutputDiffPct)
	}
	if !over.HasTotalBaseline || math.Abs(over.TotalDiffPct-0.0) > 1e-9 {
		t.Fatalf("TotalDiffPct = %v, want 0.0", over.TotalDiffPct)
	}

	zero := ComputeUsageDiffSample(UsageDiffSample{PromptAPITokens: 5, PromptClientTokens: 0})
	if zero.HasPromptBaseline || zero.HasOutputBaseline || zero.HasTotalBaseline {
		t.Fatalf("expected no baselines when client tokens are zero, got %+v", zero)
	}
	if math.IsNaN(zero.PromptDiffPct) || math.IsNaN(zero.TotalDiffPct) {
		t.Fatalf("unexpected NaN in zero-baseline result: %+v", zero)
	}
}

func TestUsageDiffSummarize(t *testing.T) {
	sum := SummarizeUsageDiffSamples([]UsageDiffSample{
		{PromptAPITokens: 120, PromptClientTokens: 100, OutputAPITokens: 50, OutputClientTokens: 50},
		{PromptAPITokens: 100, PromptClientTokens: 100, OutputAPITokens: 50, OutputClientTokens: 50},
	})
	if sum.SampleCount != 2 || sum.DiscrepantSamples != 1 {
		t.Fatalf("unexpected counts: %+v", sum)
	}
	if math.Abs(sum.MeanPromptDiffPct-10.0) > 1e-9 {
		t.Fatalf("MeanPromptDiffPct = %v, want 10.0", sum.MeanPromptDiffPct)
	}
	if math.Abs(sum.MaxAbsTotalDiffPct-(20.0/150.0*100.0)) > 1e-9 {
		t.Fatalf("MaxAbsTotalDiffPct = %v, want %v", sum.MaxAbsTotalDiffPct, 20.0/150.0*100.0)
	}
}
