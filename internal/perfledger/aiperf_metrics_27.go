package perfledger

// UsageDiffSample compares API-reported token counts against client-tokenized counts.
type UsageDiffSample struct {
	PromptAPITokens    int
	PromptClientTokens int
	OutputAPITokens    int
	OutputClientTokens int
}

// UsageDiffResult holds token deltas and percentage discrepancies relative to
// client-tokenized baselines.
type UsageDiffResult struct {
	PromptDiffTokens  int
	PromptDiffPct     float64
	OutputDiffTokens  int
	OutputDiffPct     float64
	TotalDiffTokens   int
	TotalDiffPct      float64
	HasPromptBaseline bool
	HasOutputBaseline bool
	HasTotalBaseline  bool
}

// UsageDiffBatchSummary aggregates discrepancy metrics across multiple samples.
type UsageDiffBatchSummary struct {
	SampleCount        int
	DiscrepantSamples  int
	MeanPromptDiffPct  float64
	MeanOutputDiffPct  float64
	MeanTotalDiffPct   float64
	MaxAbsTotalDiffPct float64
}

// ComputeUsageDiffSample calculates billing-vs-actual token count discrepancies.
func ComputeUsageDiffSample(s UsageDiffSample) UsageDiffResult {
	promptDiff := s.PromptAPITokens - s.PromptClientTokens
	outputDiff := s.OutputAPITokens - s.OutputClientTokens
	totalAPI := s.PromptAPITokens + s.OutputAPITokens
	totalClient := s.PromptClientTokens + s.OutputClientTokens
	totalDiff := totalAPI - totalClient

	res := UsageDiffResult{
		PromptDiffTokens: promptDiff,
		OutputDiffTokens: outputDiff,
		TotalDiffTokens:  totalDiff,
	}
	if s.PromptClientTokens > 0 {
		res.HasPromptBaseline = true
		res.PromptDiffPct = (float64(promptDiff) / float64(s.PromptClientTokens)) * 100.0
	}
	if s.OutputClientTokens > 0 {
		res.HasOutputBaseline = true
		res.OutputDiffPct = (float64(outputDiff) / float64(s.OutputClientTokens)) * 100.0
	}
	if totalClient > 0 {
		res.HasTotalBaseline = true
		res.TotalDiffPct = (float64(totalDiff) / float64(totalClient)) * 100.0
	}
	return res
}

// SummarizeUsageDiffSamples aggregates usage-diff percentages across samples.
func SummarizeUsageDiffSamples(samples []UsageDiffSample) UsageDiffBatchSummary {
	var out UsageDiffBatchSummary
	out.SampleCount = len(samples)
	var sumPrompt, sumOutput, sumTotal float64
	var nPrompt, nOutput, nTotal int

	for _, s := range samples {
		r := ComputeUsageDiffSample(s)
		if r.PromptDiffTokens != 0 || r.OutputDiffTokens != 0 {
			out.DiscrepantSamples++
		}
		if r.HasPromptBaseline {
			sumPrompt += r.PromptDiffPct
			nPrompt++
		}
		if r.HasOutputBaseline {
			sumOutput += r.OutputDiffPct
			nOutput++
		}
		if r.HasTotalBaseline {
			sumTotal += r.TotalDiffPct
			nTotal++
			absTotal := r.TotalDiffPct
			if absTotal < 0 {
				absTotal = -absTotal
			}
			if absTotal > out.MaxAbsTotalDiffPct {
				out.MaxAbsTotalDiffPct = absTotal
			}
		}
	}
	if nPrompt > 0 {
		out.MeanPromptDiffPct = sumPrompt / float64(nPrompt)
	}
	if nOutput > 0 {
		out.MeanOutputDiffPct = sumOutput / float64(nOutput)
	}
	if nTotal > 0 {
		out.MeanTotalDiffPct = sumTotal / float64(nTotal)
	}
	return out
}
