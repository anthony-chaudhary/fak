package perfledger

import (
	"path/filepath"
	"testing"
	"time"
)

func TestWiredPerfledgerDefaultOnAndGated(t *testing.T) {
	now := time.Unix(1700000000, 0)
	recs := []Record{
		{
			Schema:           Schema,
			UnixMS:           now.UnixMilli(),
			Model:            "qwen3.8",
			PromptTokens:     256,
			CompletionTokens: 32,
			CachedTokens:     128,
			E2EMS:            200,
			TTFTMS:           40,
			Engine: &Engine{
				Path:               "spec",
				SpecRounds:         4,
				SpecDraftTokens:    12,
				SpecAcceptedTokens: 8,
			},
		},
		{
			Schema:           Schema,
			UnixMS:           now.Add(time.Second).UnixMilli(),
			Model:            "qwen3.8",
			PromptTokens:     128,
			CompletionTokens: 16,
			CachedTokens:     64,
			E2EMS:            150,
			TTFTMS:           30,
		},
		{
			Schema: Schema,
			UnixMS: now.Add(2 * time.Second).UnixMilli(),
			Model:  "qwen3.8",
			Error:  "timeout",
			E2EMS:  500,
			TTFTMS: 50,
		},
	}

	defaultRep := BuildReport(recs, 10, false, 0)
	if defaultRep.Summary.Diagnostics == nil || defaultRep.Summary.Diagnostics.ClockOffsetMS == nil {
		t.Fatalf("expected ClockOffsetMS populated by default when FAK_PERFLEDGER_CLOCK_OFFSET is unset, got %+v", defaultRep.Summary.Diagnostics)
	}
	if defaultRep.Summary.Diagnostics.Interactivity != nil {
		t.Fatalf("expected gated Interactivity nil when other gates are off, got %+v", defaultRep.Summary.Diagnostics.Interactivity)
	}

	t.Setenv("FAK_PERFLEDGER_CLOCK_OFFSET", "0")
	rep := BuildReport(recs, 10, false, 0)
	if rep.Summary.Diagnostics != nil {
		t.Fatalf("expected nil Diagnostics when gates are off and FAK_PERFLEDGER_CLOCK_OFFSET=0, got %+v", rep.Summary.Diagnostics)
	}

	gates := []string{
		"FAK_PERFLEDGER_INTERACTIVITY",
		"FAK_PERFLEDGER_SPEC_ACCEPTANCE",
		"FAK_PERFLEDGER_PLAN_HASH",
		"FAK_PERFLEDGER_CLOCK_OFFSET",
		"FAK_PERFLEDGER_PREFIX_ANALYZER",
		"FAK_PERFLEDGER_SYNTHESIS_MULTIPLIERS",
		"FAK_PERFLEDGER_EMPIRICAL_SAMPLER",
		"FAK_PERFLEDGER_SPEC_DECODE",
		"FAK_PERFLEDGER_ADJUSTED_PERCENTILES",
		"FAK_PERFLEDGER_USAGE_DIFF",
		"FAK_PERFLEDGER_GOODPUT",
		"FAK_PERFLEDGER_COLUMNSTORE",
		"FAK_PERFLEDGER_TIMESLICES",
		"FAK_PERFLEDGER_COVERAGE",
		"FAK_PERFLEDGER_SUBMISSION_OUTCOME",
		"FAK_PERFLEDGER_MEMMODEL",
		"FAK_PERFLEDGER_QUEUE_DEPTH",
		"FAK_PERFLEDGER_SWEEP_SEED",
		"FAK_PERFLEDGER_LOGSPACE_GRID",
		"FAK_PERFLEDGER_CONVERGENCE",
		"FAK_PERFLEDGER_EARLY_STOP",
		"FAK_PERFLEDGER_CONFIDENCE_ELLIPSE",
		"FAK_PERFLEDGER_STATUS_SUMMARY",
		"FAK_PERFLEDGER_PERCENTILE_REPORT",
	}
	for _, g := range gates {
		t.Setenv(g, "1")
	}

	gated := BuildReport(recs, 10, false, 0)
	d := gated.Summary.Diagnostics
	if d == nil {
		t.Fatal("expected non-nil Diagnostics when all gates are enabled")
	}
	if d.Interactivity == nil || d.Interactivity.Count != 2 ||
		d.SpecMeanAcceptanceLength != 3.0 || d.WorkloadSHA256 == "" ||
		d.ClockOffsetMS == nil || d.PrefixAnalysis == nil || d.SynthesisTurnCount != 3 ||
		d.SamplerStats == nil || d.SpecDecode == nil || d.AdjustedE2E == nil ||
		d.UsageDiff == nil || d.Goodput == nil || d.TimesliceCount == 0 ||
		d.PhaseCoverage == nil || d.Submission == nil || d.MemoryEstimate == nil ||
		d.ModeledQueueDepth == 0 || d.SweepSeed == 0 || len(d.LogspaceGrid) == 0 ||
		d.Converged == nil || d.EarlyStop == nil || d.ConfidenceEllipse == nil ||
		len(d.StatusSummary) == 0 || d.StatusSummary["percentile_report"] == nil {
		t.Fatalf("missing gated diagnostic fields: %+v", d)
	}

	t.Setenv("FAK_PERFLEDGER_LOCKSTEP_BARRIER", "1")
	t.Setenv("FAK_PERFLEDGER_BUFFERED_WRITER", "1")
	w := OpenWriter(filepath.Join(t.TempDir(), "perf.jsonl"), DefaultMaxBytes)
	if !w.Offer(recs[0]) {
		t.Fatal("Offer returned false")
	}
	if err := w.Close(); err != nil {
		t.Fatalf("Writer.Close: %v", err)
	}
}
