package toolcallcontrol

import (
	"bytes"
	"encoding/json"
	"math"
	"testing"
	"time"
)

func baseScoreFixtureInput() ResultBudgetScoreInput {
	observed := ResultBudgetAxisBasis{
		ResponseBytes:         ResultBudgetBasisObserved,
		ToolLatency:           ResultBudgetBasisObserved,
		BranchLatency:         ResultBudgetBasisObserved,
		BranchInputTokens:     ResultBudgetBasisObserved,
		BranchOutputTokens:    ResultBudgetBasisObserved,
		BranchModelRoundTrips: ResultBudgetBasisObserved,
	}
	policy := ResultBudgetArtifact{
		Name:    "thimble/default",
		Version: "1.0.0",
		SHA256:  "sha256:policy-a",
	}
	workload := ResultBudgetWorkload{
		WorkloadDigest: "sha256:workload-1",
		EnvelopeDigest: "sha256:envelope-1",
	}
	return ResultBudgetScoreInput{
		Baseline: ResultBudgetArmObservation{
			ArtifactID:            "baseline-observe-1",
			Policy:                policy,
			Workload:              workload,
			Samples:               20,
			RequestedItems:        1000,
			EffectiveItems:        1000,
			ActualItems:           800,
			ResponseBytes:         65536,
			ToolLatencyNanos:      int64(800 * time.Millisecond),
			BranchLatencyNanos:    int64(200 * time.Millisecond),
			BranchInputTokens:     4000,
			BranchOutputTokens:    500,
			BranchModelRoundTrips: 10,
			TaskSuccesses:         18,
			Basis:                 observed,
		},
		Candidate: ResultBudgetArmObservation{
			ArtifactID:            "candidate-enforce-1",
			Policy:                policy,
			Workload:              workload,
			Samples:               20,
			RequestedItems:        1000,
			EffectiveItems:        200,
			ActualItems:           180,
			ResponseBytes:         24576,
			ToolLatencyNanos:      int64(600 * time.Millisecond),
			BranchLatencyNanos:    int64(150 * time.Millisecond),
			BranchInputTokens:     1800,
			BranchOutputTokens:    350,
			BranchModelRoundTrips: 8,
			OverheadBytes:         512,
			OverheadLatencyNanos:  int64(25 * time.Millisecond),
			TaskSuccesses:         18,
			Basis:                 observed,
		},
	}
}

func TestResultBudgetScoreMatrix(t *testing.T) {
	tests := []struct {
		name        string
		mutate      func(*ResultBudgetScoreInput)
		wantVerdict ResultBudgetScoreVerdict
		wantReason  ResultBudgetScoreReason
	}{
		{
			name:        "matched observed clean improvement",
			mutate:      func(in *ResultBudgetScoreInput) {},
			wantVerdict: ResultBudgetVerdictNetTrue,
			wantReason:  ResultBudgetReasonNetTrueObserved,
		},
		{
			name: "requested count reduction without observed cost improvement",
			mutate: func(in *ResultBudgetScoreInput) {
				in.Candidate.ResponseBytes = in.Baseline.ResponseBytes
				in.Candidate.OverheadBytes = 0
				in.Candidate.ToolLatencyNanos = in.Baseline.ToolLatencyNanos
				in.Candidate.BranchLatencyNanos = in.Baseline.BranchLatencyNanos
				in.Candidate.OverheadLatencyNanos = 0
				in.Candidate.BranchInputTokens = in.Baseline.BranchInputTokens
				in.Candidate.BranchOutputTokens = in.Baseline.BranchOutputTokens
				in.Candidate.BranchModelRoundTrips = in.Baseline.BranchModelRoundTrips
			},
			wantVerdict: ResultBudgetVerdictRefused,
			wantReason:  ResultBudgetReasonNoObservedGain,
		},
		{
			name: "byte improvement with latency overhead swallowing latency axis",
			mutate: func(in *ResultBudgetScoreInput) {
				in.Candidate.OverheadLatencyNanos = int64(300 * time.Millisecond)
			},
			wantVerdict: ResultBudgetVerdictRefused,
			wantReason:  ResultBudgetReasonCostRegression,
		},
		{
			name: "task success regression",
			mutate: func(in *ResultBudgetScoreInput) {
				in.Candidate.TaskSuccesses = in.Baseline.TaskSuccesses - 1
			},
			wantVerdict: ResultBudgetVerdictRefused,
			wantReason:  ResultBudgetReasonQualityRegression,
		},
		{
			name: "increased missing evidence corrections",
			mutate: func(in *ResultBudgetScoreInput) {
				in.Candidate.MissingEvidenceCorrections = 1
			},
			wantVerdict: ResultBudgetVerdictRefused,
			wantReason:  ResultBudgetReasonQualityRegression,
		},
		{
			name: "increased immediate refetches",
			mutate: func(in *ResultBudgetScoreInput) {
				in.Candidate.ImmediateRefetches = 1
			},
			wantVerdict: ResultBudgetVerdictRefused,
			wantReason:  ResultBudgetReasonQualityRegression,
		},
		{
			name: "increased overrides",
			mutate: func(in *ResultBudgetScoreInput) {
				in.Candidate.Overrides = 1
			},
			wantVerdict: ResultBudgetVerdictRefused,
			wantReason:  ResultBudgetReasonQualityRegression,
		},
		{
			name: "increased continuations",
			mutate: func(in *ResultBudgetScoreInput) {
				in.Candidate.Continuations = 1
			},
			wantVerdict: ResultBudgetVerdictRefused,
			wantReason:  ResultBudgetReasonQualityRegression,
		},
		{
			name: "workload digest mismatch",
			mutate: func(in *ResultBudgetScoreInput) {
				in.Candidate.Workload.WorkloadDigest = "sha256:workload-other"
			},
			wantVerdict: ResultBudgetVerdictRefused,
			wantReason:  ResultBudgetReasonProvenanceMismatch,
		},
		{
			name: "envelope digest mismatch",
			mutate: func(in *ResultBudgetScoreInput) {
				in.Candidate.Workload.EnvelopeDigest = "sha256:envelope-other"
			},
			wantVerdict: ResultBudgetVerdictRefused,
			wantReason:  ResultBudgetReasonProvenanceMismatch,
		},
		{
			name: "policy mismatch",
			mutate: func(in *ResultBudgetScoreInput) {
				in.Candidate.Policy.SHA256 = "sha256:policy-other"
			},
			wantVerdict: ResultBudgetVerdictRefused,
			wantReason:  ResultBudgetReasonProvenanceMismatch,
		},
		{
			name: "identical artifact ids",
			mutate: func(in *ResultBudgetScoreInput) {
				in.Candidate.ArtifactID = in.Baseline.ArtifactID
			},
			wantVerdict: ResultBudgetVerdictRefused,
			wantReason:  ResultBudgetReasonProvenanceMismatch,
		},
		{
			name: "sample count mismatch",
			mutate: func(in *ResultBudgetScoreInput) {
				in.Candidate.Samples = in.Baseline.Samples - 1
			},
			wantVerdict: ResultBudgetVerdictRefused,
			wantReason:  ResultBudgetReasonSampleMismatch,
		},
		{
			name: "missing provenance",
			mutate: func(in *ResultBudgetScoreInput) {
				in.Candidate.Workload.WorkloadDigest = ""
			},
			wantVerdict: ResultBudgetVerdictRefused,
			wantReason:  ResultBudgetReasonMissingProvenance,
		},
		{
			name: "estimated basis on improving axis refused",
			mutate: func(in *ResultBudgetScoreInput) {
				in.Candidate.Basis.ResponseBytes = ResultBudgetBasisEstimated
			},
			wantVerdict: ResultBudgetVerdictRefused,
			wantReason:  ResultBudgetReasonEstimatedBasis,
		},
		{
			name: "negative total",
			mutate: func(in *ResultBudgetScoreInput) {
				in.Candidate.ResponseBytes = -1
			},
			wantVerdict: ResultBudgetVerdictRefused,
			wantReason:  ResultBudgetReasonInvalidTotals,
		},
		{
			name: "overflowed total with overhead",
			mutate: func(in *ResultBudgetScoreInput) {
				in.Baseline.ResponseBytes = math.MaxInt64 - 10
				in.Baseline.OverheadBytes = 20
			},
			wantVerdict: ResultBudgetVerdictRefused,
			wantReason:  ResultBudgetReasonInvalidTotals,
		},
		{
			name: "zero samples",
			mutate: func(in *ResultBudgetScoreInput) {
				in.Baseline.Samples = 0
				in.Baseline.TaskSuccesses = 0
			},
			wantVerdict: ResultBudgetVerdictRefused,
			wantReason:  ResultBudgetReasonInvalidTotals,
		},
		{
			name: "contradictory task successes exceeding samples",
			mutate: func(in *ResultBudgetScoreInput) {
				in.Candidate.TaskSuccesses = in.Candidate.Samples + 1
			},
			wantVerdict: ResultBudgetVerdictRefused,
			wantReason:  ResultBudgetReasonInvalidTotals,
		},
		{
			name: "contradictory unavailable basis with non-zero total",
			mutate: func(in *ResultBudgetScoreInput) {
				in.Candidate.Basis.BranchInputTokens = ResultBudgetBasisUnavailable
			},
			wantVerdict: ResultBudgetVerdictRefused,
			wantReason:  ResultBudgetReasonInvalidTotals,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			in := baseScoreFixtureInput()
			tc.mutate(&in)
			card := ScoreResultBudgetPair(in)
			if card.Schema != ResultBudgetScorecardSchema {
				t.Fatalf("schema=%q want=%q", card.Schema, ResultBudgetScorecardSchema)
			}
			if card.Verdict != tc.wantVerdict || card.Reason != tc.wantReason {
				t.Fatalf("got=(%s, %s, %q) want=(%s, %s)", card.Verdict, card.Reason, card.Detail, tc.wantVerdict, tc.wantReason)
			}
		})
	}
}

func TestResultBudgetScoreDeterministicJSONAndUnitSeparation(t *testing.T) {
	in := baseScoreFixtureInput()
	first := ScoreResultBudgetPair(in)
	second := ScoreResultBudgetPair(in)

	b1, err := json.Marshal(first)
	if err != nil {
		t.Fatal(err)
	}
	b2, err := json.Marshal(second)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(b1, b2) {
		t.Fatalf("non-deterministic JSON output:\n%s\nvs\n%s", b1, b2)
	}

	unitsByAxis := make(map[string]string, len(first.CostAxes))
	for _, axis := range first.CostAxes {
		unitsByAxis[axis.Axis] = axis.Unit
	}
	wantUnits := map[string]string{
		"response_bytes":           "bytes",
		"latency_ns":               "ns",
		"branch_input_tokens":      "tokens",
		"branch_output_tokens":     "tokens",
		"branch_model_round_trips": "turns",
	}
	for axis, wantUnit := range wantUnits {
		if unitsByAxis[axis] != wantUnit {
			t.Fatalf("axis %q unit=%q want=%q", axis, unitsByAxis[axis], wantUnit)
		}
	}
}

func TestResultBudgetScoreMetricsRecordsQualitySignals(t *testing.T) {
	metrics := new(ResultBudgetMetrics)
	event := ResultBudgetMetricEvent{
		Tool:                      "github.search_issues",
		Contract:                  "/per_page",
		Reason:                    "pass",
		Mode:                      "enforce",
		Policy:                    ResultBudgetArtifact{Name: "thimble/default", Version: "1.0.0", SHA256: "sha256:policy-a"},
		RequestedItems:            10,
		EffectiveItems:            10,
		ActualItems:               10,
		ResponseBytes:             1024,
		TaskSucceeded:             true,
		MissingEvidenceCorrection: true,
	}
	if err := metrics.Record(event); err != nil {
		t.Fatal(err)
	}
	snap := metrics.Snapshot()
	if len(snap.Buckets) != 1 {
		t.Fatalf("buckets=%d want=1", len(snap.Buckets))
	}
	if snap.Buckets[0].TaskSuccesses != 1 || snap.Buckets[0].MissingEvidenceCorrections != 1 {
		t.Fatalf("unexpected quality counts: %+v", snap.Buckets[0])
	}
}
