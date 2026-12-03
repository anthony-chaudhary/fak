package trajctl

import "testing"

func TestVerifyBloatScorer(t *testing.T) {
	scorer := VerifyBloatScorer{}
	obj := Objective{ID: "obj-bloat", Status: StatusActive, Statement: "build kernel"}
	flatPrior := []ScoreRow{
		{ObjectiveID: "obj-bloat", Method: CommitScorerMethod, Value: 0.5, Witness: W3},
		{ObjectiveID: "obj-bloat", Method: CommitScorerMethod, Value: 0.5, Witness: W3},
	}

	// < 2 samples stays silent.
	if got := scorer.ScoreSamples(obj, []VerifySample{{VerifyDurationMs: 1000}}, flatPrior, 100); len(got) != 0 {
		t.Fatalf("expected <2 samples to stay silent, got %+v", got)
	}

	// Latency 2.5x spike + LOC +800 with flat W3 progress fires both rows.
	samples := []VerifySample{
		{VerifyDurationMs: 1000, Files: 10, LinesOfCode: 1000, PassedCount: 12},
		{VerifyDurationMs: 2500, Files: 14, LinesOfCode: 1800, PassedCount: 12},
	}
	rows := scorer.ScoreSamples(obj, samples, flatPrior, 200)
	if len(rows) != 2 || rows[0].Witness != W2 || rows[0].Method != VerifyBloatScorerMethod {
		t.Fatalf("expected 2 W2 bloat rows, got %+v", rows)
	}

	// Timeout fires even without duration multiplier.
	timeoutRows := scorer.ScoreSamples(obj, []VerifySample{
		{VerifyDurationMs: 500, Files: 10, LinesOfCode: 1000, PassedCount: 12},
		{VerifyDurationMs: 600, Files: 10, LinesOfCode: 1050, PassedCount: 12, TimedOut: true},
	}, flatPrior, 300)
	if len(timeoutRows) != 1 {
		t.Fatalf("expected 1 W2 timeout row, got %+v", timeoutRows)
	}

	// Rising W3 progress suppresses bloat warnings.
	risingPrior := []ScoreRow{
		{ObjectiveID: "obj-bloat", Method: CommitScorerMethod, Value: 0.5, Witness: W3},
		{ObjectiveID: "obj-bloat", Method: CommitScorerMethod, Value: 0.75, Witness: W3},
	}
	if got := scorer.ScoreSamples(obj, samples, risingPrior, 400); len(got) != 0 {
		t.Fatalf("expected rising W3 progress to suppress bloat rows, got %+v", got)
	}
}
