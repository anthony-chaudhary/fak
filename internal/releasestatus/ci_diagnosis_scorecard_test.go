package releasestatus

import "testing"

func TestScoreCIBaseRedDiagnosis(t *testing.T) {
	clean := ScoreCIBaseRedDiagnosis(CIBaseRedWitness{
		Samples:   3,
		Diagnosed: 3,
	})
	if clean.Schema != CIBaseRedScorecardSchema {
		t.Fatalf("schema = %q, want %q", clean.Schema, CIBaseRedScorecardSchema)
	}
	if clean.Corpus[CIBaseRedDebtKey] != 0 {
		t.Fatalf("clean debt = %v, want 0 (%s)", clean.Corpus[CIBaseRedDebtKey], clean.Finding)
	}
	if !clean.OK {
		t.Fatalf("expected clean scorecard OK=true, got false: %+v", clean)
	}

	cold := ScoreCIBaseRedDiagnosis(CIBaseRedWitness{})
	if !cold.OK || cold.Corpus["cold_corpus"] != true || cold.Corpus["samples"] != 0 {
		t.Fatalf("unexpected cold corpus payload: %+v", cold)
	}

	degraded := ScoreCIBaseRedDiagnosis(CIBaseRedWitness{
		Samples:         4,
		Diagnosed:       1,
		Unavailable:     []string{"run-101"},
		DriftedRuns:     []string{"run-102"},
		UnverifiedFixes: []string{"run-103"},
	})
	if degraded.OK {
		t.Fatalf("expected degraded scorecard OK=false")
	}
	if degraded.Corpus[CIBaseRedDebtKey] != 3 {
		t.Fatalf("degraded debt = %v, want 3", degraded.Corpus[CIBaseRedDebtKey])
	}
}
