package bench

import (
	"encoding/json"
	"math"
	"os"
	"reflect"
	"testing"
)

// fak-test:runtime fast est=50ms lane=default
func TestEvidenceState(t *testing.T) {
	tests := []struct {
		name                string
		observation         EvidenceObservation
		target              float64
		state               EvidenceState
		reason              EvidenceReason
		action              EvidenceAction
		additionalSamples   uint64
		additionalSuccesses uint64
	}{
		{"not measured", evidenceObservation(0, 0), .8, EvidenceNotMeasured, ReasonNotMeasured, ActionMeasure, 0, 0},
		{"no counterexample", evidenceObservation(10, 10), .8, EvidenceNoCounterexample, ReasonNoCounterexample, ActionAddCounterexamples, 0, 0},
		{"finite sample", evidenceObservation(9, 10, "known/tool-denial"), .8, EvidenceFiniteSampleLimited, ReasonFiniteSample, ActionCollectSamples, 60, 54},
		{"signal limited", evidenceObservation(8, 10, "known/tool-denial"), .8, EvidenceSignalLimited, ReasonSignalLimited, ActionChangeMechanism, 0, 0},
		{"certified", evidenceObservation(95, 100, "known/a", "known/b", "known/c"), .8, EvidenceCertified, ReasonCertified, ActionAccept, 0, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			receipt := AssessEvidence(EvidenceRequest{Metric: "judge agreement", Target: tt.target, Candidate: tt.observation})
			if receipt.Candidate.State != tt.state || receipt.Candidate.Reason != tt.reason || receipt.Candidate.Action != tt.action {
				t.Fatalf("state/reason/action=%q/%q/%q want=%q/%q/%q receipt=%+v", receipt.Candidate.State, receipt.Candidate.Reason, receipt.Candidate.Action, tt.state, tt.reason, tt.action, receipt)
			}
			if tt.state == EvidenceCertified {
				if !receipt.Accepted || receipt.Refusal != nil {
					t.Fatalf("certified state not accepted: %+v", receipt)
				}
			} else if receipt.Accepted || receipt.Refusal == nil || receipt.Refusal.Reason != tt.reason || receipt.Refusal.Action != tt.action {
				t.Fatalf("state refusal lost reason/action binding: %+v", receipt)
			}
			if tt.additionalSamples == 0 {
				if receipt.Candidate.AdditionalSamples != nil {
					t.Fatalf("unexpected additional samples: %d", *receipt.Candidate.AdditionalSamples)
				}
				if receipt.Candidate.AdditionalSuccesses != nil {
					t.Fatalf("unexpected additional successes: %d", *receipt.Candidate.AdditionalSuccesses)
				}
			} else if receipt.Candidate.AdditionalSamples == nil || *receipt.Candidate.AdditionalSamples != tt.additionalSamples ||
				receipt.Candidate.AdditionalSuccesses == nil || *receipt.Candidate.AdditionalSuccesses != tt.additionalSuccesses {
				t.Fatalf("additional samples/successes=%v/%v want=%d/%d", receipt.Candidate.AdditionalSamples, receipt.Candidate.AdditionalSuccesses, tt.additionalSamples, tt.additionalSuccesses)
			}
		})
	}

	t.Run("exact ceil near floating boundary", func(t *testing.T) {
		observation := evidenceObservation(9, 10, "known/tool-denial")
		requirement, overflow := sameRateRequirementFor(observation, .8)
		if overflow || requirement.TotalSamples != 70 || requirement.AdditionalSamples != 60 || requirement.AdditionalSuccesses != 54 {
			t.Fatalf("requirement=%+v overflow=%v, want total=70 add=60/54", requirement, overflow)
		}
		if lower := wilsonLower95(54, 60); lower >= .8 {
			t.Fatalf("previous realizable 9/10 point unexpectedly certifies: %g", lower)
		}
		if lower := wilsonLower95(9+requirement.AdditionalSuccesses, 10+requirement.AdditionalSamples); lower < .8 {
			t.Fatalf("projected qualified successes do not certify: %g", lower)
		}

		// float64 rounds this observed rate to exactly 0.5, while the integer
		// counts retain one success above 0.5. The state comparison must use the
		// counts, not the rounded display value.
		boundary := evidenceObservation(1<<53+1, 1<<54, "known/boundary")
		if got := float64(boundary.Successes) / float64(boundary.Samples); got != .5 {
			t.Fatalf("fixture no longer straddles the float boundary: %g", got)
		}
		if got := compareRateToTarget(boundary, .5); got <= 0 {
			t.Fatalf("exact count comparison=%d, want positive", got)
		}
	})

	t.Run("typed refusals remain finite JSON", func(t *testing.T) {
		valid := evidenceObservation(95, 100, "known/a")
		invalidBaseline := EvidenceObservation{Successes: 95, Samples: 100, Counterexamples: 1}
		overflowBaseline := evidenceObservation(900000000001, 1000000000000, "known/overflow")
		for _, tt := range []struct {
			name    string
			request EvidenceRequest
			code    string
			reason  EvidenceReason
			action  EvidenceAction
		}{
			{"metric", EvidenceRequest{Metric: "", Target: .8, Candidate: valid}, "invalid_metric", ReasonInvalidMetric, ActionCorrectInput},
			{"target zero", EvidenceRequest{Metric: "judge", Target: 0, Candidate: valid}, "invalid_target", ReasonInvalidTarget, ActionCorrectInput},
			{"target one", EvidenceRequest{Metric: "judge", Target: 1, Candidate: valid}, "invalid_target", ReasonInvalidTarget, ActionCorrectInput},
			{"target nan", EvidenceRequest{Metric: "judge", Target: math.NaN(), Candidate: valid}, "invalid_target", ReasonInvalidTarget, ActionCorrectInput},
			{"target infinity", EvidenceRequest{Metric: "judge", Target: math.Inf(1), Candidate: valid}, "invalid_target", ReasonInvalidTarget, ActionCorrectInput},
			{"invalid counts", EvidenceRequest{Metric: "judge", Target: .8, Candidate: EvidenceObservation{Successes: 2, Samples: 1}}, "invalid_counts", ReasonInvalidCounts, ActionCorrectInput},
			{"count id mismatch", EvidenceRequest{Metric: "judge", Target: .8, Candidate: EvidenceObservation{Successes: 1, Samples: 1, Counterexamples: 1}}, "counterexample_count_mismatch", ReasonCountIDMismatch, ActionCorrectInput},
			{"noncanonical id", EvidenceRequest{Metric: "judge", Target: .8, Candidate: evidenceObservation(1, 1, " known/a")}, "invalid_counterexample_id", ReasonInvalidID, ActionCorrectInput},
			{"duplicate id", EvidenceRequest{Metric: "judge", Target: .8, Candidate: evidenceObservation(2, 2, "known/a", "known/a")}, "duplicate_counterexample_id", ReasonDuplicateID, ActionCorrectInput},
			{"invalid baseline", EvidenceRequest{Metric: "judge", Target: .8, Candidate: valid, Baseline: &invalidBaseline}, "invalid_baseline", ReasonCountIDMismatch, ActionCorrectInput},
			{"arithmetic overflow", EvidenceRequest{Metric: "judge", Target: .9, Candidate: overflowBaseline}, "numeric_overflow", ReasonNumericOverflow, ActionCorrectInput},
			{"baseline arithmetic overflow", EvidenceRequest{Metric: "judge", Target: .9, Candidate: evidenceObservation(99, 100, "known/a"), Baseline: &overflowBaseline}, "baseline_numeric_overflow", ReasonNumericOverflow, ActionCorrectInput},
		} {
			t.Run(tt.name, func(t *testing.T) {
				receipt := AssessEvidence(tt.request)
				if receipt.Accepted || receipt.Refusal == nil {
					t.Fatalf("expected typed refusal: %+v", receipt)
				}
				if receipt.Refusal.Code != tt.code || receipt.Refusal.Reason != tt.reason || receipt.Refusal.Action != tt.action {
					t.Fatalf("refusal code/reason/action=%q/%q/%q want=%q/%q/%q receipt=%+v", receipt.Refusal.Code, receipt.Refusal.Reason, receipt.Refusal.Action, tt.code, tt.reason, tt.action, receipt)
				}
				if _, err := json.Marshal(receipt); err != nil {
					t.Fatalf("refusal is not finite JSON: %v (%+v)", err, receipt)
				}
			})
		}
	})
}

// fak-test:runtime fast est=50ms lane=default
func TestEvidenceProgress(t *testing.T) {
	uncalibrated := evidenceObservation(100, 100)
	calibrated := evidenceObservation(95, 100, "known/a", "known/b")
	tests := []struct {
		name      string
		baseline  EvidenceObservation
		candidate EvidenceObservation
		kind      string
		accepted  bool
		declined  bool
		action    EvidenceAction
	}{
		{"first coverage despite decline", uncalibrated, calibrated, "first_counterexample_coverage", true, true, ActionAccept},
		{"first coverage still finite", uncalibrated, evidenceObservation(9, 10, "known/a"), "first_counterexample_coverage", false, true, ActionCollectSamples},
		{"calibrated decline", calibrated, evidenceObservation(94, 100, "known/a", "known/b", "known/c"), "calibrated_metric_decline", false, true, ActionChangeMechanism},
		{"lost all coverage", calibrated, evidenceObservation(100, 100), "lost_counterexample_coverage", false, false, ActionAddCounterexamples},
		{"swapped coverage", calibrated, evidenceObservation(96, 100, "known/a", "known/c"), "lost_counterexample_coverage", false, false, ActionAddCounterexamples},
		{"partial coverage", calibrated, evidenceObservation(96, 100, "known/a"), "lost_counterexample_coverage", false, false, ActionAddCounterexamples},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			receipt := AssessEvidence(EvidenceRequest{Metric: "judge agreement", Target: .8, Candidate: tt.candidate, Baseline: &tt.baseline})
			if receipt.Progress == nil || receipt.Progress.Kind != tt.kind || receipt.Progress.MetricDeclined != tt.declined || receipt.Progress.Action != tt.action || receipt.Accepted != tt.accepted {
				t.Fatalf("unexpected progress receipt: %+v", receipt)
			}
		})
	}
}

// fak-test:runtime fast est=50ms lane=default
func TestEvidenceReceipt(t *testing.T) {
	baseline := evidenceObservation(95, 100, "known/a", "known/b")
	want := []EvidenceReceipt{
		AssessEvidence(EvidenceRequest{Metric: "judge agreement", Target: .8, Candidate: baseline}),
		AssessEvidence(EvidenceRequest{Metric: "judge agreement", Target: .8, Candidate: evidenceObservation(100, 100), Baseline: &baseline}),
	}
	raw, err := os.ReadFile("testdata/evidence_state_receipt.json")
	if err != nil {
		t.Fatal(err)
	}
	var got []EvidenceReceipt
	if err := json.Unmarshal(raw, &got); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, want) {
		pretty, _ := json.MarshalIndent(want, "", "  ")
		t.Fatalf("golden mismatch; want:\n%s", pretty)
	}

	request := EvidenceRequest{Metric: "judge agreement", Target: .8, Candidate: baseline, Baseline: &baseline}
	receipt := AssessEvidence(request)
	request.Candidate.CounterexampleIDs[0] = "mutated/candidate"
	request.Baseline.CounterexampleIDs[0] = "mutated/baseline"
	if receipt.Request.Candidate.CounterexampleIDs[0] != "known/a" || receipt.Candidate.Observation.CounterexampleIDs[0] != "known/a" ||
		receipt.Request.Baseline.CounterexampleIDs[0] != "known/a" || receipt.Baseline.Observation.CounterexampleIDs[0] != "known/a" {
		t.Fatalf("receipt retained mutable counterexample identity aliases: %+v", receipt)
	}
}

func evidenceObservation(successes, samples uint64, ids ...string) EvidenceObservation {
	return EvidenceObservation{Successes: successes, Samples: samples, Counterexamples: uint64(len(ids)), CounterexampleIDs: ids}
}
