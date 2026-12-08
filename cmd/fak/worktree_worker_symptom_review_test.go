package main

import (
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

// fak-test:runtime fast est=1ms lane=default
func TestWorkerLandSymptomFinalVerdictRefusesInconclusiveExistingRun(t *testing.T) {
	cases := []struct {
		name     string
		outcome  abi.WitnessOutcome
		detail   string
		mode     string
		existing bool
		wantOK   bool
	}{
		{"abstain before mode set refuses", abi.WitnessAbstain, "could not inspect changed tests", "", true, false},
		{"confirmed without mode refuses", abi.WitnessConfirmed, "existing test witness: TestAdd failed at parent and passed at candidate", "", true, false},
		{"abstain timeout in existing mode refuses", abi.WitnessAbstain, "existing test witness: parent selected symptom test timed out", "existing_test", true, false},
		{"confirmed in existing mode lands", abi.WitnessConfirmed, "existing test witness: TestAdd failed at parent and passed at candidate", "existing_test", true, true},
		{"changed-test abstain keeps advisory", abi.WitnessAbstain, "symptom execution disabled", "changed_test", true, true},
		{"default path abstain keeps advisory", abi.WitnessAbstain, "could not inspect changed tests", "", false, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res := workerLandSymptomFinalVerdict(tc.outcome, tc.detail, tc.mode, tc.existing, 10*time.Minute)
			if res.OK != tc.wantOK {
				t.Fatalf("OK = %v (%+v), want %v", res.OK, res, tc.wantOK)
			}
			if !tc.wantOK && res.Code != "SYMPTOM_UNWITNESSED" {
				t.Fatalf("refusal code = %q, want SYMPTOM_UNWITNESSED", res.Code)
			}
		})
	}
}

// fak-test:runtime fast est=1ms lane=default
func TestWorkerLandSymptomReviewSubtypes(t *testing.T) {
	cases := map[string]string{
		"existing test witness: parent rerun: not reproducible at parent: TestAdd did not fail again on rerun":                      "SYMPTOM_NOT_REPRODUCIBLE",
		"existing test witness: commit changes expectation files (go.mod, go.sum, go.work, or a non-Go file in a selected package)": "SYMPTOM_EXPECTATION_CHANGED",
		"existing test witness: candidate parent is not the land base (multi-commit candidate)":                                     "SYMPTOM_BASE_MISMATCH",
		"existing test witness: selector must be an anchored exact test name (^Name$ or ^(A|B)$ with Test, Example or Fuzz names)":  "SYMPTOM_SELECTOR_UNSUPPORTED",
		"existing test witness: subtest selector not supported (top-level tests only)":                                              "SYMPTOM_SELECTOR_UNSUPPORTED",
		"existing test witness: selected package directory not found in candidate tree":                                             "SYMPTOM_PACKAGE_MISSING",
		"existing test witness: selected test passed at parent: TestSub":                                                            "SYMPTOM_PARENT_PASSED",
		"existing test witness: land base not given (pass --base-sha)":                                                              "SYMPTOM_BASE_UNKNOWN",
	}
	for detail, want := range cases {
		if got := symptomSubtype(detail); got != want {
			t.Errorf("symptomSubtype(%q) = %q, want %q", detail, got, want)
		}
	}
}
