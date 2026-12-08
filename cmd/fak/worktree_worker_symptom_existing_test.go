package main

import (
	"io"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/workerworktree"
)

// fak-test:runtime fast est=1ms lane=default
func TestWorkerLandSymptomPreflightExistingDefersOnlyWithPackagesAndSelectors(t *testing.T) {
	cases := []struct {
		name      string
		paths     []string
		existing  []string
		selectors []string
		refused   bool
	}{
		{"packages and selectors defer", []string{"pkg/calc.go"}, []string{"./pkg"}, []string{"^TestAdd$"}, false},
		{"packages without selectors refuse", []string{"pkg/calc.go"}, []string{"./pkg"}, nil, true},
		{"selectors without packages refuse", []string{"pkg/calc.go"}, nil, []string{"^TestAdd$"}, true},
		{"changed test ignores existing mode", []string{"pkg/calc_test.go"}, []string{"./pkg"}, []string{"^TestAdd$"}, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res, refused := workerLandSymptomPreflightWith(tc.paths, tc.existing, tc.selectors)
			if refused != tc.refused {
				t.Fatalf("refused = %v (%+v), want %v", refused, res, tc.refused)
			}
			if refused && res.Code != "SYMPTOM_UNWITNESSED" {
				t.Fatalf("refusal code = %q, want SYMPTOM_UNWITNESSED", res.Code)
			}
		})
	}
}

// fak-test:runtime fast est=1ms lane=default
func TestWorkerLandExistingPackageFlagError(t *testing.T) {
	cases := []struct {
		name       string
		raw        []string
		normalized []string
		selectors  []string
		wantErr    bool
	}{
		{"absent flag is fine", nil, nil, nil, false},
		{"relative package with selector", []string{"./pkg"}, []string{"./pkg"}, []string{"^TestAdd$"}, false},
		{"blank value refuses", []string{"   "}, nil, []string{"^TestAdd$"}, true},
		{"absolute path refuses", []string{"/abs/pkg"}, []string{"/abs/pkg"}, []string{"^TestAdd$"}, true},
		{"parent segment refuses", []string{"./../pkg"}, []string{"./../pkg"}, []string{"^TestAdd$"}, true},
		{"wildcard refuses", []string{"./..."}, []string{"./..."}, []string{"^TestAdd$"}, true},
		{"package without selector refuses", []string{"./pkg"}, []string{"./pkg"}, nil, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			msg := workerLandExistingPackageFlagError(tc.raw, tc.normalized, tc.selectors)
			if (msg != "") != tc.wantErr {
				t.Fatalf("error = %q, want error=%v", msg, tc.wantErr)
			}
		})
	}
}

// fak-test:runtime fast est=1ms lane=default
func TestWorkerLandSymptomExistingVerdictFailsClosed(t *testing.T) {
	cases := []struct {
		name      string
		outcome   abi.WitnessOutcome
		detail    string
		wantOK    bool
		wantToken string
	}{
		{"confirmed lands", abi.WitnessConfirmed, "existing test witness: TestAdd failed at parent and passed at candidate", true, symptomVerdictConfirmed},
		{"refuted green at parent", abi.WitnessRefuted, "existing test witness: every selected test passed at parent", false, "SYMPTOM_PARENT_PASSED"},
		{"refuted matched no", abi.WitnessRefuted, "existing test witness: parent symptom selector matched no executed test", false, "SYMPTOM_NO_MATCH"},
		{"refuted candidate red", abi.WitnessRefuted, "existing test witness: candidate selected symptom test failed", false, "SYMPTOM_CANDIDATE_FAILED"},
		{"refuted testdata", abi.WitnessRefuted, "existing test witness: commit touches testdata fixtures", false, "SYMPTOM_TESTDATA_TOUCHED"},
		{"abstain timeout", abi.WitnessAbstain, "existing test witness: parent selected symptom test timed out", false, "SYMPTOM_TIMEOUT"},
		{"abstain other", abi.WitnessAbstain, "existing test witness: candidate could not load go.work", false, "SYMPTOM_OTHER"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res := workerLandSymptomExistingVerdict(tc.outcome, tc.detail)
			if res.OK != tc.wantOK {
				t.Fatalf("OK = %v (%+v), want %v", res.OK, res, tc.wantOK)
			}
			if res.SymptomVerdict != tc.wantToken {
				t.Fatalf("SymptomVerdict = %q, want %q", res.SymptomVerdict, tc.wantToken)
			}
			if !tc.wantOK && res.Code != "SYMPTOM_UNWITNESSED" {
				t.Fatalf("refusal code = %q, want SYMPTOM_UNWITNESSED", res.Code)
			}
			if !tc.wantOK && res.SymptomAdvisory != "" {
				t.Fatalf("refused land must not carry an abstain advisory: %q", res.SymptomAdvisory)
			}
		})
	}
}

// fak-test:runtime fast est=1ms lane=default
func TestWithSymptomVerdictCarriesSymptomWitness(t *testing.T) {
	symptom := workerworktree.Result{OK: true, SymptomVerdict: symptomVerdictConfirmed, SymptomWitness: "existing_test"}
	got := withSymptomVerdict(workerworktree.Result{OK: true}, symptom, io.Discard)
	if got.SymptomWitness != "existing_test" {
		t.Fatalf("SymptomWitness = %q, want existing_test", got.SymptomWitness)
	}

	plain := workerworktree.Result{OK: true, SymptomVerdict: symptomVerdictConfirmed}
	got = withSymptomVerdict(workerworktree.Result{OK: true}, plain, io.Discard)
	if got.SymptomWitness != "" {
		t.Fatalf("default path SymptomWitness = %q, want empty (byte-identical output)", got.SymptomWitness)
	}
}
