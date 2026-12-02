package armbench

import (
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

// fak-test:runtime fast est=100ms lane=default
func TestComparisonLedgerRoundTripAndVerifiedArtifacts(t *testing.T) {
	aPath, aSHA := writeComparisonRun(t, DemoManifest(), &FakeGrader{})
	bPath, bSHA := writeComparisonRun(t, DemoManifest(), &FakeGrader{})
	ledger, err := BuildComparisonLedger(comparisonRequest(aPath, aSHA, bPath, bSHA))
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(ledger.Classes, []string{DriftNoRegression}) {
		t.Fatalf("classes = %v", ledger.Classes)
	}
	first, err := MarshalComparisonLedger(ledger)
	if err != nil {
		t.Fatal(err)
	}
	back, err := UnmarshalComparisonLedger(first)
	if err != nil {
		t.Fatal(err)
	}
	second, err := MarshalComparisonLedger(back)
	if err != nil {
		t.Fatal(err)
	}
	if string(first) != string(second) || back.LedgerSHA256 != ledger.LedgerSHA256 {
		t.Fatal("comparison ledger did not retain bytes and hash across round trip")
	}
	if ledger.A.RunSHA256 != aSHA || ledger.B.RunSHA256 != bSHA || ledger.A.ReportSHA256 == "" {
		t.Fatalf("actual artifact bindings missing: %+v", ledger)
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestComparisonLedgerDistinguishesModelDriftFromMeasuredRegression(t *testing.T) {
	base := DemoManifest()
	aPath, aSHA := writeComparisonRun(t, base, &FakeGrader{})
	modelChanged := DemoManifest()
	modelChanged.Model.Snapshot = "fake-deterministic-v2"
	bPath, bSHA := writeComparisonRun(t, modelChanged, &FakeGrader{})
	modelLedger, err := BuildComparisonLedger(comparisonRequest(aPath, aSHA, bPath, bSHA))
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(modelLedger.Classes, []string{DriftModel}) || len(modelLedger.Regressions) != 0 {
		t.Fatalf("model change misclassified: %+v", modelLedger)
	}

	regressedPath, regressedSHA := writeComparisonRun(t, base, &FakeGrader{FailArm: base.Arms[0].ID})
	regressed, err := BuildComparisonLedger(comparisonRequest(aPath, aSHA, regressedPath, regressedSHA))
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(regressed.Classes, []string{DriftMeasuredRegression}) || len(regressed.Regressions) == 0 {
		t.Fatalf("comparable measured regression misclassified: %+v", regressed)
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestComparisonLedgerRefusesMissingOrMismatchedArtifact(t *testing.T) {
	aPath, aSHA := writeComparisonRun(t, DemoManifest(), &FakeGrader{})
	req := comparisonRequest(aPath, aSHA, filepath.Join(t.TempDir(), "missing.json"), aSHA)
	_, err := BuildComparisonLedger(req)
	var refusal *RefusalError
	if !errors.As(err, &refusal) || refusal.Reason != ReasonComparisonArtifactMissing {
		t.Fatalf("missing artifact error = %v", err)
	}
	req.B = ComparisonArtifactInput{Path: aPath, ExpectedSHA256: "sha256:" + string(make([]byte, 64))}
	_, err = BuildComparisonLedger(req)
	if !errors.As(err, &refusal) || refusal.Reason != ReasonComparisonArtifactDigest {
		t.Fatalf("digest mismatch error = %v", err)
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestComparisonLedgerAbstainsWithoutEqualPairedCoverage(t *testing.T) {
	base := DemoManifest()
	aRun, err := Execute(context.Background(), base, DemoCorpus(), &FakeProvider{}, &FakeGrader{}, Options{})
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name       string
		mutate     func(*Run)
		wantReason string
	}{
		{
			name: "zero graded",
			mutate: func(run *Run) {
				for i := range run.Trials {
					if run.Trials[i].ArmID == base.Arms[0].ID {
						run.Trials[i].Response.Failure = "fixture unavailable"
					}
				}
			},
			wantReason: "zero_graded_rows",
		},
		{
			name: "different measured counts",
			mutate: func(run *Run) {
				for i := range run.Trials {
					if run.Trials[i].ArmID == base.Arms[0].ID {
						run.Trials[i].Response.Failure = "fixture unavailable"
						break
					}
				}
			},
			wantReason: "measured_key_coverage_mismatch",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			bRun := *aRun
			bRun.Trials = append([]TrialResult(nil), aRun.Trials...)
			tc.mutate(&bRun)
			aPath, aSHA := writeComparisonRunValue(t, aRun)
			bPath, bSHA := writeComparisonRunValue(t, &bRun)
			ledger, err := BuildComparisonLedger(comparisonRequest(aPath, aSHA, bPath, bSHA))
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(ledger.Classes, []string{DriftMeasurementAbstained}) || len(ledger.Regressions) != 0 {
				t.Fatalf("unsafe measurement verdict: %+v", ledger)
			}
			found := false
			for _, abstention := range ledger.Abstentions {
				if abstention.ArmID == base.Arms[0].ID && abstention.Reason == tc.wantReason {
					found = true
				}
			}
			if !found {
				t.Fatalf("missing %q abstention: %+v", tc.wantReason, ledger.Abstentions)
			}
		})
	}

	left, right := *aRun, *aRun
	left.Trials = append([]TrialResult(nil), aRun.Trials...)
	right.Trials = append([]TrialResult(nil), aRun.Trials...)
	changed := 0
	for i := range left.Trials {
		if left.Trials[i].ArmID != base.Arms[0].ID {
			continue
		}
		if changed == 0 {
			left.Trials[i].Response.Failure = "left fixture unavailable"
		} else if changed == 1 {
			right.Trials[i].Response.Failure = "right fixture unavailable"
			break
		}
		changed++
	}
	leftPath, leftSHA := writeComparisonRunValue(t, &left)
	rightPath, rightSHA := writeComparisonRunValue(t, &right)
	ledger, err := BuildComparisonLedger(comparisonRequest(leftPath, leftSHA, rightPath, rightSHA))
	if err != nil {
		t.Fatal(err)
	}
	if len(ledger.Abstentions) == 0 || ledger.Abstentions[0].Reason != "measured_key_coverage_mismatch" || ledger.Abstentions[0].AMeasured != ledger.Abstentions[0].BMeasured {
		t.Fatalf("equal-count disjoint coverage did not abstain: %+v", ledger.Abstentions)
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestComparisonLedgerDiffsPersistedReceiptsDeterministically(t *testing.T) {
	aPath, aSHA := writeComparisonRun(t, DemoManifest(), &FakeGrader{})
	bPath, bSHA := writeComparisonRun(t, DemoManifest(), &FakeGrader{})
	stable, err := BuildComparisonLedger(comparisonRequest(aPath, aSHA, bPath, bSHA))
	if err != nil {
		t.Fatal(err)
	}
	changedManifest := DemoManifest()
	changedManifest.Model.Snapshot = "fake-deterministic-v2"
	cPath, cSHA := writeComparisonRun(t, changedManifest, &FakeGrader{})
	changed, err := BuildComparisonLedger(comparisonRequest(aPath, aSHA, cPath, cSHA))
	if err != nil {
		t.Fatal(err)
	}
	diff, err := DiffComparisonLedgers(stable, changed)
	if err != nil {
		t.Fatal(err)
	}
	if diff.Same || diff.SameReportPair || !reflect.DeepEqual(diff.BClasses, []string{DriftModel}) {
		t.Fatalf("diff = %+v", diff)
	}
	first, err := MarshalComparisonLedgerDiff(diff)
	if err != nil {
		t.Fatal(err)
	}
	second, err := MarshalComparisonLedgerDiff(diff)
	if err != nil || string(first) != string(second) {
		t.Fatal("persisted ledger diff is not deterministic")
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestComparisonLedgerStrictProvenanceAndDuplicateKeys(t *testing.T) {
	missing := []byte(`{"a":{"redacted":true,"command":["fak"],"worker":"a","environment":[],"modules":[]},"b":{"redacted":true,"command":["fak"],"worker":"b","environment":[],"modules":[]}}`)
	if _, err := UnmarshalComparisonProvenance(missing); err == nil || !strings.Contains(err.Error(), "environment must name") {
		t.Fatalf("empty environment/modules accepted: %v", err)
	}
	duplicate := []byte(`{"a":{"redacted":true,"command":["fak"],"worker":"a","worker":"shadow","environment":[{"name":"os","value":"fixture"}],"modules":[{"name":"fak","value":"v1"}]},"b":{"redacted":true,"command":["fak"],"worker":"b","environment":[{"name":"os","value":"fixture"}],"modules":[{"name":"fak","value":"v1"}]}}`)
	if _, err := UnmarshalComparisonProvenance(duplicate); err == nil || !strings.Contains(err.Error(), "duplicate object key") {
		t.Fatalf("duplicate nested key accepted: %v", err)
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestComparisonLedgerRejectsDuplicateRunObjectKeys(t *testing.T) {
	aPath, aSHA := writeComparisonRun(t, DemoManifest(), &FakeGrader{})
	b, err := os.ReadFile(aPath)
	if err != nil {
		t.Fatal(err)
	}
	duplicate := []byte(strings.Replace(string(b), `"schema":`, `"schema":"shadow","schema":`, 1))
	bPath := filepath.Join(t.TempDir(), "duplicate-run.json")
	if err := os.WriteFile(bPath, duplicate, 0o600); err != nil {
		t.Fatal(err)
	}
	_, err = BuildComparisonLedger(comparisonRequest(aPath, aSHA, bPath, digestComparisonBytes(duplicate)))
	if err == nil || !strings.Contains(err.Error(), "duplicate object key") {
		t.Fatalf("duplicate run key accepted: %v", err)
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestComparisonLedgerPersistedClaimsMustDeriveFromEvidence(t *testing.T) {
	aPath, aSHA := writeComparisonRun(t, DemoManifest(), &FakeGrader{})
	bPath, bSHA := writeComparisonRun(t, DemoManifest(), &FakeGrader{})
	base, err := BuildComparisonLedger(comparisonRequest(aPath, aSHA, bPath, bSHA))
	if err != nil {
		t.Fatal(err)
	}
	valid, err := MarshalComparisonLedger(base)
	if err != nil {
		t.Fatal(err)
	}
	duplicate := strings.Replace(string(valid), `"schema":`, `"schema":"shadow","schema":`, 1)
	if _, err := UnmarshalComparisonLedger([]byte(duplicate)); err == nil || !strings.Contains(err.Error(), "duplicate object key") {
		t.Fatalf("duplicate ledger key accepted: %v", err)
	}

	for _, tc := range []struct {
		name   string
		mutate func(*ComparisonLedger)
	}{
		{"duplicate classes", func(l *ComparisonLedger) { l.Classes = []string{DriftNoRegression, DriftNoRegression} }},
		{"unbound regression", func(l *ComparisonLedger) {
			l.Classes = []string{DriftMeasuredRegression}
			l.Regressions = []MeasuredRegression{{ArmID: l.Measurements[0].ArmID, Metric: "mean_score", A: 1, B: 0, SampleCount: l.Measurements[0].AMeasured + 1}}
		}},
		{"undisclosed provenance drift", func(l *ComparisonLedger) { l.Provenance.B.Worker = "different-worker" }},
		{"contradictory paired coverage", func(l *ComparisonLedger) { l.Measurements[0].Paired = false }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			copy := *base
			copy.Classes = append([]string(nil), base.Classes...)
			copy.Regressions = append([]MeasuredRegression(nil), base.Regressions...)
			copy.Measurements = append([]MeasurementCoverage(nil), base.Measurements...)
			tc.mutate(&copy)
			copy.LedgerSHA256, err = comparisonLedgerDigest(&copy)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := MarshalComparisonLedger(&copy); err == nil {
				t.Fatal("contradictory persisted claim was accepted")
			}
		})
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestComparisonLedgerRejectsReversedRegressionAfterRehash(t *testing.T) {
	manifest := DemoManifest()
	aPath, aSHA := writeComparisonRun(t, manifest, &FakeGrader{})
	bPath, bSHA := writeComparisonRun(t, manifest, &FakeGrader{FailArm: manifest.Arms[0].ID})
	base, err := BuildComparisonLedger(comparisonRequest(aPath, aSHA, bPath, bSHA))
	if err != nil {
		t.Fatal(err)
	}
	if len(base.Regressions) < 2 {
		t.Fatalf("fixture needs two regression rows: %+v", base.Regressions)
	}
	coverageIndex := -1
	for i := range base.Measurements {
		if base.Measurements[i].ArmID == base.Regressions[0].ArmID {
			coverageIndex = i
			break
		}
	}
	if coverageIndex < 0 {
		t.Fatal("regression arm has no coverage")
	}

	for _, tc := range []struct {
		name   string
		mutate func(*ComparisonLedger)
	}{
		{"missing", func(l *ComparisonLedger) { l.Regressions = l.Regressions[1:] }},
		{"reordered", func(l *ComparisonLedger) { l.Regressions[0], l.Regressions[1] = l.Regressions[1], l.Regressions[0] }},
		{"reversed", func(l *ComparisonLedger) {
			l.Regressions[0].A, l.Regressions[0].B = l.Regressions[0].B, l.Regressions[0].A
		}},
		{"mismatched", func(l *ComparisonLedger) { l.Regressions[0].B = 0.25 }},
		{"aggregate tamper", func(l *ComparisonLedger) {
			l.Measurements[coverageIndex].BMeanScore = l.Measurements[coverageIndex].AMeanScore
		}},
		{"domain invalid", func(l *ComparisonLedger) { l.Measurements[0].APassRate = 1.1 }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			copy := *base
			copy.Regressions = append([]MeasuredRegression(nil), base.Regressions...)
			copy.Measurements = append([]MeasurementCoverage(nil), base.Measurements...)
			tc.mutate(&copy)
			copy.LedgerSHA256, err = comparisonLedgerDigest(&copy)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := MarshalComparisonLedger(&copy); err == nil {
				t.Fatal("rehashed regression tamper was accepted")
			}
		})
	}
	copy := *base
	copy.Measurements = append([]MeasurementCoverage(nil), base.Measurements...)
	copy.Measurements[0].AMeanScore = math.Inf(1)
	if _, err := MarshalComparisonLedger(&copy); err == nil {
		t.Fatal("non-finite aggregate was accepted")
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestComparisonLedgerRejectsOutOfDomainRawScore(t *testing.T) {
	run, err := Execute(context.Background(), DemoManifest(), DemoCorpus(), &FakeProvider{}, &FakeGrader{}, Options{})
	if err != nil {
		t.Fatal(err)
	}
	run.Trials[0].Judgment.Score = 2
	aPath, aSHA := writeComparisonRun(t, DemoManifest(), &FakeGrader{})
	bPath, bSHA := writeComparisonRunValue(t, run)
	_, err = BuildComparisonLedger(comparisonRequest(aPath, aSHA, bPath, bSHA))
	if err == nil || !strings.Contains(err.Error(), "out-of-domain score") {
		t.Fatalf("invalid raw score accepted: %v", err)
	}
}

func writeComparisonRun(t *testing.T, manifest *Manifest, grader Grader) (string, string) {
	t.Helper()
	run, err := Execute(context.Background(), manifest, DemoCorpus(), &FakeProvider{}, grader, Options{})
	if err != nil {
		t.Fatal(err)
	}
	return writeComparisonRunValue(t, run)
}

func writeComparisonRunValue(t *testing.T, run *Run) (string, string) {
	t.Helper()
	b, err := MarshalRun(run)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "run.json")
	if err := os.WriteFile(path, b, 0o600); err != nil {
		t.Fatal(err)
	}
	return path, digestComparisonBytes(b)
}

func comparisonRequest(aPath, aSHA, bPath, bSHA string) ComparisonLedgerRequest {
	p := ExecutionProvenance{
		Redacted:    true,
		Command:     []string{"fak", "armbench", "run", "--manifest", "[redacted-path]"},
		Worker:      "worker-a",
		Environment: []ProvenanceField{{Name: "os", Value: "fixture"}},
		Modules:     []ProvenanceField{{Name: "fak", Value: "70032d4a"}},
	}
	return ComparisonLedgerRequest{
		ObservedAt: "2026-12-02T00:00:00Z",
		A:          ComparisonArtifactInput{Path: aPath, ExpectedSHA256: aSHA},
		B:          ComparisonArtifactInput{Path: bPath, ExpectedSHA256: bSHA},
		Provenance: ComparisonProvenance{A: p, B: p},
	}
}
