package dojo

import (
	"errors"
	"strings"
	"testing"
)

type stubRunLever struct {
	name string
	ins  []ScoredInput
	err  error
}

func (l stubRunLever) Name() string { return l.name }
func (l stubRunLever) Episodes(s Scenario) ([]ScoredInput, error) {
	if l.err != nil {
		return nil, l.err
	}
	return l.ins, nil
}

func TestRunWithGateAutoRevertsNonFloorRegression(t *testing.T) {
	band := DefaultCalibBand()
	scenarios := []Scenario{{Name: "corpus", Mode: "offline"}}
	baseLever := stubRunLever{
		name: "cache",
		ins: []ScoredInput{
			{
				Prediction: Prediction{Lever: "cache", Metric: "hit_rate", Claimed: 0.50},
				Outcome:    Outcome{Realized: 0.45, Sample: 25, Measured: true},
			},
		},
	}
	baseline, errs := Run(scenarios, []Lever{baseLever}, band)
	if len(errs) != 0 {
		t.Fatalf("unexpected baseline errors: %v", errs)
	}

	// Regression: non-floor estimate calib_err worsens (0.05 -> 0.30).
	regressedLever := stubRunLever{
		name: "cache",
		ins: []ScoredInput{
			{
				Prediction: Prediction{Lever: "cache", Metric: "hit_rate", Claimed: 0.75},
				Outcome:    Outcome{Realized: 0.45, Sample: 25, Measured: true},
			},
		},
	}
	res := RunWithGate(scenarios, []Lever{regressedLever}, band, baseline)
	if res.Decision != DecisionRevert || res.Kept {
		t.Fatalf("expected REVERT on non-floor regression, got decision=%s kept=%v reason=%q", res.Decision, res.Kept, res.Reason)
	}
	if !strings.Contains(res.Reason, "auto-reverted") {
		t.Errorf("expected auto-reverted reason, got %q", res.Reason)
	}
	if len(res.Episodes) != len(baseline) || res.Episodes[0].Claimed != baseline[0].Claimed {
		t.Fatalf("expected surviving episodes to revert to baseline, got %+v", res.Episodes)
	}
}

func TestRunWithGateKeepsNonFloorImprovement(t *testing.T) {
	band := DefaultCalibBand()
	scenarios := []Scenario{{Name: "corpus", Mode: "offline"}}
	baseLever := stubRunLever{
		name: "cache",
		ins: []ScoredInput{
			{
				Prediction: Prediction{Lever: "cache", Metric: "hit_rate", Claimed: 0.75},
				Outcome:    Outcome{Realized: 0.45, Sample: 25, Measured: true},
			},
		},
	}
	baseline, _ := Run(scenarios, []Lever{baseLever}, band)

	// Improvement: non-floor estimate calib_err drops (0.30 -> 0.02).
	improvedLever := stubRunLever{
		name: "cache",
		ins: []ScoredInput{
			{
				Prediction: Prediction{Lever: "cache", Metric: "hit_rate", Claimed: 0.47},
				Outcome:    Outcome{Realized: 0.45, Sample: 25, Measured: true},
			},
		},
	}
	res := RunWithGate(scenarios, []Lever{improvedLever}, band, baseline)
	if res.Decision != DecisionKeep || !res.Kept {
		t.Fatalf("expected KEEP on non-floor improvement, got decision=%s kept=%v reason=%q", res.Decision, res.Kept, res.Reason)
	}
	if res.EstDelta >= 0 || res.Delta >= 0 {
		t.Fatalf("expected negative delta on improvement, got delta=%v estDelta=%v", res.Delta, res.EstDelta)
	}
	if len(res.Episodes) != 1 || res.Episodes[0].Claimed != 0.47 {
		t.Fatalf("expected surviving episodes to be candidate, got %+v", res.Episodes)
	}
}

func TestRunWithGateRevertsOnErrorAndUnmeasured(t *testing.T) {
	band := DefaultCalibBand()
	scenarios := []Scenario{{Name: "corpus", Mode: "offline"}}
	baseline := []Episode{
		Score("corpus", Prediction{Lever: "cache", Metric: "hit_rate", Claimed: 0.50}, Outcome{Realized: 0.45, Sample: 25, Measured: true}, band),
	}

	errRes := RunWithGate(scenarios, []Lever{stubRunLever{name: "broken", err: errors.New("boom")}}, band, baseline)
	if errRes.Decision != DecisionRevert || errRes.Kept || len(errRes.Errors) != 1 {
		t.Fatalf("expected REVERT on lever error, got %+v", errRes)
	}

	unmeasuredLever := stubRunLever{
		name: "cache",
		ins: []ScoredInput{
			{
				Prediction: Prediction{Lever: "cache", Metric: "hit_rate", Claimed: 0.45},
				Outcome:    Outcome{Sample: 25, Measured: false},
			},
		},
	}
	unmRes := RunWithGate(scenarios, []Lever{unmeasuredLever}, band, baseline)
	if unmRes.Decision != DecisionRevert || unmRes.Kept {
		t.Fatalf("expected REVERT on unmeasured candidate, got %+v", unmRes)
	}
}
