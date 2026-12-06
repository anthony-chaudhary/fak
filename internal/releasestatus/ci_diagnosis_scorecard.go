package releasestatus

import (
	"fmt"

	"github.com/anthony-chaudhary/fak/pkg/scorecard"
)

const (
	CIBaseRedScorecardSchema = "fak-ci-basered-diagnosis-scorecard/1"
	CIBaseRedDebtKey         = "ci_basered_diagnosis_debt"
)

type CIBaseRedWitness struct {
	Samples         int      `json:"samples"`
	Diagnosed       int      `json:"diagnosed"`
	Unavailable     []string `json:"unavailable,omitempty"`
	DriftedRuns     []string `json:"drifted_runs,omitempty"`
	UnverifiedFixes []string `json:"unverified_fixes,omitempty"`
}

func ScoreCIBaseRedDiagnosis(w CIBaseRedWitness) scorecard.Payload {
	adoptionDefects := make([]string, 0, len(w.Unavailable)+1)
	for _, u := range w.Unavailable {
		if u != "" {
			adoptionDefects = append(adoptionDefects, "unavailable_diagnosis:"+u)
		}
	}
	if w.Samples > 0 && w.Diagnosed == 0 && len(adoptionDefects) == 0 {
		adoptionDefects = append(adoptionDefects, "zero_diagnosed_samples")
	}

	reliabilityDefects := make([]string, 0, len(w.DriftedRuns)+len(w.UnverifiedFixes))
	for _, d := range w.DriftedRuns {
		if d != "" {
			reliabilityDefects = append(reliabilityDefects, "drifted_run:"+d)
		}
	}
	for _, u := range w.UnverifiedFixes {
		if u != "" {
			reliabilityDefects = append(reliabilityDefects, "unverified_actionability:"+u)
		}
	}

	driftDefects := ciBaseRedTaxonomyDriftDefects()

	adoption := scorecard.KPI{
		Key:     "adoption_floor",
		Score:   kpiFloorScore(w.Samples, len(adoptionDefects)),
		Defects: adoptionDefects,
	}
	reliability := scorecard.KPI{
		Key:     "diagnosis_reliability",
		Score:   kpiFloorScore(max(w.Samples, 1), len(reliabilityDefects)),
		Defects: reliabilityDefects,
	}
	drift := scorecard.KPI{
		Key:     "taxonomy_drift",
		Score:   kpiFloorScore(3, len(driftDefects)),
		Defects: driftDefects,
	}

	debt := len(adoptionDefects) + len(reliabilityDefects) + len(driftDefects)
	finding := fmt.Sprintf("ci_basered_diagnosis_debt %d = %d adoption + %d reliability + %d drift",
		debt, len(adoptionDefects), len(reliabilityDefects), len(driftDefects))
	findingClean := fmt.Sprintf("CI base-red diagnosis healthy: %d/%d diagnosed, 0 unavailable, 0 drifted runs, canonical failure probes green", w.Diagnosed, w.Samples)
	if w.Samples == 0 {
		findingClean = "cold corpus: 0 CI_BASE_RED ledger samples; canonical failure probes green"
	}
	return scorecard.Fold(CIBaseRedScorecardSchema, []scorecard.KPI{adoption, reliability, drift}, CIBaseRedDebtKey, nil, scorecard.Messages{
		Finding:         finding,
		Reason:          finding,
		FindingClean:    findingClean,
		NextAction:      "retire worst-first: resolve unavailable CI_BASE_RED log reads, bind diagnosis to exact run SHA, and ensure every diagnosed cause emits a reproducer",
		NextActionClean: "hold the line: keep CI_BASE_RED diagnosis bound to exact Actions run conclusions and reproducers",
		ExtraCorpus: map[string]any{
			"cold_corpus": w.Samples == 0,
			"samples":     w.Samples,
			"diagnosed":   w.Diagnosed,
			"unavailable": len(w.Unavailable),
			"drifted":     len(w.DriftedRuns),
			"unverified":  len(w.UnverifiedFixes),
		},
	})
}

func kpiFloorScore(total, defects int) float64 {
	if defects <= 0 {
		return 100
	}
	if total <= 0 {
		return 0
	}
	pct := float64(total-defects) * 100 / float64(total)
	if pct < 0 {
		return 0
	}
	return pct
}

func ciBaseRedTaxonomyDriftDefects() []string {
	probes := []struct {
		name       string
		conclusion string
		steps      []string
		log        string
		wantStatus string
		wantAction string
	}{
		{name: "go_test", conclusion: "failure", log: "--- FAIL: TestExample (0.01s)\nFAIL\tgithub.com/anthony-chaudhary/fak/internal/releasestatus\t0.012s", wantStatus: "diagnosed", wantAction: "fix_ci"},
		{name: "timed_out", conclusion: "timed_out", wantStatus: "diagnosed", wantAction: "retry_ci"},
		{name: "undifferentiated", conclusion: "failure", wantStatus: "undifferentiated", wantAction: "inspect_ci"},
	}
	var defects []string
	for _, p := range probes {
		diag := DiagnoseCIFailure("ci.yml", CIRun{DatabaseID: 1, HeadSHA: "abc123", Conclusion: p.conclusion}, p.steps, p.log)
		if diag.Status != p.wantStatus || diag.Action != p.wantAction {
			defects = append(defects, fmt.Sprintf("probe_%s:status=%s,action=%s", p.name, diag.Status, diag.Action))
		}
	}
	return defects
}
