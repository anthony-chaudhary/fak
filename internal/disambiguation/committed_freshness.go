package disambiguation

import "bytes"

type CommittedFreshnessVerdict string

const (
	CommittedFreshnessClean        CommittedFreshnessVerdict = "committed-clean"
	CommittedFreshnessOverlayDrift CommittedFreshnessVerdict = "own-overlay-drift"
	CommittedFreshnessUnavailable  CommittedFreshnessVerdict = "unavailable"
)

type CommittedFreshnessReport struct {
	Schema         string                    `json:"schema"`
	Verdict        CommittedFreshnessVerdict `json:"verdict"`
	CommittedClean bool                      `json:"committed_clean"`
	OverlayDrift   bool                      `json:"overlay_drift"`
	ProbeAvailable bool                      `json:"probe_available"`
	Reason         string                    `json:"reason,omitempty"`
}

func EvaluateCommittedFreshness(committed, overlay []byte, probeErr error) CommittedFreshnessReport {
	report := CommittedFreshnessReport{Schema: "fak-disambiguation-committed-freshness/1"}
	if probeErr != nil {
		report.Verdict = CommittedFreshnessUnavailable
		report.Reason = probeErr.Error()
		return report
	}
	report.ProbeAvailable = true
	report.CommittedClean = true
	report.OverlayDrift = !bytes.Equal(committed, overlay)
	if report.OverlayDrift {
		report.Verdict = CommittedFreshnessOverlayDrift
	} else {
		report.Verdict = CommittedFreshnessClean
	}
	return report
}

// CommittedSymbolFinding records one glossary anchor or grounding token that failed
// to resolve against live production symbols.
type CommittedSymbolFinding struct {
	CanonicalTerm string           `json:"canonical_term"`
	Verdict       FreshnessVerdict `json:"verdict"`
	ReasonCode    string           `json:"reason_code"`
}

// CommittedSymbolReport summarizes live symbol and glossary-anchor resolution across entries.
type CommittedSymbolReport struct {
	Schema     string                   `json:"schema"`
	Checked    int                      `json:"checked"`
	StaleCount int                      `json:"stale_count"`
	Clean      bool                     `json:"clean"`
	Findings   []CommittedSymbolFinding `json:"findings,omitempty"`
}

// EvaluateCommittedSymbols resolves every entry's glossary anchors and grounding tokens
// against live production symbols under repoRoot, reporting any stale or unresolved items.
func EvaluateCommittedSymbols(repoRoot string, entries []Entry) CommittedSymbolReport {
	report := CommittedSymbolReport{
		Schema:  "fak-disambiguation-committed-symbols/1",
		Checked: len(entries),
		Clean:   true,
	}
	for _, entry := range entries {
		probed := ProbePublicReferences(repoRoot, entry)
		if probed.Freshness.Verdict != FreshnessFresh {
			report.Clean = false
			report.StaleCount++
			report.Findings = append(report.Findings, CommittedSymbolFinding{
				CanonicalTerm: entry.Identity.CanonicalTerm,
				Verdict:       probed.Freshness.Verdict,
				ReasonCode:    probed.Freshness.ReasonCode,
			})
		}
	}
	return report
}
