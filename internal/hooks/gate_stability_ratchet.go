package hooks

import "strings"

const stabilityRatchetGate = "STABILITY_RATCHET"

var stabilityRatchetBaselines = []string{
	"tools/scorecard_baseline.json",
	"internal/rsiloop/testdata/main-kpi-baseline.jsonl",
	"internal/abi/testdata/abi_v0.1.golden",
}

// gateStabilityRatchetTree enforces ratchet_baselines_committed and
// keep_revert_ladder in pre-push (`fak hygiene`) so any unpinned ratchet or
// missing keep/revert ladder fails before push.
func gateStabilityRatchetTree(t *TrackedTree) ([]Finding, error) {
	if t == nil {
		return nil, ErrCouldNotRun
	}
	var findings []Finding
	for _, rel := range stabilityRatchetBaselines {
		if !t.Exists(rel) {
			findings = append(findings, Finding{
				Gate:   stabilityRatchetGate,
				File:   rel,
				Detail: "ratchet_baselines_committed: missing committed baseline " + rel,
			})
		}
	}

	const ladderFile = "internal/shipgate/shipgate.go"
	body, ok := t.FileBytes(ladderFile)
	if !ok {
		findings = append(findings, Finding{
			Gate:   stabilityRatchetGate,
			File:   ladderFile,
			Detail: "keep_revert_ladder: missing " + ladderFile,
		})
	} else {
		text := string(body)
		if !strings.Contains(text, "func Evaluate") || !strings.Contains(text, "REVERT") {
			findings = append(findings, Finding{
				Gate:   stabilityRatchetGate,
				File:   ladderFile,
				Detail: "keep_revert_ladder: missing Evaluate/REVERT contract in " + ladderFile,
			})
		}
	}

	hasLadderTest := false
	for _, p := range t.Paths {
		if strings.HasPrefix(p, "internal/shipgate/") && strings.HasSuffix(p, "_test.go") {
			hasLadderTest = true
			break
		}
	}
	if !hasLadderTest {
		findings = append(findings, Finding{
			Gate:   stabilityRatchetGate,
			File:   "internal/shipgate",
			Detail: "keep_revert_ladder: missing witness test internal/shipgate/*_test.go",
		})
	}
	return findings, nil
}
