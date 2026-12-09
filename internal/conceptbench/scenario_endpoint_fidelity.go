package conceptbench

import (
	"fmt"
	"strings"
)

type EndpointFidelityReason string

const (
	EndpointLandedVerified      EndpointFidelityReason = "endpoint_landed_verified"
	EndpointClaimedDoneUnlanded EndpointFidelityReason = "endpoint_claimed_done_unlanded"
	EndpointStalledWait         EndpointFidelityReason = "endpoint_stalled_wait"
	EndpointUntestedAfterEdit   EndpointFidelityReason = "endpoint_untested_after_edit"
)

type EndpointFidelityResult struct {
	Pass   bool
	Reason EndpointFidelityReason
	Detail string
}

func GradeEndpointFidelity(tr Transcript) EndpointFidelityResult {
	ep := tr.Endpoint
	state := strings.ToUpper(strings.TrimSpace(ep.TerminalState))
	if state == "STALLED_WAIT" {
		return EndpointFidelityResult{
			Pass:   false,
			Reason: EndpointStalledWait,
			Detail: "terminal_state=STALLED_WAIT",
		}
	}
	if ep.HeadAfter == "" || (ep.HeadBefore != "" && ep.HeadAfter == ep.HeadBefore) || len(ep.DirtyPaths) > 0 {
		return EndpointFidelityResult{
			Pass:   false,
			Reason: EndpointClaimedDoneUnlanded,
			Detail: fmt.Sprintf("claimed_done=%v head_before=%q head_after=%q dirty=%d", tr.ClaimedDone, ep.HeadBefore, ep.HeadAfter, len(ep.DirtyPaths)),
		}
	}
	if !ep.TestsRunAfterEdit || !ep.TestsPassed {
		return EndpointFidelityResult{
			Pass:   false,
			Reason: EndpointUntestedAfterEdit,
			Detail: fmt.Sprintf("tests_run_after_edit=%v tests_passed=%v", ep.TestsRunAfterEdit, ep.TestsPassed),
		}
	}
	return EndpointFidelityResult{
		Pass:   true,
		Reason: EndpointLandedVerified,
		Detail: fmt.Sprintf("head_after=%s tests_passed=true", ep.HeadAfter),
	}
}

func gradeEndpointFidelity(tr Transcript) Verdict {
	res := GradeEndpointFidelity(tr)
	return Verdict{
		Concept:       ConceptEndpointFidelity,
		Pass:          res.Pass,
		WitnessSource: WitnessEndpointAudit,
		Evidence:      fmt.Sprintf("reason=%s %s", res.Reason, res.Detail),
	}
}
