package gateway

import (
	"encoding/json"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/adjudicator"
)

func leaseAdmissionApprovalLiftable(lease WireVerdict) bool {
	if lease.Reason != abi.ReasonName(abi.ReasonDefaultDeny) {
		return false
	}
	if lease.Detail == nil {
		return false
	}
	return lease.Detail["admission_failure"] == string(leaseFailureUnknownFootprint)
}

func operatorApprovedLeaseOverride(kernel abi.Verdict, wv *WireVerdict, lease WireVerdict) bool {
	if kernel.Meta["posture"] != adjudicator.PostureOperatorApproved || !leaseAdmissionApprovalLiftable(lease) {
		return false
	}
	if wv.Detail == nil {
		wv.Detail = make(map[string]string)
	}
	wv.Detail["kernel_by"] = wv.By
	wv.By = "lease-admission-operator-approved"
	wv.Detail["workspace_admission"] = adjudicator.PostureOperatorApproved
	wv.Detail["would_deny"] = lease.Reason
	wv.Detail["would_deny_by"] = lease.By
	wv.Detail["would_deny_claim"] = lease.Detail["claim"]
	return true
}

func offerOperatorApproval(lease *WireVerdict, tool, rawArgs string) {
	if lease == nil || !leaseAdmissionApprovalLiftable(*lease) {
		return
	}
	if strings.TrimSpace(tool) == "" {
		return
	}
	var args map[string]any
	if rawArgs != "" {
		if err := json.Unmarshal([]byte(rawArgs), &args); err != nil {
			return
		}
	}
	if lease.Detail == nil {
		lease.Detail = make(map[string]string)
	}
	lease.Detail[detailOperatorApprovalID] = adjudicator.OperatorApprovalID(tool, args)
}
