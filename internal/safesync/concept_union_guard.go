package safesync

import "errors"

// guardConceptUnion runs the read-only concept union planner before any executor
// write. A planner refusal is returned as a REFUSED receipt carrying the typed
// ConceptRefusal code. A clean plan is also refused: the planner is review-only and
// no union apply step exists, so the executor must not fall through to packet
// writes that do not carry the resolved union. Nothing is written on any path here,
// so no interrupted-state receipt is required.
func guardConceptUnion(in *ConceptUnionInput, targetSHA string) (*ExecutionReceipt, error) {
	if in == nil {
		return nil, nil
	}
	code := RefuseApplyUnsupported
	detail := "concept union planned cleanly but no union apply step exists; review-only"
	if _, err := PlanConceptUnion(*in); err != nil {
		var refusal *ConceptRefusal
		if !errors.As(err, &refusal) {
			return nil, err
		}
		code = refusal.Code
		detail = refusal.Error()
	}
	receipt := &ExecutionReceipt{
		Schema:    ExecuteReceiptSchema,
		Status:    ExecuteStatusRefused,
		TargetSHA: targetSHA,
		Reason:    string(code),
		Detail:    detail,
	}
	return receipt, &ExecuteError{Reason: string(code), Detail: detail}
}
