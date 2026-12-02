package safesync

import "errors"

// guardConceptUnion runs the read-only concept union planner before any executor
// write. It returns nil when no union is requested or the union plans cleanly.
// A refusal is returned as a REFUSED receipt carrying the typed ConceptRefusal
// code. Nothing is written before this check, so no interrupted-state receipt
// is required on this path.
func guardConceptUnion(in *ConceptUnionInput, targetSHA string) (*ExecutionReceipt, error) {
	if in == nil {
		return nil, nil
	}
	if _, err := PlanConceptUnion(*in); err != nil {
		var refusal *ConceptRefusal
		if !errors.As(err, &refusal) {
			return nil, err
		}
		receipt := &ExecutionReceipt{
			Schema:    ExecuteReceiptSchema,
			Status:    ExecuteStatusRefused,
			TargetSHA: targetSHA,
			Reason:    string(refusal.Code),
			Detail:    refusal.Error(),
		}
		return receipt, &ExecuteError{Reason: string(refusal.Code), Detail: refusal.Error()}
	}
	return nil, nil
}
