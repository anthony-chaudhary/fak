package safesync

import (
	"errors"
	"fmt"
	"path/filepath"
	"strings"
)

// conceptApplyOptions binds the executor's apply opt-in and receipt location. The
// default receipt directory lives under the real git directory, which is resolved
// through Git because .git is a file in a linked worktree.
func (e *PacketExecutor) conceptApplyOptions() (*conceptApplyOptions, error) {
	dir := e.opts.ConceptReceiptDir
	if dir == "" && e.opts.ConceptApply {
		gitDir, err := gitConceptReader{dir: e.opts.Repo}.GitDir()
		if err != nil {
			return nil, err
		}
		dir = filepath.Join(gitDir, "fak-concept-union")
	}
	return &conceptApplyOptions{
		enabled:    e.opts.ConceptApply,
		Repo:       e.opts.Repo,
		ReceiptDir: dir,
		Fault:      e.opts.conceptApplyFault,
	}, nil
}

// guardConceptUnion runs the read-only concept union planner before any executor
// write. A planner refusal is returned as a REFUSED receipt carrying the typed
// ConceptRefusal code. A clean plan is refused CONCEPT_APPLY_UNSUPPORTED unless the
// operator opted in to apply. With the opt-in, the clean plan's bytes are written to
// the worktree through applyConceptUnion, which keeps an interrupted-state receipt.
func guardConceptUnion(in *ConceptUnionInput, targetSHA string, apply *conceptApplyOptions, requiredWitnesses []string) (*ExecutionReceipt, error) {
	if in == nil {
		return nil, nil
	}
	plan, err := PlanConceptUnion(*in)
	if err != nil {
		var refusal *ConceptRefusal
		if !errors.As(err, &refusal) {
			return nil, err
		}
		return conceptRefusedReceipt(targetSHA, refusal.Code, refusal.Error())
	}
	if apply == nil || !apply.enabled {
		return conceptRefusedReceipt(targetSHA, RefuseApplyUnsupported,
			"clean concept union plan; writing it needs the explicit --concept-apply opt-in")
	}
	if len(requiredWitnesses) > 0 {
		return conceptRefusedReceipt(targetSHA, RefuseVerificationDebt, fmt.Sprintf(
			"packet requires witnesses %s that the concept apply path does not run; commit verification waivers are not wired into the safesync packet path, so nothing is written or pushed with unrun checks",
			strings.Join(requiredWitnesses, ", ")))
	}
	opts := *apply
	opts.TargetSHA = targetSHA
	receipt, err := applyConceptUnion(plan.Trees, plan.Resolutions, opts)
	if receipt == nil && err != nil {
		return nil, err
	}
	if receipt != nil && receipt.Status == ExecuteStatusRefused {
		return receipt, &ExecuteError{Reason: receipt.Reason, Detail: receipt.Detail}
	}
	if receipt != nil && receipt.Status == ExecuteStatusFailed {
		return receipt, &ExecuteError{Reason: receipt.Reason, Detail: receipt.Detail}
	}
	return receipt, err
}

func conceptRefusedReceipt(targetSHA string, code ConceptRefusalCode, detail string) (*ExecutionReceipt, error) {
	receipt := &ExecutionReceipt{
		Schema:    ExecuteReceiptSchema,
		Status:    ExecuteStatusRefused,
		TargetSHA: targetSHA,
		Reason:    string(code),
		Detail:    detail,
	}
	return receipt, &ExecuteError{Reason: string(code), Detail: detail}
}
