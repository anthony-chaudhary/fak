package sessionctl

import (
	"fmt"
	"strings"
)

const ReasonControlCapabilityDenied = "CONTROL_CAPABILITY_DENIED"

type CapRefusal struct {
	Reason   string     `json:"reason"`
	Op       ControlOp  `json:"op"`
	Required Capability `json:"required"`
	Detail   string     `json:"detail,omitempty"`
}

func (r *CapRefusal) Error() string { return refusalString(r.Reason, r.Detail) }

func CheckCapability(op ControlOp, granted Capability) *CapRefusal {
	spec, ok := Spec(op)
	if !ok {
		return nil
	}
	if granted == spec.Capability {
		return nil
	}
	return &CapRefusal{
		Reason:   ReasonControlCapabilityDenied,
		Op:       op,
		Required: spec.Capability,
		Detail:   fmt.Sprintf("op %q requires capability %q, got %q", op, spec.Capability, granted),
	}
}

type RedirectReceipt struct {
	TraceID     string `json:"trace_id"`
	Redirected  bool   `json:"redirected"`
	Pending     int    `json:"pending"`
	ObjectiveID string `json:"objective_id,omitempty"`
	Goal        string `json:"goal"`
	Witness     string `json:"witness,omitempty"`
}

type ConstraintReceipt struct {
	TraceID     string         `json:"trace_id"`
	Constrained bool           `json:"constrained"`
	Pending     int            `json:"pending"`
	Kind        ConstraintKind `json:"kind"`
	Tool        string         `json:"tool,omitempty"`
	Rule        string         `json:"rule,omitempty"`
	Lane        string         `json:"lane,omitempty"`
	Reason      string         `json:"reason,omitempty"`
}

func SubmitRedirect(trace string, r Redirect) (RedirectReceipt, *RedirectRefusal) {
	trace = strings.TrimSpace(trace)
	if ref := EnqueueRedirect(trace, r); ref != nil {
		return RedirectReceipt{}, ref
	}
	return RedirectReceipt{
		TraceID:     trace,
		Redirected:  true,
		Pending:     RedirectPendingLen(trace),
		ObjectiveID: strings.TrimSpace(r.ObjectiveID),
		Goal:        strings.TrimSpace(r.Goal),
		Witness:     strings.TrimSpace(r.Witness),
	}, nil
}

func SubmitConstraint(trace string, c Constraint) (ConstraintReceipt, *ConstraintRefusal) {
	trace = strings.TrimSpace(trace)
	if ref := EnqueueConstraint(trace, c); ref != nil {
		return ConstraintReceipt{}, ref
	}
	return ConstraintReceipt{
		TraceID:     trace,
		Constrained: true,
		Pending:     ConstraintPendingLen(trace),
		Kind:        c.Kind,
		Tool:        strings.TrimSpace(c.Tool),
		Rule:        normalizeTreePath(c.Rule),
		Lane:        normalizeTreePath(c.Lane),
		Reason:      strings.TrimSpace(c.Reason),
	}, nil
}
