package adjudicator

import (
	"errors"
	"fmt"
	"time"
)

// LifecycleState represents the current state in the lifecycle FSM.
type LifecycleState string

const (
	StateSubmitted   LifecycleState = "submitted"
	StateEvaluating  LifecycleState = "evaluating"
	StateAllowed     LifecycleState = "allowed"
	StateDenied      LifecycleState = "denied"
	StateQuarantined LifecycleState = "quarantined"
	StateExecuted    LifecycleState = "executed"
	StateFinished    LifecycleState = "finished"
)

// LifecycleEvent represents an event triggering a transition in the lifecycle FSM.
type LifecycleEvent string

const (
	EventEvaluate   LifecycleEvent = "evaluate"
	EventAllow      LifecycleEvent = "allow"
	EventDeny       LifecycleEvent = "deny"
	EventQuarantine LifecycleEvent = "quarantine"
	EventExecute    LifecycleEvent = "execute"
	EventFinish     LifecycleEvent = "finish"
)

// ErrInvalidTransition is returned when a requested state transition is invalid.
var ErrInvalidTransition = errors.New("lifecycle fsm: invalid state transition")

// TransitionRecord logs a completed transition in the lifecycle history.
type TransitionRecord struct {
	From  LifecycleState
	To    LifecycleState
	Event LifecycleEvent
	At    time.Time
}

type transitionKey struct {
	from  LifecycleState
	event LifecycleEvent
}

var validTransitions = map[transitionKey]LifecycleState{
	{from: StateSubmitted, event: EventEvaluate}:    StateEvaluating,
	{from: StateEvaluating, event: EventAllow}:      StateAllowed,
	{from: StateEvaluating, event: EventDeny}:       StateDenied,
	{from: StateEvaluating, event: EventQuarantine}: StateQuarantined,
	{from: StateAllowed, event: EventExecute}:       StateExecuted,
	{from: StateExecuted, event: EventFinish}:       StateFinished,
	{from: StateDenied, event: EventFinish}:         StateFinished,
	{from: StateQuarantined, event: EventFinish}:    StateFinished,
}

// LifecycleFSM tracks the state and transition history of a request or tool call.
type LifecycleFSM struct {
	State   LifecycleState
	History []TransitionRecord
}

// NewLifecycleFSM initializes an FSM in StateSubmitted.
func NewLifecycleFSM() *LifecycleFSM {
	return &LifecycleFSM{
		State: StateSubmitted,
	}
}

// Transition advances the FSM to the target state if the transition is valid.
// Returns an error wrapping ErrInvalidTransition if the transition is invalid.
func (f *LifecycleFSM) Transition(event LifecycleEvent) (LifecycleState, error) {
	next, ok := validTransitions[transitionKey{from: f.State, event: event}]
	if !ok {
		return "", fmt.Errorf("%w: cannot transition from %s via %s", ErrInvalidTransition, f.State, event)
	}
	f.History = append(f.History, TransitionRecord{
		From:  f.State,
		To:    next,
		Event: event,
		At:    time.Now(),
	})
	f.State = next
	return f.State, nil
}

// CanTransition returns whether the given event would succeed from the current state.
func (f *LifecycleFSM) CanTransition(event LifecycleEvent) bool {
	_, ok := validTransitions[transitionKey{from: f.State, event: event}]
	return ok
}

// IsTerminal returns true only for StateFinished.
func (f *LifecycleFSM) IsTerminal() bool {
	return f.State == StateFinished
}

// TemporalBoundSeverity distinguishes hard-closing walls from soft advisory warns.
type TemporalBoundSeverity string

const (
	TemporalSeverityOpen      TemporalBoundSeverity = "open"
	TemporalSeveritySoftWarn  TemporalBoundSeverity = "soft_warn"
	TemporalSeverityHardClose TemporalBoundSeverity = "hard_close"
)

// TemporalWallKind names the typed temporal/causal wall that triggered.
type TemporalWallKind string

const (
	TemporalWallFutureDrift         TemporalWallKind = "future_drift"
	TemporalWallStaleness           TemporalWallKind = "staleness"
	TemporalWallCausalParentMissing TemporalWallKind = "causal_parent_missing"
)

// TemporalBoundsConfig configures soft-warn and hard-close thresholds for
// clock drift, event staleness, and causal-parent lineage checks.
type TemporalBoundsConfig struct {
	SoftFutureDrift       time.Duration
	HardFutureDrift       time.Duration
	SoftStaleness         time.Duration
	HardStaleness         time.Duration
	RequireCausalParent   bool
	SoftWarnMissingParent bool
}

// TemporalFinding records a single temporal or causal wall evaluation outcome.
type TemporalFinding struct {
	Wall     TemporalWallKind      `json:"wall"`
	Severity TemporalBoundSeverity `json:"severity"`
	Detail   string                `json:"detail"`
}

// TemporalEvaluation aggregates all temporal/causal wall findings, separating
// hard closes (Allowed=false) from soft warns (Allowed=true).
type TemporalEvaluation struct {
	Allowed    bool              `json:"allowed"`
	HardClosed bool              `json:"hard_closed"`
	SoftWarned bool              `json:"soft_warned"`
	Findings   []TemporalFinding `json:"findings,omitempty"`
}

// EvaluateTemporalBounds evaluates future drift, staleness, and causal_parent_missing
// walls in a single pass, separating hard closes from soft warns.
func EvaluateTemporalBounds(now, eventAt time.Time, causalParentID string, knownParents map[string]bool, cfg TemporalBoundsConfig) TemporalEvaluation {
	out := TemporalEvaluation{Allowed: true}
	record := func(wall TemporalWallKind, sev TemporalBoundSeverity, detail string) {
		out.Findings = append(out.Findings, TemporalFinding{
			Wall:     wall,
			Severity: sev,
			Detail:   detail,
		})
		if sev == TemporalSeverityHardClose {
			out.HardClosed = true
			out.Allowed = false
		} else if sev == TemporalSeveritySoftWarn {
			out.SoftWarned = true
		}
	}

	if !eventAt.IsZero() && !now.IsZero() {
		drift := eventAt.Sub(now)
		if drift > 0 {
			if cfg.HardFutureDrift > 0 && drift > cfg.HardFutureDrift {
				record(TemporalWallFutureDrift, TemporalSeverityHardClose, fmt.Sprintf("future drift %s exceeds hard bound %s", drift, cfg.HardFutureDrift))
			} else if cfg.SoftFutureDrift > 0 && drift > cfg.SoftFutureDrift {
				record(TemporalWallFutureDrift, TemporalSeveritySoftWarn, fmt.Sprintf("future drift %s exceeds soft bound %s", drift, cfg.SoftFutureDrift))
			}
		}

		age := now.Sub(eventAt)
		if age > 0 {
			if cfg.HardStaleness > 0 && age > cfg.HardStaleness {
				record(TemporalWallStaleness, TemporalSeverityHardClose, fmt.Sprintf("staleness %s exceeds hard bound %s", age, cfg.HardStaleness))
			} else if cfg.SoftStaleness > 0 && age > cfg.SoftStaleness {
				record(TemporalWallStaleness, TemporalSeveritySoftWarn, fmt.Sprintf("staleness %s exceeds soft bound %s", age, cfg.SoftStaleness))
			}
		}
	}

	if cfg.RequireCausalParent {
		missing := causalParentID == ""
		if !missing && knownParents != nil {
			missing = !knownParents[causalParentID]
		}
		if missing {
			sev := TemporalSeverityHardClose
			if cfg.SoftWarnMissingParent {
				sev = TemporalSeveritySoftWarn
			}
			record(TemporalWallCausalParentMissing, sev, "causal_parent_missing: required causal parent is absent or unknown")
		}
	}

	return out
}
