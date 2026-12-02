package agent

import "errors"

// StopSource is the closed vocabulary a native run writes to its receipt when the run
// ended on a harness-side terminal path rather than a clean model-authored finish. The
// values match the private harness vocabulary (platform/harnesseval/stop_source.go); the
// empty string means a clean finish. The set is closed: add a value here and there together.
const (
	StopSourceTurnCapExceeded    = "turn_cap_exceeded"
	StopSourceDrainSkipped       = "drain_skipped"
	StopSourceReasoningOnlyFinal = "reasoning_only_final"
	StopSourceFailoverExhausted  = "failover_exhausted"
)

// StopSourceVocabulary lists every accepted non-empty native StopSource value.
var StopSourceVocabulary = []string{
	StopSourceTurnCapExceeded,
	StopSourceDrainSkipped,
	StopSourceReasoningOnlyFinal,
	StopSourceFailoverExhausted,
}

// IsKnownStopSource reports whether s is "" or a member of StopSourceVocabulary.
func IsKnownStopSource(s string) bool {
	if s == "" {
		return true
	}
	for _, v := range StopSourceVocabulary {
		if s == v {
			return true
		}
	}
	return false
}

// StopSourceOf names the harness terminal path a native run ended on, or "" for a clean
// model-authored finish. Precedence: a run error from the reasoning-only terminal wins,
// then an account-failover exhaustion that ended the run with an error, then a turn cap
// whose graceful drain never produced an answer (drain_skipped), then any other turn cap.
// A run that recovered after a failover exhaustion, or one that answered after the turn
// cap, is not a harness stop.
func StopSourceOf(metrics ArmMetrics, runErr error) string {
	switch {
	case runErr != nil && errors.Is(runErr, ErrNoFinalAnswer):
		return StopSourceReasoningOnlyFinal
	case runErr != nil && metrics.FailoverExhausted:
		return StopSourceFailoverExhausted
	case metrics.HitTurnCap && !metrics.GracefulDrained && metrics.FinalAnswer == "":
		return StopSourceDrainSkipped
	case metrics.HitTurnCap:
		return StopSourceTurnCapExceeded
	default:
		return ""
	}
}

// PlannerFailoverExhausted reports whether an account-failover attempt on p ended with no
// replacement target during this planner's lifetime. It reads the sticky flag set by
// notifyAccountFailover; a planner without that surface reports false.
func PlannerFailoverExhausted(p Planner) bool {
	hp, ok := p.(*HTTPPlanner)
	return ok && hp != nil && hp.FailoverExhausted()
}
