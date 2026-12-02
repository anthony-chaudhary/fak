package agent

import "testing"

// TestAccountFailoverExhaustedMarksPlanner pins the planner-side half of the failover
// StopSource: the exhausted outcome is sticky, and other outcomes do not set it.
func TestAccountFailoverExhaustedMarksPlanner(t *testing.T) {
	p := &HTTPPlanner{}
	notifyAccountFailover(p, AccountFailoverRecovered, 1)
	if p.FailoverExhausted() {
		t.Fatal("recovered outcome must not mark the planner exhausted")
	}
	notifyAccountFailover(p, AccountFailoverExhausted, 2)
	notifyAccountFailover(p, AccountFailoverRecovered, 3)
	if !p.FailoverExhausted() || !PlannerFailoverExhausted(p) {
		t.Fatal("exhausted outcome must stay set on the planner")
	}
}

// TestStopSourceOfTerminalMapping pins the precedence of StopSourceOf over the metric
// shapes each terminal path leaves behind.
func TestStopSourceOfTerminalMapping(t *testing.T) {
	cases := []struct {
		name    string
		metrics ArmMetrics
		err     error
		want    string
	}{
		{"clean", ArmMetrics{FinalAnswer: "done"}, nil, ""},
		{"turn cap answered by drain", ArmMetrics{HitTurnCap: true, GracefulDrained: true, FinalAnswer: "x"}, nil, StopSourceTurnCapExceeded},
		{"turn cap drain skipped", ArmMetrics{HitTurnCap: true}, nil, StopSourceDrainSkipped},
		{"turn cap answered without drain", ArmMetrics{HitTurnCap: true, FinalAnswer: "x"}, nil, StopSourceTurnCapExceeded},
		{"reasoning only", ArmMetrics{}, ErrNoFinalAnswer, StopSourceReasoningOnlyFinal},
		{"reasoning only wrapped", ArmMetrics{HitTurnCap: true}, wrapNoFinal{}, StopSourceReasoningOnlyFinal},
		{"failover exhausted", ArmMetrics{FailoverExhausted: true}, errString("403"), StopSourceFailoverExhausted},
		{"failover exhausted recovered", ArmMetrics{FailoverExhausted: true, FinalAnswer: "ok"}, nil, ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := StopSourceOf(tc.metrics, tc.err); got != tc.want {
				t.Fatalf("StopSourceOf = %q, want %q", got, tc.want)
			}
			if !IsKnownStopSource(tc.want) {
				t.Fatalf("%q is outside the closed vocabulary", tc.want)
			}
		})
	}
}

type errString string

func (e errString) Error() string { return string(e) }

type wrapNoFinal struct{}

func (wrapNoFinal) Error() string { return "wrapped: " + ErrNoFinalAnswer.Error() }
func (wrapNoFinal) Unwrap() error { return ErrNoFinalAnswer }
