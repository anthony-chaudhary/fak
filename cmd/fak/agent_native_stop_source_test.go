package main

import (
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

// stopSourceSilentPlanner answers every turn with a final text and no tool calls.
type stopSourceSilentPlanner struct{}

func (stopSourceSilentPlanner) Model() string { return "stop-source-silent" }

func (stopSourceSilentPlanner) Complete(_ context.Context, _ []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	return &agent.Completion{Message: agent.Message{Role: agent.RoleAssistant, Content: "done"}}, nil
}

// stopSourceToolLoopPlanner keeps calling an unknown tool while tools are offered, so
// the loop reaches its turn cap; the no-tools synthesis turn gets a text answer.
type stopSourceToolLoopPlanner struct{}

func (stopSourceToolLoopPlanner) Model() string { return "stop-source-tool-loop" }

func (stopSourceToolLoopPlanner) Complete(_ context.Context, _ []agent.Message, tools []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	if len(tools) == 0 {
		return &agent.Completion{Message: agent.Message{Role: agent.RoleAssistant, Content: "summary"}}, nil
	}
	return &agent.Completion{Message: agent.Message{
		Role: agent.RoleAssistant,
		ToolCalls: []agent.ToolCall{{
			ID:       "stop-source-call",
			Function: agent.Func{Name: "stop_source_unknown_tool", Arguments: "{}"},
		}},
	}}, nil
}

// stopSourceReasoningOnlyPlanner returns reasoning with no content and no tool call on
// every turn, so the nudge budget is spent and the run ends with ErrNoFinalAnswer.
type stopSourceReasoningOnlyPlanner struct{}

func (stopSourceReasoningOnlyPlanner) Model() string { return "stop-source-reasoning-only" }

func (stopSourceReasoningOnlyPlanner) Complete(_ context.Context, _ []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	return &agent.Completion{Message: agent.Message{Role: agent.RoleAssistant, ReasoningContent: "thinking only"}}, nil
}

// TestNativeAgentStopSourceTerminalPaths drives each native terminal path through the
// real loop and asserts the typed StopSource on the native receipt. The failover row
// is a mapping check: an account-failover exhaustion needs a live 403 wall, which the
// agent package covers separately (see TestAccountFailoverExhaustedMarksPlanner).
func TestNativeAgentStopSourceTerminalPaths(t *testing.T) {
	drive := func(p agent.Planner, maxTurns int, opts ...agent.RunOption) (agent.ArmMetrics, error) {
		var traceLog agent.TraceLog
		return agent.RunArm(context.Background(), p, "stop source task", true, maxTurns, traceLog.Events(), opts...)
	}
	cases := []struct {
		name string
		run  func(t *testing.T) (agent.ArmMetrics, error)
		want string
	}{
		{
			name: "clean model-authored finish",
			run: func(t *testing.T) (agent.ArmMetrics, error) {
				return drive(stopSourceSilentPlanner{}, 3)
			},
			want: "",
		},
		{
			name: "turn cap with graceful drain run",
			run: func(t *testing.T) (agent.ArmMetrics, error) {
				return drive(stopSourceToolLoopPlanner{}, 2, agent.WithGracefulDrain(true))
			},
			want: agent.StopSourceTurnCapExceeded,
		},
		{
			name: "turn cap with graceful drain skipped",
			run: func(t *testing.T) (agent.ArmMetrics, error) {
				return drive(stopSourceToolLoopPlanner{}, 2, agent.WithGracefulDrain(false))
			},
			want: agent.StopSourceDrainSkipped,
		},
		{
			name: "reasoning-only final after nudge budget",
			run: func(t *testing.T) (agent.ArmMetrics, error) {
				return drive(stopSourceReasoningOnlyPlanner{}, 6, agent.WithGracefulDrain(false))
			},
			want: agent.StopSourceReasoningOnlyFinal,
		},
		{
			name: "failover exhausted ends the run with an error",
			run: func(t *testing.T) (agent.ArmMetrics, error) {
				return agent.ArmMetrics{FailoverExhausted: true}, fmt.Errorf("upstream 403: %w", errors.New("account walled"))
			},
			want: agent.StopSourceFailoverExhausted,
		},
		{
			name: "failover exhausted but run recovered",
			run: func(t *testing.T) (agent.ArmMetrics, error) {
				return agent.ArmMetrics{FailoverExhausted: true, FinalAnswer: "ok"}, nil
			},
			want: "",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			metrics, err := tc.run(t)
			if tc.name == "reasoning-only final after nudge budget" && !errors.Is(err, agent.ErrNoFinalAnswer) {
				t.Fatalf("precondition: want ErrNoFinalAnswer, got %v", err)
			}
			receipt := newNativeAgentReceiptWithError("stop source task", "m", metrics, err)
			if receipt.StopSource != tc.want {
				t.Fatalf("StopSource = %q, want %q (status=%q, err=%v)", receipt.StopSource, tc.want, receipt.Status, err)
			}
			if !agent.IsKnownStopSource(receipt.StopSource) {
				t.Fatalf("StopSource %q is outside the closed vocabulary", receipt.StopSource)
			}
		})
	}
}

func TestNativeAgentHeadlessReceiptCarriesStopSource(t *testing.T) {
	metrics := agent.ArmMetrics{HitTurnCap: true}
	receipt := newHeadlessAgentReceipt("task", "m", metrics, nil, t.TempDir(), nil)
	if receipt.StopSource != agent.StopSourceDrainSkipped {
		t.Fatalf("headless StopSource = %q, want %q", receipt.StopSource, agent.StopSourceDrainSkipped)
	}
}
