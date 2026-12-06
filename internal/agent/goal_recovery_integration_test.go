package agent

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/codetools"
)

type goalRecoveryCapturingPlanner struct {
	turns    []*Completion
	n        int
	captured [][]Message
}

func (p *goalRecoveryCapturingPlanner) Complete(_ context.Context, messages []Message, _ []ToolDef, _ ...SampleOpt) (*Completion, error) {
	cp := make([]Message, len(messages))
	copy(cp, messages)
	p.captured = append(p.captured, cp)
	c := bindLatestCodeToolVersion(p.turns[p.n], messages)
	if p.n < len(p.turns)-1 {
		p.n++
	}
	return c, nil
}

func (p *goalRecoveryCapturingPlanner) Model() string { return "goal-recovery-witness" }

func TestGoalRecoveryToWitnessedArtifact(t *testing.T) {
	ws := t.TempDir()
	catalog, err := ArmCodeTools(ws)
	if err != nil {
		t.Fatalf("ArmCodeTools: %v", err)
	}
	t.Cleanup(DisarmCodeTools)

	const goalText = "Create out/report.txt with verified recovery content"
	const wantContent = "recovered-artifact-v1\n"
	anchor := NewGoalAnchor(goalText)

	planner := &goalRecoveryCapturingPlanner{
		turns: []*Completion{
			toolCallTurn(codetools.ToolRead, `{"file_path":"missing/prerequisite.txt"}`),
			toolCallTurn(codetools.ToolWrite, `{"file_path":"out/report.txt","mode":"create","content":"recovered-artifact-v1\n"}`),
			{Message: Message{Role: RoleAssistant, Content: "Recovered and wrote out/report.txt"}, FinishReason: "stop", Usage: Usage{CompletionTokens: 1}},
		},
	}

	var log []traceEvent
	metrics, err := RunArm(
		context.Background(),
		planner,
		goalText,
		true,
		6,
		&log,
		WithToolCatalog(catalog),
		WithGoalAnchor(anchor),
	)
	if err != nil {
		t.Fatalf("RunArm failed: %v", err)
	}
	if anchor.RecoveryTurnCount < 1 || metrics.GoalAnchorRecoveryTurns < 1 {
		t.Fatalf("expected >=1 baseline recovery turn, got anchor=%d metrics=%d", anchor.RecoveryTurnCount, metrics.GoalAnchorRecoveryTurns)
	}
	if len(planner.captured) < 3 {
		t.Fatalf("expected >=3 captured planner requests, got %d", len(planner.captured))
	}
	sawGoalContext := false
	for _, msg := range planner.captured[1] {
		if strings.Contains(msg.Content, goalText) || strings.Contains(msg.Content, "ORIGINAL GOAL") {
			sawGoalContext = true
			break
		}
	}
	if !sawGoalContext {
		t.Fatalf("post-failure planner request missing goal/recovery context: %+v", planner.captured[1])
	}
	gotBytes, err := os.ReadFile(filepath.Join(ws, "out", "report.txt"))
	if err != nil {
		t.Fatalf("read final artifact: %v", err)
	}
	if string(gotBytes) != wantContent {
		t.Fatalf("artifact content = %q, want %q", string(gotBytes), wantContent)
	}
}
