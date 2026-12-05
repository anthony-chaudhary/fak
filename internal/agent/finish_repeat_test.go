package agent

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/codetools"
)

// finishRepeatedEdits is one identical failing Edit call: the target file does not exist, so
// every attempt is refused with the same receipt.
const finishRepeatedEdits = `{"file_path":"missing_for_repeat.txt","old_string":"alpha","new_string":"beta"}`

func finishRepeatedEditTurns(n int) []*Completion {
	out := make([]*Completion, 0, n)
	for i := 0; i < n; i++ {
		out = append(out, finishTurn(finishCall("e"+string(rune('a'+i)), codetools.ToolEdit, finishRepeatedEdits)))
	}
	return out
}

func TestFinishRepeatedFailureRedirectsOnceThenEndsWithAnswer(t *testing.T) {
	root := t.TempDir()
	catalog, err := ArmCodeTools(root)
	if err != nil {
		t.Fatalf("ArmCodeTools: %v", err)
	}
	t.Cleanup(DisarmCodeTools)
	script := append(finishRepeatedEditTurns(6), finishText("Could not edit missing_for_repeat.txt: the file does not exist."))
	p := &finishScriptPlanner{script: script}
	var log []traceEvent
	m, err := RunArm(context.Background(), p, "task", true, 20, &log, WithToolCatalog(catalog), WithFinishProtocol(true))
	if err != nil {
		t.Fatalf("RunArm returned %v; the finish protocol must end the run with an answer, not an error", err)
	}
	if m.EndedBy != EndedByRepeatedToolFailure {
		t.Fatalf("EndedBy = %q, want %q", m.EndedBy, EndedByRepeatedToolFailure)
	}
	if m.HitTurnCap {
		t.Fatalf("HitTurnCap = true; the guard ended the run before the cap")
	}
	if m.FinalAnswer == "" || !strings.Contains(m.FinalAnswer, "does not exist") {
		t.Fatalf("FinalAnswer = %q, want the synthesized answer", m.FinalAnswer)
	}
	// The first trip queues a redirect for the request after the third failing call.
	if n := finishCountMessages(p.seen[3], "failed repeatedly"); n != 1 {
		t.Fatalf("redirect directive appears %d times in the request after the first trip, want 1", n)
	}
	if n := finishCountMessages(p.seen[2], "failed repeatedly"); n != 0 {
		t.Fatalf("redirect directive arrived before the first trip")
	}
}

func TestFinishRepeatedFailureFallsBackWhenSynthesisEmpty(t *testing.T) {
	root := t.TempDir()
	catalog, err := ArmCodeTools(root)
	if err != nil {
		t.Fatalf("ArmCodeTools: %v", err)
	}
	t.Cleanup(DisarmCodeTools)
	script := append(finishRepeatedEditTurns(6), finishText(""))
	p := &finishScriptPlanner{script: script}
	var log []traceEvent
	m, err := RunArm(context.Background(), p, "task", true, 20, &log, WithToolCatalog(catalog), WithFinishProtocol(true))
	if err != nil {
		t.Fatalf("RunArm: %v", err)
	}
	if m.FinalAnswer == "" || !m.FallbackFinalAnswer {
		t.Fatalf("empty synthesis must become the deterministic summary: answer=%q fallback=%v", m.FinalAnswer, m.FallbackFinalAnswer)
	}
	if m.EndedBy != EndedByRepeatedToolFailure {
		t.Fatalf("EndedBy = %q, want %q", m.EndedBy, EndedByRepeatedToolFailure)
	}
}

func TestRepeatedFailureGuardStillErrorsWithoutFinishProtocol(t *testing.T) {
	root := t.TempDir()
	catalog, err := ArmCodeTools(root)
	if err != nil {
		t.Fatalf("ArmCodeTools: %v", err)
	}
	t.Cleanup(DisarmCodeTools)
	p := &finishScriptPlanner{script: finishRepeatedEditTurns(3)}
	var log []traceEvent
	_, err = RunArm(context.Background(), p, "task", true, 20, &log, WithToolCatalog(catalog))
	if err == nil || !strings.Contains(err.Error(), "REPEATED_IDENTICAL_TOOL_FAILURE") {
		t.Fatalf("historical path must keep the guard error, got %v", err)
	}
	if errors.Is(err, errRepeatedFailureFinish) {
		t.Fatalf("historical path must not use the finish sentinel")
	}
}

func TestFinishRepeatedFailureTripCountsAndRestarts(t *testing.T) {
	r := &armRunner{finish: newFinishState(true)}
	if r.noteRepeatedFailureTrip(codetools.ToolEdit, `{"status":"error"}`) {
		t.Fatalf("first trip must redirect, not end the run")
	}
	if !strings.Contains(r.repeatedFailureNudge, "failed repeatedly") || !strings.Contains(r.repeatedFailureNudge, "Edit") {
		t.Fatalf("first trip directive = %q", r.repeatedFailureNudge)
	}
	if !r.noteRepeatedFailureTrip(codetools.ToolEdit, `{"status":"error"}`) {
		t.Fatalf("second trip must end the run")
	}
}

func TestFinishBudgetThresholdIsFifteenPercentWithFloor(t *testing.T) {
	cases := map[int]int{10: 3, 20: 3, 40: 6, 60: 9, 100: 15}
	for maxTurns, want := range cases {
		if got := finishBudgetThreshold(maxTurns); got != want {
			t.Fatalf("finishBudgetThreshold(%d) = %d, want %d", maxTurns, got, want)
		}
	}
}

func TestFinishBudgetNoteStatesFinishSteps(t *testing.T) {
	f := newFinishState(true)
	f.observe(codetools.ToolEdit, `{"file_path":"a.go"}`, "ok", true, true)
	note, ok := f.budgetNote(60, 100) // 40 turns remain: no note yet
	if ok {
		t.Fatalf("note emitted too early: %q", note)
	}
	note, ok = f.budgetNote(85, 100) // 15 remain: the 15% threshold
	if !ok {
		t.Fatalf("no budget note at 15 remaining turns of 100")
	}
	for _, want := range []string{"15 model turns remain", "Stop starting new work", "verify what you changed", "final answer"} {
		if !strings.Contains(note, want) {
			t.Fatalf("budget note %q lacks %q", note, want)
		}
	}
}

// TestFinishRepeatedFailureSecondTripAnswersEveryCallInBatch puts the second identical-failure
// trip in the middle of one assistant message. The calls after the trip must still get tool
// results, or the synthesis request carries unanswered tool_call ids that providers reject.
func TestFinishRepeatedFailureSecondTripAnswersEveryCallInBatch(t *testing.T) {
	root := t.TempDir()
	catalog, err := ArmCodeTools(root)
	if err != nil {
		t.Fatalf("ArmCodeTools: %v", err)
	}
	t.Cleanup(DisarmCodeTools)
	batch := make([]ToolCall, 0, 4)
	for _, id := range []string{"b0", "b1", "b2", "b3"} {
		batch = append(batch, finishCall(id, codetools.ToolEdit, finishRepeatedEdits))
	}
	script := append(finishRepeatedEditTurns(3), finishTurn(batch...), finishText("Could not edit missing_for_repeat.txt."))
	p := &finishScriptPlanner{script: script}
	var log []traceEvent
	m, err := RunArm(context.Background(), p, "task", true, 20, &log, WithToolCatalog(catalog), WithFinishProtocol(true))
	if err != nil {
		t.Fatalf("RunArm: %v", err)
	}
	if m.EndedBy != EndedByRepeatedToolFailure {
		t.Fatalf("EndedBy = %q, want %q", m.EndedBy, EndedByRepeatedToolFailure)
	}
	if len(p.seen) == 0 {
		t.Fatalf("planner saw no requests")
	}
	synthesis := p.seen[len(p.seen)-1]
	answered := map[string]bool{}
	for _, msg := range synthesis {
		if msg.Role == RoleTool {
			answered[msg.ToolCallID] = true
		}
	}
	for _, msg := range synthesis {
		for _, tc := range msg.ToolCalls {
			if !answered[tc.ID] {
				t.Fatalf("synthesis request has tool_call %q with no tool result; the batch must finish before the run ends", tc.ID)
			}
		}
	}
}
