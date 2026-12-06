package orchestration

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"
)

func TestBuildDualLoopPlanAstraRouting(t *testing.T) {
	access := ChildAccess{
		Mode:     ChildAccessEffect,
		ReadSet:  []string{"internal/orchestration"},
		WriteSet: []string{"internal/orchestration/architect_editor.go"},
	}
	plan, err := BuildDualLoopPlan("partition architect and editor loops", "gpt-6-astra", "", "", access)
	if err != nil {
		t.Fatalf("BuildDualLoopPlan: %v", err)
	}
	if plan.ArchitectRole != RoleArchitect || plan.EditorRole != RoleEditor {
		t.Fatalf("roles = %s/%s", plan.ArchitectRole, plan.EditorRole)
	}
	if plan.EditorModel != DefaultAstraChildWorkerModel || plan.EditorEffort != DefaultAstraChildWorkerEffort {
		t.Fatalf("editor route = %s/%s, want %s/%s", plan.EditorModel, plan.EditorEffort, DefaultAstraChildWorkerModel, DefaultAstraChildWorkerEffort)
	}
	if plan.MaxEgressTokens != MaxEgressSummaryTokens || plan.RequiredTaint != TaintUntrustedExternal {
		t.Fatalf("bounds = %d/%s", plan.MaxEgressTokens, plan.RequiredTaint)
	}
	if _, err := BuildDualLoopPlan("", "gpt-6-astra", "", "", access); !errors.Is(err, ErrInvalidDualLoopPlan) {
		t.Fatalf("empty task err = %v, want ErrInvalidDualLoopPlan", err)
	}
}

func TestEgressSummaryBoundedAndTainted(t *testing.T) {
	okSummary, err := StampEgressSummary(EgressSummary{
		TaskID:        "task-11773",
		ModifiedFiles: []string{"internal/orchestration/architect_editor.go"},
		Symbols:       []string{"BuildDualLoopPlan", "StampEgressSummary"},
		Assertions:    []EgressAssertion{{Name: "TestEgressSummaryBoundedAndTainted", Passed: true}},
		Summary:       "Partitioned architect planning from editor diffs with 500-token egress ceiling.",
	})
	if err != nil {
		t.Fatalf("StampEgressSummary: %v", err)
	}
	if okSummary.Taint != TaintUntrustedExternal {
		t.Fatalf("Taint = %q, want %q", okSummary.Taint, TaintUntrustedExternal)
	}
	if okSummary.TokenCount <= 0 || okSummary.TokenCount > MaxEgressSummaryTokens {
		t.Fatalf("TokenCount = %d, want (0, %d]", okSummary.TokenCount, MaxEgressSummaryTokens)
	}

	if _, err := StampEgressSummary(EgressSummary{
		TaskID:  "task-forged",
		Taint:   "TRUSTED",
		Summary: "Attempted taint bypass.",
	}); !errors.Is(err, ErrInvalidEgressTaint) {
		t.Fatalf("forged taint err = %v, want ErrInvalidEgressTaint", err)
	}

	oversized := strings.Repeat("token ", 600)
	if _, err := StampEgressSummary(EgressSummary{
		TaskID:  "task-oversize",
		Summary: oversized,
	}); !errors.Is(err, ErrEgressBudgetExceeded) {
		t.Fatalf("oversize err = %v, want ErrEgressBudgetExceeded", err)
	}
}

func TestRejectRawTranscriptAndControllerIngest(t *testing.T) {
	access := ChildAccess{
		Mode:     ChildAccessEffect,
		ReadSet:  []string{"internal/orchestration"},
		WriteSet: []string{"internal/orchestration/architect_editor.go"},
	}
	plan, err := BuildDualLoopPlan("edit module", "gpt-6-astra", "", "", access)
	if err != nil {
		t.Fatal(err)
	}
	ctrl, err := NewDualLoopController(plan)
	if err != nil {
		t.Fatal(err)
	}

	rawDumps := []string{
		"=== RUN   TestSomething\n--- FAIL: TestSomething (0.01s)\n",
		"internal/orchestration/solroute.go:10:5: syntax error\n",
		"goroutine 1 [running]:\nmain.main()\n",
	}
	for _, dump := range rawDumps {
		if _, err := ctrl.IngestWorkerOutput([]byte(dump)); !errors.Is(err, ErrRawTranscriptRejected) {
			t.Fatalf("raw dump %q err = %v, want ErrRawTranscriptRejected", dump, err)
		}
		if _, err := StampEgressSummary(EgressSummary{TaskID: "t", Summary: dump}); !errors.Is(err, ErrRawTranscriptRejected) {
			t.Fatalf("embedded raw dump %q err = %v, want ErrRawTranscriptRejected", dump, err)
		}
	}

	payload, err := json.Marshal(EgressSummary{
		Schema:        ArchitectEditorEgressSchema,
		TaskID:        "task-valid",
		WorkerRole:    RoleEditor,
		ModifiedFiles: []string{"internal/orchestration/architect_editor.go"},
		Assertions:    []EgressAssertion{{Name: "go test ./internal/orchestration/...", Passed: true}},
		Summary:       "Updated architect-editor controller; all assertions passed.",
	})
	if err != nil {
		t.Fatal(err)
	}
	got, err := ctrl.IngestWorkerOutput(payload)
	if err != nil {
		t.Fatalf("IngestWorkerOutput valid: %v", err)
	}
	if got.Taint != TaintUntrustedExternal || ctrl.Digest == nil || ctrl.Digest.TaskID != "task-valid" {
		t.Fatalf("unexpected controller digest: %+v", ctrl.Digest)
	}
}
