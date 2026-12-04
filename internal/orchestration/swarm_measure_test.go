package orchestration

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestSwarmTranscriptMeasurement(t *testing.T) {
	now := time.Date(2026, 12, 4, 10, 0, 0, 0, time.UTC)

	t.Run("working_tool_activity_and_step_index", func(t *testing.T) {
		lines := []string{
			`{"step_index":4,"type":"USER_INPUT","content":"go"}`,
			`{"step_index":5,"type":"PLANNER_RESPONSE","thinking":"## Inspecting auth\nchecking","tool_calls":[{"name":"run_command","toolSummary":"Running unit tests"}]}`,
			`{torn trailing line`,
		}
		tr := SummarizeTranscriptLines(lines, now)
		if tr.Steps != 7 || tr.Idle || tr.Activity != "Running unit tests" || tr.ActivityKind != "tool" {
			t.Fatalf("unexpected summary: %+v", tr)
		}
	})

	t.Run("swarm_wait_done_ends_turn", func(t *testing.T) {
		lines := []string{
			`{"step_index":0,"type":"PLANNER_RESPONSE","tool_calls":[{"name":"read_file"},{"name":"swarm_wait"}]}`,
			`{"step_index":1,"type":"GENERIC","status":"RUNNING"}`,
			`{"step_index":2,"type":"GENERIC","status":"DONE"}`,
		}
		tr := SummarizeTranscriptLines(lines, now)
		if !tr.Idle {
			t.Fatalf("expected Idle=true when swarm_wait result is DONE, got %+v", tr)
		}
	})

	t.Run("final_reply_question_filtering", func(t *testing.T) {
		lines := []string{
			"{\"step_index\":0,\"type\":\"PLANNER_RESPONSE\",\"content\":\"```go\\n// why?\\n```\\n> quote?\\nShould we deploy now?\",\"tool_calls\":[]}",
		}
		tr := SummarizeTranscriptLines(lines, now)
		if !tr.Idle || !tr.Replied || tr.ReplyAsk != "Should we deploy now?" {
			t.Fatalf("unexpected reply summary: %+v", tr)
		}
	})

	t.Run("file_and_failure_classification", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "transcript.jsonl")
		if err := os.WriteFile(path, []byte(`{"step_index":0,"type":"ERROR_MESSAGE","error":"HTTP 429 RESOURCE_EXHAUSTED"}`+"\n"), 0o600); err != nil {
			t.Fatalf("WriteFile: %v", err)
		}
		tr, err := SummarizeTranscriptFile(path)
		if err != nil {
			t.Fatalf("SummarizeTranscriptFile: %v", err)
		}
		f := ClassifyStepFailure(&tr, tr.ModTime.Add(time.Second), DefaultSwarmErrorSettleWindow)
		if f == nil || f.Kind != "quota" {
			t.Fatalf("expected quota failure, got %+v", f)
		}
	})
}

func TestSwarmStallMonitorAndAnalytics(t *testing.T) {
	now := time.Date(2026, 12, 4, 10, 0, 0, 0, time.UTC)
	s := NewSwarm("mon-sw", "qwen3.8", now)
	if _, err := s.Add(SwarmAddRequest{Name: "coder", Brief: "Implement"}, now); err != nil {
		t.Fatalf("Add coder: %v", err)
	}
	if _, err := s.Add(SwarmAddRequest{Name: "monitor", Brief: "Watch", Role: SwarmRoleMonitor}, now); err != nil {
		t.Fatalf("Add monitor: %v", err)
	}
	p, _, err := s.Post("coordinator", "Ping @coder", now)
	if err != nil {
		t.Fatalf("Post: %v", err)
	}

	v1 := EvaluateSwarmStall(s, nil, now)
	if !v1.Stalled || v1.Cause != SwarmStallUnansweredMention || v1.Target != "coder" || !v1.ShouldPost {
		t.Fatalf("unexpected first stall verdict: %+v", v1)
	}

	v2 := EvaluateSwarmStall(s, nil, now.Add(time.Minute))
	if !v2.Stalled || v2.ShouldPost {
		t.Fatalf("expected deduplicated second tick not to post, got %+v", v2)
	}

	idx := s.memberIndex("coder")
	s.Members[idx].LastNudgedSeq = p.Seq
	v3 := EvaluateSwarmStall(s, nil, now.Add(5*time.Minute))
	if !v3.Stalled || !v3.EscalateToCoordinator || v3.Target != SwarmCoordinatorName || !v3.ShouldPost {
		t.Fatalf("expected escalation to coordinator after nudge, got %+v", v3)
	}

	transcripts := map[string]*SwarmTranscriptSummary{
		"coder": {
			Steps:        12,
			Activity:     "go test",
			ActivityKind: "tool",
			Idle:         false,
			ModTime:      now.Add(-15 * time.Minute),
		},
	}
	analytics := ComputeSwarmAnalytics(s, transcripts, now)
	if analytics.TaskWorkerCount != 1 || analytics.WorkingCount != 1 {
		t.Fatalf("expected 1 working task worker, got %+v", analytics)
	}
	if len(analytics.SystemAttention) != 1 || analytics.SystemAttention[0].Kind != "stuck" {
		t.Fatalf("expected stuck system attention item, got %+v", analytics.SystemAttention)
	}
	if len(analytics.Edges) != 1 || analytics.Edges[0].From != "coordinator" || analytics.Edges[0].To != "coder" {
		t.Fatalf("unexpected edges: %+v", analytics.Edges)
	}

	proj := BuildTailProjection(s, "coder", 1)
	if len(proj.Messages) != 1 || proj.MessagesOffset != 2 || len(proj.PinnedMessages) == 0 {
		t.Fatalf("unexpected tail projection: %+v", proj)
	}
}
