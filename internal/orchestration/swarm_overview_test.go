package orchestration

import (
	"errors"
	"testing"
	"time"
)

func TestSwarmPlanAndOverviewSanitizer(t *testing.T) {
	now := time.Date(2026, 12, 4, 10, 0, 0, 0, time.UTC)
	s := NewSwarm("ov-sw", "qwen3.8", now)
	if _, err := s.Add(SwarmAddRequest{Name: "coder", Brief: "Build"}, now); err != nil {
		t.Fatalf("Add: %v", err)
	}

	plan := SwarmPlan{
		Goal:    SwarmPlanGoal{Title: "Ship swarm core", Line: "Port assumptions and tests."},
		Tasks:   map[string]string{"coder": "Port core"},
		Threads: []SwarmPlanThread{{ID: "t1", Title: "Core", Goal: "Ship core", Tasks: []string{"coder"}}},
	}
	if err := ValidateSwarmPlan(plan, s); err != nil {
		t.Fatalf("ValidateSwarmPlan: %v", err)
	}
	badPlan := SwarmPlan{Goal: SwarmPlanGoal{Title: "Empty", Line: "No threads"}}
	if err := ValidateSwarmPlan(badPlan, s); !errors.Is(err, ErrSwarmInvalidRequest) {
		t.Fatalf("expected ErrSwarmInvalidRequest for 0 threads, got %v", err)
	}

	raw := SwarmOverview{
		AsOfSeq:  999,
		Headline: "Status",
		Attention: []SwarmOverviewAttention{
			{
				ID:       "low-fyi",
				Kind:     "bogus-kind",
				Severity: "unknown",
				Title:    "No refs",
			},
			{
				ID:       "high-dec",
				Kind:     "decision",
				Severity: "high",
				Title:    "Approve",
				Refs:     []SwarmOverviewRef{{Seq: 1}, {Seq: 999, Member: "ghost"}},
				Actions: []SwarmOverviewAction{
					{Type: "board_post", Target: "1", Label: "Jump"},
					{Type: "board_post", Target: "999", Label: "Bad seq"},
					{Type: "url", Target: "http://insecure.example.com", Label: "Bad URL"},
					{Type: "url", Target: "https://docs.google.com/doc", Label: "Good URL"},
					{Type: "open_conv", Target: "ghost", Label: "Bad conv"},
				},
			},
		},
		Workstreams: []SwarmOverviewWorkstream{
			{ID: "ws1", Title: "Core", State: "invalid-state"},
		},
	}

	clean := SanitizeSwarmOverview(raw, s)
	if clean.AsOfSeq != s.NextSeq {
		t.Fatalf("expected AsOfSeq clamped to %d, got %d", s.NextSeq, clean.AsOfSeq)
	}
	if len(clean.Attention) != 2 || clean.Attention[0].ID != "high-dec" {
		t.Fatalf("expected decision item ranked first, got %+v", clean.Attention)
	}
	if !clean.Attention[1].Uncited || clean.Attention[1].Kind != "fyi" || clean.Attention[1].Severity != "low" {
		t.Fatalf("expected uncited coerced fyi/low item, got %+v", clean.Attention[1])
	}
	if clean.Attention[0].Refs[0].Unverified || !clean.Attention[0].Refs[1].Unverified {
		t.Fatalf("unexpected ref verification flags: %+v", clean.Attention[0].Refs)
	}
	if len(clean.Attention[0].Actions) != 2 {
		t.Fatalf("expected 2 valid actions after filtering, got %+v", clean.Attention[0].Actions)
	}
	if clean.Workstreams[0].State != "queued" || !clean.Workstreams[0].Uncited {
		t.Fatalf("expected coerced queued uncited workstream, got %+v", clean.Workstreams[0])
	}
}
