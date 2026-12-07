package agent

import (
	"strings"
	"testing"
)

func longHistory(turns int) []Message {
	msgs := []Message{{Role: RoleSystem, Content: "system prompt"}, {Role: RoleUser, Content: "task"}}
	filler := strings.Repeat("word ", 400)
	for i := 0; i < turns; i++ {
		msgs = append(msgs,
			Message{Role: RoleAssistant, Content: filler},
			Message{Role: RoleUser, Content: filler})
	}
	return msgs
}

// fak-test:runtime fast est=1s lane=default
func TestHistoryBudgetForWindow(t *testing.T) {
	if got := historyBudgetForWindow(0, 4096, 0); got != 0 {
		t.Fatalf("unknown window budget = %d, want 0", got)
	}
	if got := historyBudgetForWindow(2000, 4096, 0); got != 0 {
		t.Fatalf("window below the reserve budget = %d, want 0", got)
	}
	got := historyBudgetForWindow(131072, 4096, 0)
	want := (131072 - 4096 - localReplyReserveTokens) * windowHistoryResidentSharePercent / 100
	if got != want || got <= 0 || got >= 131072 {
		t.Fatalf("budget = %d, want %d inside the window", got, want)
	}
}

// fak-test:runtime fast est=1s lane=default
func TestCompactHistoryToWindowUnknownWindowIsIdentity(t *testing.T) {
	p := NewHTTPPlanner("http://127.0.0.1:1", "m", "")
	msgs := longHistory(60)
	out := p.compactHistoryToWindow(msgs, nil, SampleParams{})
	if len(out) != len(msgs) {
		t.Fatalf("window 0 changed history: %d -> %d messages", len(msgs), len(out))
	}
}

// fak-test:runtime fast est=1s lane=default
func TestCompactHistoryToWindowShrinksOverBudgetHistory(t *testing.T) {
	p := NewHTTPPlanner("http://127.0.0.1:1", "m", "")
	p.ContextWindow = 16384
	p.MaxTokens = 1024
	msgs := longHistory(60)
	if EstimateMessagesTokens(msgs) <= p.ContextWindow {
		t.Fatalf("fixture too small: %d tokens", EstimateMessagesTokens(msgs))
	}
	out := p.compactHistoryToWindow(msgs, nil, SampleParams{})
	if len(out) >= len(msgs) {
		t.Fatalf("history not compacted: %d -> %d messages", len(msgs), len(out))
	}
	if out[0].Role != RoleSystem {
		t.Fatalf("system prefix lost: first role %q", out[0].Role)
	}
	if got := EstimateMessagesTokens(out); got >= p.ContextWindow {
		t.Fatalf("compacted history %d tokens still fills window %d", got, p.ContextWindow)
	}
}

// fak-test:runtime fast est=1s lane=default
func TestCompactHistoryToWindowUnderBudgetUntouched(t *testing.T) {
	p := NewHTTPPlanner("http://127.0.0.1:1", "m", "")
	p.ContextWindow = 131072
	msgs := longHistory(2)
	if out := p.compactHistoryToWindow(msgs, nil, SampleParams{}); len(out) != len(msgs) {
		t.Fatalf("under-budget history changed: %d -> %d", len(msgs), len(out))
	}
}

// fak-test:runtime fast est=1s lane=default
func TestCompactHistoryToWindowExplicitBudgetWins(t *testing.T) {
	p := NewHTTPPlanner("http://127.0.0.1:1", "m", "")
	msgs := longHistory(60)
	var sp SampleParams
	WithCompactHistoryBudget(2000)(&sp)
	if out := p.compactHistoryToWindow(msgs, nil, sp); len(out) >= len(msgs) {
		t.Fatalf("explicit budget ignored: %d -> %d", len(msgs), len(out))
	}
}
