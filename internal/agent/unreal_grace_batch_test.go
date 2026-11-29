package agent

import (
	"testing"
	"time"
)

func TestUnrealGraceBatcherAndHeartbeat(t *testing.T) {
	t0 := time.Unix(1000, 0)
	b := NewUnrealGraceBatcher(50*time.Millisecond, 200*time.Millisecond)
	b.StartTurnCalls(t0, []string{"c1", "c2"})

	if got := b.DecideAction(t0.Add(10 * time.Millisecond)); got != "wait" {
		t.Fatalf("expected wait before heartbeat, got %q", got)
	}
	if got := b.DecideAction(t0.Add(200 * time.Millisecond)); got != "checkin" {
		t.Fatalf("expected checkin at heartbeat, got %q", got)
	}

	b.RecordCompletion(t0.Add(210*time.Millisecond), "c1")
	if got := b.DecideAction(t0.Add(210 * time.Millisecond)); got != "flush" {
		t.Fatalf("expected flush once grace deadline passed with completion, got %q", got)
	}

	// Completing all calls flushes immediately even before grace deadline.
	b.StartTurnCalls(t0, []string{"c3"})
	b.RecordCompletion(t0.Add(5*time.Millisecond), "c3")
	if got := b.DecideAction(t0.Add(5 * time.Millisecond)); got != "flush" {
		t.Fatalf("expected immediate flush when all calls complete, got %q", got)
	}
}
