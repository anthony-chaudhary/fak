package agent

import (
	"testing"
	"time"
)

func TestUnrealWave3TerminatePolicy(t *testing.T) {
	p := DefaultUnrealTerminatePolicy()
	if got := p.NextPollBackoff(0); got != 1*time.Millisecond {
		t.Fatalf("expected 1ms initial poll, got %v", got)
	}
	if got := p.NextPollBackoff(32 * time.Millisecond); got != 50*time.Millisecond {
		t.Fatalf("expected 50ms capped poll, got %v", got)
	}
	if p.ShouldEscalateToKill(4*time.Second, false, true) {
		t.Fatalf("should not escalate before 5s grace")
	}
	if !p.ShouldEscalateToKill(5*time.Second, false, true) {
		t.Fatalf("should escalate at 5s when group not gone")
	}
	if p.ShouldEscalateToKill(10*time.Second, true, true) {
		t.Fatalf("should not escalate when both group gone and leader reaped")
	}

	actions := PostLeaderExitActions(true)
	if len(actions) != 3 || actions[0] != "kill_group" || actions[1] != "set_pipe_read_deadline_now" {
		t.Fatalf("unexpected post-exit actions: %v", actions)
	}
}
