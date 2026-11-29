package agent

import "time"

// UnrealGraceBatcher coordinates a tool-completion grace window scoped to the
// latest turn's calls and a heartbeat check-in only while waiting on tools.
type UnrealGraceBatcher struct {
	GraceWindow   time.Duration
	HeartbeatWait time.Duration
	pendingCalls  map[string]bool
	completed     []string
	graceDeadline time.Time
	lastCheckIn   time.Time
}

func NewUnrealGraceBatcher(grace, heartbeat time.Duration) *UnrealGraceBatcher {
	return &UnrealGraceBatcher{
		GraceWindow:   grace,
		HeartbeatWait: heartbeat,
		pendingCalls:  make(map[string]bool),
	}
}

func (g *UnrealGraceBatcher) StartTurnCalls(now time.Time, callIDs []string) {
	g.pendingCalls = make(map[string]bool, len(callIDs))
	for _, id := range callIDs {
		g.pendingCalls[id] = true
	}
	g.completed = nil
	g.graceDeadline = now.Add(g.GraceWindow)
	g.lastCheckIn = now
}

func (g *UnrealGraceBatcher) RecordCompletion(now time.Time, callID string) {
	if g.pendingCalls[callID] {
		delete(g.pendingCalls, callID)
		g.completed = append(g.completed, callID)
	}
}

// DecideAction returns "flush" when all turn calls completed or the grace window
// expired with at least one completion, "checkin" when still waiting with no
// completions past HeartbeatWait, or "wait" otherwise.
func (g *UnrealGraceBatcher) DecideAction(now time.Time) string {
	if len(g.pendingCalls) == 0 && len(g.completed) > 0 {
		return "flush"
	}
	if len(g.completed) > 0 && !now.Before(g.graceDeadline) {
		return "flush"
	}
	if len(g.pendingCalls) > 0 && len(g.completed) == 0 && now.Sub(g.lastCheckIn) >= g.HeartbeatWait {
		g.lastCheckIn = now
		return "checkin"
	}
	return "wait"
}
