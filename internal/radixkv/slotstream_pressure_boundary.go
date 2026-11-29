package radixkv

import "sync"

// PressureBoundaryGate coordinates pressure polling with an active generation
// loop using a try-lock and an explicit pressure ticket so polling never queues
// behind a long generation pass.
type PressureBoundaryGate struct {
	mu         sync.Mutex
	generating bool
	ticket     PressureLevel
}

// TryBeginGeneration attempts to enter a generation pass without blocking.
// Returns false if already generating or if a pending pressure ticket must be serviced first.
func (g *PressureBoundaryGate) TryBeginGeneration() bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.generating || g.ticket != PressureCalm {
		return false
	}
	g.generating = true
	return true
}

// EndGeneration releases the generation pass.
func (g *PressureBoundaryGate) EndGeneration() {
	g.mu.Lock()
	g.generating = false
	g.mu.Unlock()
}

// PostPressureTicket records a pressure event non-blockingly and returns whether
// an active generation was in flight when the ticket was posted.
func (g *PressureBoundaryGate) PostPressureTicket(level PressureLevel) (inFlight bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if level > g.ticket {
		g.ticket = level
	}
	return g.generating
}

// CheckBoundary is called by the generation loop at a pass boundary; it returns
// any pending pressure ticket (and clears it) so the caller can yield/cancel cleanly.
func (g *PressureBoundaryGate) CheckBoundary() (PressureLevel, bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.ticket == PressureCalm {
		return PressureCalm, false
	}
	lvl := g.ticket
	g.ticket = PressureCalm
	return lvl, true
}
