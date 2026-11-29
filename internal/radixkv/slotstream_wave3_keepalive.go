package radixkv

// KeepAliveMode controls GPU keepalive spin-kernel scheduling.
type KeepAliveMode int

const (
	KeepAliveOff KeepAliveMode = iota
	KeepAliveOn
	KeepAliveAuto
)

// PowerState captures AC vs battery and Low Power Mode for auto keepalive gating.
type PowerState struct {
	OnACPower    bool
	LowPowerMode bool
}

// KeepAliveGuard tracks nestable Begin/End depth and bounded in-flight buffers.
type KeepAliveGuard struct {
	mode       KeepAliveMode
	maxBuffers int
	depth      int
	inFlight   int
}

// NewKeepAliveGuard creates a nestable keepalive guard (default 2 buffers in flight).
func NewKeepAliveGuard(mode KeepAliveMode, maxBuffers int) *KeepAliveGuard {
	if maxBuffers <= 0 {
		maxBuffers = 2
	}
	return &KeepAliveGuard{mode: mode, maxBuffers: maxBuffers}
}

// ShouldEnable reports whether keepalive should run under the given power state.
func (g *KeepAliveGuard) ShouldEnable(p PowerState) bool {
	switch g.mode {
	case KeepAliveOn:
		return true
	case KeepAliveAuto:
		return p.OnACPower && !p.LowPowerMode
	default:
		return false
	}
}

// Begin increments nesting depth and reserves a buffer slot if enabled and below cap.
func (g *KeepAliveGuard) Begin(p PowerState) bool {
	if !g.ShouldEnable(p) {
		return false
	}
	g.depth++
	if g.inFlight < g.maxBuffers {
		g.inFlight++
	}
	return true
}

// End decrements nesting depth and releases buffers when depth reaches zero.
func (g *KeepAliveGuard) End() {
	if g.depth == 0 {
		return
	}
	g.depth--
	if g.depth == 0 {
		g.inFlight = 0
	}
}

// DepthAndInFlight returns (nestingDepth, inFlightBuffers).
func (g *KeepAliveGuard) DepthAndInFlight() (int, int) {
	return g.depth, g.inFlight
}
