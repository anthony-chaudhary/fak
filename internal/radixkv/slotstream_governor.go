package radixkv

import "time"

// PressureLevel represents an OS memory-pressure event severity.
type PressureLevel int

const (
	PressureCalm PressureLevel = iota
	PressureWarning
	PressureCritical
)

// ElasticGovernorConfig configures shrink-fast / grow-slow memory governing.
type ElasticGovernorConfig struct {
	MinBytes       uint64
	MaxBytes       uint64
	GrowDeadband   uint64
	CalmCooldown   time.Duration
	ResizeCooldown time.Duration
}

// DefaultElasticGovernorConfig returns default shrink-fast / grow-slow bounds.
func DefaultElasticGovernorConfig(minBytes, maxBytes uint64) ElasticGovernorConfig {
	return ElasticGovernorConfig{
		MinBytes:       minBytes,
		MaxBytes:       maxBytes,
		GrowDeadband:   2 << 30,
		CalmCooldown:   60 * time.Second,
		ResizeCooldown: 60 * time.Second,
	}
}

// ElasticGovernor tracks cache target sizing under pressure events and calm polls.
type ElasticGovernor struct {
	cfg        ElasticGovernorConfig
	target     uint64
	lastCalm   time.Time
	lastResize time.Time
}

// NewElasticGovernor creates a governor initialized at initialTarget clamped to [MinBytes, MaxBytes].
func NewElasticGovernor(cfg ElasticGovernorConfig, initialTarget uint64, now time.Time) *ElasticGovernor {
	t := clampTarget(initialTarget, cfg.MinBytes, cfg.MaxBytes)
	return &ElasticGovernor{
		cfg:        cfg,
		target:     t,
		lastCalm:   now,
		lastResize: now,
	}
}

// Target returns the current governed byte target.
func (g *ElasticGovernor) Target() uint64 { return g.target }

// OnPressure shrinks the target immediately on warning or critical pressure.
// Warning sheds max(2 GiB, 15%); critical sheds max(4 GiB, 50%).
func (g *ElasticGovernor) OnPressure(level PressureLevel, now time.Time) uint64 {
	if level == PressureCalm {
		return g.target
	}
	var floorShed, pctNum uint64
	if level == PressureCritical {
		floorShed = 4 << 30
		pctNum = 50
	} else {
		floorShed = 2 << 30
		pctNum = 15
	}
	pctShed := (g.target * pctNum) / 100
	shed := max(floorShed, pctShed)
	next := uint64(0)
	if g.target > shed {
		next = g.target - shed
	}
	g.target = clampTarget(next, g.cfg.MinBytes, g.cfg.MaxBytes)
	g.lastCalm = now
	g.lastResize = now
	return g.target
}

// PollAvailability replans the target during calm periods, crediting ownHeldBytes
// that a restart would release and verifying old+new transient fit before growing.
func (g *ElasticGovernor) PollAvailability(availBytes, ownHeldBytes, transientExtraBytes uint64, now time.Time) uint64 {
	credited := availBytes + ownHeldBytes
	if credited < g.target {
		g.target = clampTarget(credited, g.cfg.MinBytes, g.cfg.MaxBytes)
		g.lastResize = now
		return g.target
	}
	if now.Sub(g.lastCalm) < g.cfg.CalmCooldown || now.Sub(g.lastResize) < g.cfg.ResizeCooldown {
		return g.target
	}
	candidate := clampTarget(credited, g.cfg.MinBytes, g.cfg.MaxBytes)
	if candidate <= g.target || candidate-g.target < g.cfg.GrowDeadband {
		return g.target
	}
	// Warm grow requires transient old + new + extra headroom to fit in credited availability.
	if candidate+transientExtraBytes > credited {
		return g.target
	}
	g.target = candidate
	g.lastResize = now
	return g.target
}

func clampTarget(v, lo, hi uint64) uint64 {
	if hi > 0 && v > hi {
		v = hi
	}
	if v < lo {
		v = lo
	}
	return v
}
