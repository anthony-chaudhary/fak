package model

import (
	"errors"
	"fmt"
	"math"
	"sync"
	"sync/atomic"
	"time"
)

type SpeculativeGovernor interface {
	CurrentDepth() int
	ObserveStep(obs SpeculativeStepObservation) int
	IsEngaged() bool
}

type SpeculativeGovernorConfig struct {
	MaxDepth             int     `json:"max_depth"`
	ColdStartDepth       int     `json:"cold_start_depth"`
	AlphaEMA             float64 `json:"alpha_ema"`
	HysteresisSteps      int     `json:"hysteresis_steps"`
	ProbeInterval        int     `json:"probe_interval"`
	SpeedupThresholdHigh float64 `json:"speedup_threshold_high"`
	SpeedupThresholdLow  float64 `json:"speedup_threshold_low"`
	TargetOnlyThreshold  float64 `json:"target_only_threshold"`
	MinAcceptanceRate    float64 `json:"min_acceptance_rate"`
}

func DefaultSpeculativeGovernorConfig() SpeculativeGovernorConfig {
	return SpeculativeGovernorConfig{
		MaxDepth:             4,
		ColdStartDepth:       2,
		AlphaEMA:             0.1,
		HysteresisSteps:      3,
		ProbeInterval:        10,
		SpeedupThresholdHigh: 1.20,
		SpeedupThresholdLow:  1.05,
		TargetOnlyThreshold:  1.00,
		MinAcceptanceRate:    0.40,
	}
}

func (cfg SpeculativeGovernorConfig) Validate() error {
	for _, field := range []struct {
		name  string
		value float64
	}{
		{"alpha_ema", cfg.AlphaEMA}, {"speedup_threshold_high", cfg.SpeedupThresholdHigh},
		{"speedup_threshold_low", cfg.SpeedupThresholdLow}, {"target_only_threshold", cfg.TargetOnlyThreshold},
		{"min_acceptance_rate", cfg.MinAcceptanceRate},
	} {
		if math.IsNaN(field.value) || math.IsInf(field.value, 0) {
			return fmt.Errorf("model: %s must be finite", field.name)
		}
	}
	if cfg.MaxDepth < 1 {
		return errors.New("model: max_depth must be at least 1")
	}
	if cfg.ColdStartDepth < 0 || cfg.ColdStartDepth > cfg.MaxDepth {
		return fmt.Errorf("model: cold_start_depth %d outside [0, %d]", cfg.ColdStartDepth, cfg.MaxDepth)
	}
	if cfg.AlphaEMA <= 0 || cfg.AlphaEMA > 1.0 {
		return fmt.Errorf("model: alpha_ema %g outside (0, 1]", cfg.AlphaEMA)
	}
	if cfg.HysteresisSteps < 1 {
		return errors.New("model: hysteresis_steps must be at least 1")
	}
	if cfg.ProbeInterval < 1 {
		return errors.New("model: probe_interval must be at least 1")
	}
	if cfg.TargetOnlyThreshold <= 0 {
		return errors.New("model: target_only_threshold must be positive")
	}
	if cfg.SpeedupThresholdLow < cfg.TargetOnlyThreshold {
		return fmt.Errorf("model: speedup_threshold_low %g cannot be below target_only_threshold %g",
			cfg.SpeedupThresholdLow, cfg.TargetOnlyThreshold)
	}
	if cfg.SpeedupThresholdHigh <= cfg.SpeedupThresholdLow {
		return fmt.Errorf("model: speedup_threshold_high %g must exceed speedup_threshold_low %g",
			cfg.SpeedupThresholdHigh, cfg.SpeedupThresholdLow)
	}
	if cfg.MinAcceptanceRate < 0 || cfg.MinAcceptanceRate > 1 {
		return errors.New("model: min_acceptance_rate must be in [0, 1]")
	}
	return nil
}

type SpeculativeStepObservation struct {
	ProposedTokens int           `json:"proposed_tokens"`
	AcceptedTokens int           `json:"accepted_tokens"`
	StepLatency    time.Duration `json:"step_latency"`
	TargetLatency  time.Duration `json:"target_latency"`
	Speedup        float64       `json:"speedup,omitempty"`
}

func (obs SpeculativeStepObservation) ComputeSpeedup() float64 {
	if obs.Speedup > 0 {
		return obs.Speedup
	}
	tokensProduced := obs.AcceptedTokens + 1
	if obs.ProposedTokens == 0 {
		tokensProduced = 1
	}
	if obs.TargetLatency > 0 && obs.StepLatency > 0 {
		costPerToken := float64(obs.StepLatency.Nanoseconds()) / float64(tokensProduced)
		return float64(obs.TargetLatency.Nanoseconds()) / costPerToken
	}
	costFactor := 1.0 + 0.25*float64(obs.ProposedTokens)
	return float64(tokensProduced) / costFactor
}

type SpeculativeDepthGovernor struct {
	mu                sync.Mutex
	cfg               SpeculativeGovernorConfig
	depth             int
	emaAcceptRate     float64
	emaSpeedup        float64
	hasEMA            bool
	consecutiveHigh   int
	consecutiveLow    int
	targetOnlyCounter int
	probing           bool
	engaged           atomic.Bool
}

func NewSpeculativeDepthGovernor(cfg SpeculativeGovernorConfig) (*SpeculativeDepthGovernor, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	return &SpeculativeDepthGovernor{
		cfg:   cfg,
		depth: cfg.ColdStartDepth,
	}, nil
}

func (g *SpeculativeDepthGovernor) CurrentDepth() int {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.engaged.Load() {
		return 0
	}
	return g.depth
}

func (g *SpeculativeDepthGovernor) IsEngaged() bool {
	return g.engaged.Load()
}

func (g *SpeculativeDepthGovernor) Engage() {
	g.engaged.Store(true)
}

func (g *SpeculativeDepthGovernor) Disengage() {
	g.engaged.Store(false)
}

func (g *SpeculativeDepthGovernor) ObserveStep(obs SpeculativeStepObservation) int {
	g.mu.Lock()
	defer g.mu.Unlock()

	if g.engaged.Load() {
		g.depth = 0
		return 0
	}
	if g.depth == 0 && !g.probing {
		g.targetOnlyCounter++
		if g.targetOnlyCounter >= g.cfg.ProbeInterval {
			g.targetOnlyCounter = 0
			g.probing = true
			g.depth = 1
		}
		return g.depth
	}
	if obs.ProposedTokens <= 0 {
		return g.depth
	}
	stepAccept := float64(obs.AcceptedTokens) / float64(obs.ProposedTokens)
	if stepAccept < 0 {
		stepAccept = 0
	} else if stepAccept > 1 {
		stepAccept = 1
	}
	stepSpeedup := obs.ComputeSpeedup()
	if !g.hasEMA {
		g.emaAcceptRate = stepAccept
		g.emaSpeedup = stepSpeedup
		g.hasEMA = true
	} else {
		a := g.cfg.AlphaEMA
		g.emaAcceptRate = a*stepAccept + (1-a)*g.emaAcceptRate
		g.emaSpeedup = a*stepSpeedup + (1-a)*g.emaSpeedup
	}

	if g.probing {
		g.probing = false
		if g.emaSpeedup < g.cfg.TargetOnlyThreshold || g.emaAcceptRate < g.cfg.MinAcceptanceRate {
			g.depth = 0
			g.consecutiveHigh = 0
			g.consecutiveLow = 0
			return 0
		}
		g.depth = 1
		return 1
	}

	if g.emaSpeedup >= g.cfg.SpeedupThresholdHigh && g.emaAcceptRate >= g.cfg.MinAcceptanceRate {
		g.consecutiveHigh++
		g.consecutiveLow = 0
		if g.consecutiveHigh >= g.cfg.HysteresisSteps {
			g.consecutiveHigh = 0
			if g.depth < g.cfg.MaxDepth {
				g.depth++
			}
		}
	} else if g.emaSpeedup < g.cfg.TargetOnlyThreshold || g.emaAcceptRate < g.cfg.MinAcceptanceRate {
		g.consecutiveLow++
		g.consecutiveHigh = 0
		if g.consecutiveLow >= g.cfg.HysteresisSteps {
			g.consecutiveLow = 0
			if g.depth > 1 {
				g.depth--
			} else {
				g.depth = 0
				g.targetOnlyCounter = 0
			}
		}
	} else if g.emaSpeedup < g.cfg.SpeedupThresholdLow {
		g.consecutiveLow++
		g.consecutiveHigh = 0
		if g.consecutiveLow >= g.cfg.HysteresisSteps {
			g.consecutiveLow = 0
			if g.depth > 1 {
				g.depth--
			}
		}
	} else {
		g.consecutiveHigh = 0
		g.consecutiveLow = 0
	}
	return g.depth
}

var _ SpeculativeGovernor = (*SpeculativeDepthGovernor)(nil)
