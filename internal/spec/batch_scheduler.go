package spec

import (
	"fmt"
	"math"
)

// DepthScheduleConfig configures the load-aware batch-size-to-draft-depth (bs -> K)
// speculative decoding scheduler for mid-market batch sizes (C = 1..32).
type DepthScheduleConfig struct {
	// MaxDepth is the maximum draft depth K at batch size C=1 (memory-bound regime).
	// Defaults to 8 when <= 0.
	MaxDepth int

	// MinDepth is the floor for K while speculation remains active (e.g. 1 at C=32).
	// Must be >= 0.
	MinDepth int

	// MidMarketMaxBatch is the upper bound of the mid-market batch regime (default 32).
	// Above this batch size, speculation may taper to DisableDepth (0) if
	// DisableAboveMaxBatch is true.
	MidMarketMaxBatch int

	// DisableAboveMaxBatch disables speculation (K=0) when batchSize > MidMarketMaxBatch.
	DisableAboveMaxBatch bool

	// MinAcceptanceForSpec is the acceptance rate floor below which speculation is
	// throttled to avoid wasted draft/verify work. Defaults to 0.25 if <= 0.
	MinAcceptanceForSpec float64

	// LoadThrottleThreshold is the normalized compute/KV load [0,1] above which
	// draft depth is tapered more aggressively. Defaults to 0.70 if <= 0.
	LoadThrottleThreshold float64
}

// DefaultDepthScheduleConfig returns the default bs -> K configuration tuned for
// mid-market batch sizes C = 1..32.
func DefaultDepthScheduleConfig() DepthScheduleConfig {
	return DepthScheduleConfig{
		MaxDepth:              8,
		MinDepth:              1,
		MidMarketMaxBatch:     32,
		DisableAboveMaxBatch:  true,
		MinAcceptanceForSpec:  0.25,
		LoadThrottleThreshold: 0.70,
	}
}

func (c DepthScheduleConfig) normalized() DepthScheduleConfig {
	if c.MaxDepth <= 0 {
		c.MaxDepth = 8
	}
	if c.MinDepth < 0 {
		c.MinDepth = 0
	}
	if c.MinDepth > c.MaxDepth {
		c.MinDepth = c.MaxDepth
	}
	if c.MidMarketMaxBatch <= 0 {
		c.MidMarketMaxBatch = 32
	}
	if c.MinAcceptanceForSpec <= 0 {
		c.MinAcceptanceForSpec = 0.25
	}
	if c.LoadThrottleThreshold <= 0 || c.LoadThrottleThreshold > 1.0 {
		c.LoadThrottleThreshold = 0.70
	}
	return c
}

// BatchLoadState captures live batch and system load signals for depth scheduling.
type BatchLoadState struct {
	// BatchSize is the current active decode batch size C (clamped to >= 1).
	BatchSize int

	// ComputeLoad is normalized compute/bandwidth pressure in [0.0, 1.0].
	// 0.0 means idle/memory-bound; 1.0 means saturated/compute-bound.
	ComputeLoad float64

	// AcceptanceRate is the observed EWMA draft token acceptance rate in [0.0, 1.0].
	// A zero value is treated as "unknown / not yet measured" unless HasAcceptance is true.
	AcceptanceRate float64
	HasAcceptance  bool
}

// DepthDecision records the scheduled draft depth K and the reason for the choice.
type DepthDecision struct {
	BatchSize int
	Depth     int
	BaseDepth int
	Reason    string
}

// DepthScheduler computes load-aware speculative draft depth K as a monotonically
// non-increasing function of batch size C across C = 1..32.
type DepthScheduler struct {
	cfg DepthScheduleConfig
}

// NewDepthScheduler constructs a DepthScheduler with the given configuration.
func NewDepthScheduler(cfg DepthScheduleConfig) *DepthScheduler {
	return &DepthScheduler{cfg: cfg.normalized()}
}

// Schedule computes the draft depth K for the given BatchLoadState.
// Across C = 1..32, base depth tapers monotonically as batch size rises:
//   - C = 1: MaxDepth (e.g. 8)
//   - C = 2..32: log2-tapered from MaxDepth down to MinDepth (e.g. 1 at C=32)
//   - C > MidMarketMaxBatch: 0 if DisableAboveMaxBatch is true, else MinDepth
//
// Live ComputeLoad and AcceptanceRate further taper K downward under high load or
// poor draft acceptance, never exceeding the batch-size ceiling.
func (s *DepthScheduler) Schedule(state BatchLoadState) DepthDecision {
	bs := state.BatchSize
	if bs < 1 {
		bs = 1
	}

	if s.cfg.DisableAboveMaxBatch && bs > s.cfg.MidMarketMaxBatch {
		return DepthDecision{
			BatchSize: bs,
			Depth:     0,
			BaseDepth: 0,
			Reason:    fmt.Sprintf("batch=%d exceeds mid-market cap %d; speculation disabled", bs, s.cfg.MidMarketMaxBatch),
		}
	}

	baseK := s.baseDepthForBatch(bs)
	k := baseK
	reason := "batch-taper"

	// Apply load-aware throttling when compute/KV pressure exceeds threshold.
	load := clamp01(state.ComputeLoad)
	if load > s.cfg.LoadThrottleThreshold && k > s.cfg.MinDepth {
		excess := (load - s.cfg.LoadThrottleThreshold) / (1.0 - s.cfg.LoadThrottleThreshold + 1e-9)
		scale := 1.0 - 0.75*clamp01(excess)
		throttled := int(math.Floor(float64(k) * scale))
		if throttled < s.cfg.MinDepth {
			throttled = s.cfg.MinDepth
		}
		if throttled < k {
			k = throttled
			reason = "load-throttled"
		}
	}

	// Apply acceptance-aware throttling if observed acceptance is below floor.
	if state.HasAcceptance {
		acc := clamp01(state.AcceptanceRate)
		if acc < s.cfg.MinAcceptanceForSpec {
			k = 0
			reason = "low-acceptance-disabled"
		} else if acc < 0.5 && k > s.cfg.MinDepth {
			k = maxInt(s.cfg.MinDepth, k/2)
			if reason == "batch-taper" {
				reason = "acceptance-tapered"
			}
		}
	}

	return DepthDecision{
		BatchSize: bs,
		Depth:     k,
		BaseDepth: baseK,
		Reason:    reason,
	}
}

// ScheduleTable returns the baseline bs -> K decisions for batch sizes [minBS, maxBS]
// with zero extra load throttling, useful for inspecting the scaling curve.
func (s *DepthScheduler) ScheduleTable(minBS, maxBS int) []DepthDecision {
	if minBS < 1 {
		minBS = 1
	}
	if maxBS < minBS {
		maxBS = minBS
	}
	out := make([]DepthDecision, 0, maxBS-minBS+1)
	for bs := minBS; bs <= maxBS; bs++ {
		out = append(out, s.Schedule(BatchLoadState{BatchSize: bs}))
	}
	return out
}

// baseDepthForBatch computes a smooth, monotonically non-increasing depth K across
// C = 1..MidMarketMaxBatch using log2 interpolation between MaxDepth and MinDepth.
func (s *DepthScheduler) baseDepthForBatch(bs int) int {
	if bs <= 1 {
		return s.cfg.MaxDepth
	}
	if bs >= s.cfg.MidMarketMaxBatch {
		return s.cfg.MinDepth
	}
	maxLog := math.Log2(float64(s.cfg.MidMarketMaxBatch))
	curLog := math.Log2(float64(bs))
	frac := curLog / maxLog // in (0, 1)
	span := float64(s.cfg.MaxDepth - s.cfg.MinDepth)
	k := int(math.Round(float64(s.cfg.MaxDepth) - frac*span))
	if k < s.cfg.MinDepth {
		k = s.cfg.MinDepth
	}
	if k > s.cfg.MaxDepth {
		k = s.cfg.MaxDepth
	}
	return k
}

func clamp01(v float64) float64 {
	if math.IsNaN(v) || v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
