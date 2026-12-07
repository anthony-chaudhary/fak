package gateway

import (
	"context"
	"fmt"
	"math"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/inferencetopology"
)

const TopologyTransitionReceiptSchema = "fak-topology-transition-receipt/1"

type TopologyState string

const (
	TopologyStateStable    TopologyState = "stable"
	TopologyStateDraining  TopologyState = "draining"
	TopologyStateSwitching TopologyState = "switching"
	TopologyStateVerifying TopologyState = "verifying"
)

type TopologySpec struct {
	TopologyID string `json:"topology_id"`
	TP         int    `json:"tp"`
	DP         int    `json:"dp"`
	PP         int    `json:"pp,omitempty"`
	EP         int    `json:"ep,omitempty"`
}

func TopologySpecFromRuntimeTopology(t inferencetopology.RuntimeTopology) TopologySpec {
	dp := len(t.Configured.Groups)
	if dp < 1 {
		dp = 1
	}
	tp, pp, ep := 1, 1, 1
	for _, g := range t.Configured.Groups {
		if g.TP > tp {
			tp = g.TP
		}
		if g.PP > pp {
			pp = g.PP
		}
		if g.EP > ep {
			ep = g.EP
		}
	}
	return TopologySpec{
		TopologyID: t.ID,
		TP:         tp,
		DP:         dp,
		PP:         pp,
		EP:         ep,
	}
}

type TopologyObservation struct {
	Timestamp     time.Time                     `json:"timestamp"`
	Concurrency   int                           `json:"concurrency"`
	PredictedGain float64                       `json:"predicted_gain"`
	Candidate     TopologySpec                  `json:"candidate"`
	Pressure      []TopologyPressureObservation `json:"pressure,omitempty"`
}

type TopologyActuatorHooks struct {
	Drain  func(ctx context.Context, from, to TopologySpec) error
	Switch func(ctx context.Context, from, to TopologySpec, kvReceipt KVTPTransferStrategyReceipt) error
	Verify func(ctx context.Context, target TopologySpec) error
	Revert func(ctx context.Context, incumbent TopologySpec) error
}

type TopologyControllerConfig struct {
	Incumbent          TopologySpec
	NumKVHeads         int
	ShadowOnly         bool
	MinSamples         int
	WindowSize         int
	GainStdErrFactor   float64
	PostSwitchCooldown time.Duration
	Hooks              TopologyActuatorHooks
	OnReceipt          func(TopologyTransitionReceipt)
}

func DefaultTopologyControllerConfig() TopologyControllerConfig {
	return TopologyControllerConfig{
		ShadowOnly:         true,
		MinSamples:         5,
		WindowSize:         16,
		GainStdErrFactor:   2.0,
		PostSwitchCooldown: 30 * time.Second,
	}
}

type TopologyTransitionReceipt struct {
	Schema              string                       `json:"schema"`
	Timestamp           time.Time                    `json:"timestamp"`
	ShadowOnly          bool                         `json:"shadow_only"`
	State               TopologyState                `json:"state"`
	StateTrace          []TopologyState              `json:"state_trace"`
	Action              string                       `json:"action"`
	Reason              string                       `json:"reason"`
	From                TopologySpec                 `json:"from"`
	Target              TopologySpec                 `json:"target"`
	Active              TopologySpec                 `json:"active"`
	Concurrency         int                          `json:"concurrency"`
	SampleCount         int                          `json:"sample_count"`
	MeanGain            float64                      `json:"mean_gain"`
	StdErr              float64                      `json:"std_err"`
	GainThreshold       float64                      `json:"gain_threshold"`
	CooldownRemainingMS int64                        `json:"cooldown_remaining_ms"`
	Switched            bool                         `json:"switched"`
	Aborted             bool                         `json:"aborted"`
	KVTransfer          *KVTPTransferStrategyReceipt `json:"kv_transfer,omitempty"`
}

type TopologyController struct {
	mu               sync.Mutex
	cfg              TopologyControllerConfig
	state            TopologyState
	incumbent        TopologySpec
	pendingCandidate TopologySpec
	samples          []float64
	lastSwitchAt     time.Time
}

func NewTopologyController(cfg TopologyControllerConfig) *TopologyController {
	if cfg.MinSamples <= 0 {
		cfg.MinSamples = 5
	}
	if cfg.WindowSize < cfg.MinSamples {
		cfg.WindowSize = cfg.MinSamples
	}
	if cfg.GainStdErrFactor <= 0 || math.IsNaN(cfg.GainStdErrFactor) || math.IsInf(cfg.GainStdErrFactor, 0) {
		cfg.GainStdErrFactor = 2.0
	}
	if cfg.PostSwitchCooldown < 0 {
		cfg.PostSwitchCooldown = 0
	}
	return &TopologyController{
		cfg:       cfg,
		state:     TopologyStateStable,
		incumbent: cfg.Incumbent,
	}
}

func (c *TopologyController) State() TopologyState {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.state
}

func (c *TopologyController) Incumbent() TopologySpec {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.incumbent
}

func (c *TopologyController) ShadowOnly() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.cfg.ShadowOnly
}

func (c *TopologyController) Observe(ctx context.Context, obs TopologyObservation) TopologyTransitionReceipt {
	c.mu.Lock()
	receipt := c.observeLocked(ctx, obs)
	cb := c.cfg.OnReceipt
	c.mu.Unlock()
	if cb != nil {
		cb(receipt)
	}
	return receipt
}

func (c *TopologyController) observeLocked(ctx context.Context, obs TopologyObservation) TopologyTransitionReceipt {
	now := obs.Timestamp
	if now.IsZero() {
		now = time.Now().UTC()
	}
	receipt := TopologyTransitionReceipt{
		Schema:      TopologyTransitionReceiptSchema,
		Timestamp:   now,
		ShadowOnly:  c.cfg.ShadowOnly,
		State:       c.state,
		StateTrace:  []TopologyState{c.state},
		From:        c.incumbent,
		Target:      obs.Candidate,
		Active:      c.incumbent,
		Concurrency: obs.Concurrency,
	}

	if math.IsNaN(obs.PredictedGain) || math.IsInf(obs.PredictedGain, 0) {
		receipt.Action = "hold"
		receipt.Reason = "invalid_gain_sample"
		return receipt
	}
	if obs.Candidate == (TopologySpec{}) || obs.Candidate == c.incumbent {
		c.pendingCandidate = TopologySpec{}
		c.samples = nil
		receipt.Action = "hold"
		receipt.Reason = "already_incumbent"
		return receipt
	}

	if c.pendingCandidate != obs.Candidate {
		c.pendingCandidate = obs.Candidate
		c.samples = nil
	}
	c.samples = append(c.samples, obs.PredictedGain)
	if len(c.samples) > c.cfg.WindowSize {
		c.samples = c.samples[len(c.samples)-c.cfg.WindowSize:]
	}

	mean, stdErr := gainMeanAndStdErr(c.samples)
	threshold := c.cfg.GainStdErrFactor * stdErr
	receipt.SampleCount = len(c.samples)
	receipt.MeanGain = mean
	receipt.StdErr = stdErr
	receipt.GainThreshold = threshold

	if !c.lastSwitchAt.IsZero() && c.cfg.PostSwitchCooldown > 0 {
		elapsed := now.Sub(c.lastSwitchAt)
		if elapsed < c.cfg.PostSwitchCooldown {
			receipt.CooldownRemainingMS = (c.cfg.PostSwitchCooldown - elapsed).Milliseconds()
			receipt.Action = "hold"
			receipt.Reason = "cooldown_active"
			return receipt
		}
	}

	if len(c.samples) < c.cfg.MinSamples {
		receipt.Action = "hold"
		receipt.Reason = "insufficient_samples"
		return receipt
	}
	if mean <= 0 || mean <= threshold {
		receipt.Action = "hold"
		receipt.Reason = "gain_below_hysteresis_threshold"
		return receipt
	}

	kvReceipt, kvErr := ResolveKVTPTransferStrategy(c.incumbent.TP, obs.Candidate.TP, c.cfg.NumKVHeads)
	receipt.KVTransfer = &kvReceipt
	if kvErr != nil || kvReceipt.Mode == KVTPTransferRefused {
		c.state = TopologyStateStable
		receipt.State = c.state
		receipt.Active = c.incumbent
		receipt.Aborted = true
		receipt.Action = "abort_kv_remap_refused"
		receipt.Reason = fmt.Sprintf("kv_remap_refused: %s", kvReceipt.RefusalError)
		return receipt
	}

	if c.cfg.ShadowOnly {
		receipt.Action = "shadow_recommend_switch"
		receipt.Reason = "shadow_transition_ready"
		return receipt
	}

	if ctx.Err() != nil {
		receipt.Aborted = true
		receipt.Action = "abort_context_canceled"
		receipt.Reason = ctx.Err().Error()
		return receipt
	}

	c.state = TopologyStateDraining
	receipt.StateTrace = append(receipt.StateTrace, c.state)
	if c.cfg.Hooks.Drain != nil {
		if err := c.cfg.Hooks.Drain(ctx, c.incumbent, obs.Candidate); err != nil {
			c.revertLocked(ctx)
			receipt.State = c.state
			receipt.StateTrace = append(receipt.StateTrace, c.state)
			receipt.Active = c.incumbent
			receipt.Aborted = true
			receipt.Action = "abort_drain_failed"
			receipt.Reason = fmt.Sprintf("drain_failed: %v", err)
			return receipt
		}
	}

	c.state = TopologyStateSwitching
	receipt.StateTrace = append(receipt.StateTrace, c.state)
	if c.cfg.Hooks.Switch != nil {
		if err := c.cfg.Hooks.Switch(ctx, c.incumbent, obs.Candidate, kvReceipt); err != nil {
			c.revertLocked(ctx)
			receipt.State = c.state
			receipt.StateTrace = append(receipt.StateTrace, c.state)
			receipt.Active = c.incumbent
			receipt.Aborted = true
			receipt.Action = "abort_switch_failed"
			receipt.Reason = fmt.Sprintf("switch_failed: %v", err)
			return receipt
		}
	}

	c.state = TopologyStateVerifying
	receipt.StateTrace = append(receipt.StateTrace, c.state)
	if c.cfg.Hooks.Verify != nil {
		if err := c.cfg.Hooks.Verify(ctx, obs.Candidate); err != nil {
			c.revertLocked(ctx)
			receipt.State = c.state
			receipt.StateTrace = append(receipt.StateTrace, c.state)
			receipt.Active = c.incumbent
			receipt.Aborted = true
			receipt.Action = "abort_verify_failed"
			receipt.Reason = fmt.Sprintf("verify_failed: %v", err)
			return receipt
		}
	}

	c.incumbent = obs.Candidate
	c.lastSwitchAt = now
	c.pendingCandidate = TopologySpec{}
	c.samples = nil
	c.state = TopologyStateStable
	receipt.State = c.state
	receipt.StateTrace = append(receipt.StateTrace, c.state)
	receipt.Active = c.incumbent
	receipt.Switched = true
	receipt.Action = "switched"
	receipt.Reason = "transition_verified"
	return receipt
}

func (c *TopologyController) revertLocked(ctx context.Context) {
	if c.cfg.Hooks.Revert != nil {
		_ = c.cfg.Hooks.Revert(ctx, c.incumbent)
	}
	c.state = TopologyStateStable
}

func gainMeanAndStdErr(samples []float64) (float64, float64) {
	n := len(samples)
	if n == 0 {
		return 0, 0
	}
	var sum float64
	for _, v := range samples {
		sum += v
	}
	mean := sum / float64(n)
	if n < 2 {
		return mean, 0
	}
	var sq float64
	for _, v := range samples {
		d := v - mean
		sq += d * d
	}
	variance := sq / float64(n-1)
	stdErr := math.Sqrt(variance) / math.Sqrt(float64(n))
	return mean, stdErr
}
