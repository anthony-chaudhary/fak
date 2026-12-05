package gateway

import (
	"errors"
	"fmt"
	"sort"
	"sync"
	"time"
)

// RoutingStrategy selects how Route picks among the tiers that satisfy a request.
type RoutingStrategy string

const (
	StrategySizeBased    RoutingStrategy = "size"
	StrategyLatencyBased RoutingStrategy = "latency"
	// StrategyCostBased routes to the cheapest tier that still satisfies the request.
	StrategyCostBased RoutingStrategy = "cost"
	StrategyHybrid    RoutingStrategy = "hybrid"
)

// LatencyClass is the latency requirement carried by a request.
type LatencyClass string

const (
	// LatencyUnknown leaves latency unconstrained (no interactive-only filtering).
	LatencyUnknown     LatencyClass = ""
	LatencyInteractive LatencyClass = "interactive"
	LatencyBatch       LatencyClass = "batch"
)

type Complexity int

const (
	// ComplexityLow may be served by any tier (floor index 0).
	ComplexityLow Complexity = iota
	// ComplexityMedium requires at least the 2nd tier by capability (floor index 1).
	ComplexityMedium
	// ComplexityHigh requires at least the 3rd tier by capability (floor index 2).
	ComplexityHigh
)

func (c Complexity) floorIndex(nTiers int) int {
	idx := int(c)
	if idx >= nTiers {
		idx = nTiers - 1
	}
	if idx < 0 {
		idx = 0
	}
	return idx
}

type Tier struct {
	// Name is the tier label used in decisions and metrics (e.g. "small").
	Name string
	// Model is the engine/model id the host dispatches to when this tier is chosen.
	Model string
	// MaxPromptTokens is the largest prompt this tier serves. 0 means unbounded.
	MaxPromptTokens int
	// CostPerMTok is the relative cost per million tokens, used by StrategyCostBased.
	CostPerMTok float64
	Interactive bool
}

type RequestClass struct {
	// PromptTokens is the estimated prompt length in tokens.
	PromptTokens int
	// Latency is the request's latency requirement.
	Latency LatencyClass
	// Complexity is the request's coarse difficulty.
	Complexity     Complexity
	MaxCostPerMTok float64
	// AffinityKey is an optional key for multi-turn prompt cache affinity.
	AffinityKey string
}

// TierPolicyConfig is the configurable routing policy: the strategy and the ordered tiers.
type TierPolicyConfig struct {
	Strategy RoutingStrategy
	Tiers    []Tier
}

func DefaultTierPolicyConfig() TierPolicyConfig {
	return TierPolicyConfig{
		Strategy: StrategyHybrid,
		Tiers: []Tier{
			{Name: "small", Model: "small", MaxPromptTokens: 4096, CostPerMTok: 1, Interactive: true},
			{Name: "medium", Model: "medium", MaxPromptTokens: 32768, CostPerMTok: 5, Interactive: true},
			{Name: "large", Model: "large", MaxPromptTokens: 0, CostPerMTok: 20, Interactive: false},
		},
	}
}

func (c TierPolicyConfig) Validate() error {
	if len(c.Tiers) == 0 {
		return errors.New("routing: config has no tiers")
	}
	switch c.Strategy {
	case "", StrategySizeBased, StrategyLatencyBased, StrategyCostBased, StrategyHybrid:
	default:
		return fmt.Errorf("routing: unknown strategy %q", c.Strategy)
	}
	seen := make(map[string]bool, len(c.Tiers))
	for i, t := range c.Tiers {
		if t.Name == "" {
			return fmt.Errorf("routing: tier %d has an empty name", i)
		}
		if seen[t.Name] {
			return fmt.Errorf("routing: duplicate tier name %q", t.Name)
		}
		seen[t.Name] = true
		if t.MaxPromptTokens < 0 {
			return fmt.Errorf("routing: tier %q has negative MaxPromptTokens", t.Name)
		}
	}
	return nil
}

var ErrNoTier = errors.New("routing: no healthy tier satisfies the request")

type Decision struct {
	Tier      Tier
	Fallbacks []Tier
	Strategy  RoutingStrategy
	Reason    string
}

type TierPolicy struct {
	cfg      TierPolicyConfig
	strategy RoutingStrategy

	mu        sync.RWMutex
	unhealthy map[string]bool      // tier name -> down (a hard, caller-managed health flag)
	cooldown  map[string]time.Time // tier name -> demotion expiry (a self-recovering demotion)
	now       func() time.Time     // injectable clock; nil => time.Now (kept testable)
}

// NewTierPolicy validates cfg and returns a TierPolicy with every tier healthy.
func NewTierPolicy(cfg TierPolicyConfig) (*TierPolicy, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	strategy := cfg.Strategy
	if strategy == "" {
		strategy = StrategySizeBased
	}
	return &TierPolicy{cfg: cfg, strategy: strategy, unhealthy: make(map[string]bool), cooldown: make(map[string]time.Time)}, nil
}

func (r *TierPolicy) clock() time.Time {
	if r.now != nil {
		return r.now()
	}
	return time.Now()
}

func (r *TierPolicy) SetHealth(name string, healthy bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if healthy {
		delete(r.unhealthy, name)
	} else {
		r.unhealthy[name] = true
	}
}

func (r *TierPolicy) DemoteModel(model string, cooldown time.Duration) {
	if model == "" || cooldown <= 0 {
		return
	}
	until := r.clock().Add(cooldown)
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, t := range r.cfg.Tiers {
		if t.Model == model {
			if cur, ok := r.cooldown[t.Name]; !ok || until.After(cur) {
				r.cooldown[t.Name] = until
			}
		}
	}
}

func (r *TierPolicy) demotedLocked(name string) bool {
	until, ok := r.cooldown[name]
	if !ok {
		return false
	}
	return r.clock().Before(until)
}

func (r *TierPolicy) Healthy(name string) bool {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return !r.unhealthy[name] && !r.demotedLocked(name)
}

func (r *TierPolicy) Route(req RequestClass) (Decision, error) {
	r.mu.RLock()
	defer r.mu.RUnlock()

	floor := req.Complexity.floorIndex(len(r.cfg.Tiers))

	// 1. CANDIDATES: index-tagged so the complexity floor and ascending order survive.
	type cand struct {
		idx  int
		tier Tier
	}
	var cands []cand
	for i, t := range r.cfg.Tiers {
		if r.unhealthy[t.Name] || r.demotedLocked(t.Name) {
			continue // hard-down (SetHealth) or under an entitlement-403 cooldown (DemoteModel)
		}
		if i < floor {
			continue // below the complexity floor
		}
		if t.MaxPromptTokens != 0 && req.PromptTokens > t.MaxPromptTokens {
			continue // not enough capacity for the prompt
		}
		if req.Latency == LatencyInteractive && !t.Interactive {
			continue // interactive turn cannot use a batch-only tier
		}
		if req.MaxCostPerMTok > 0 && t.CostPerMTok > req.MaxCostPerMTok {
			continue // priced above the request's max_price ceiling (fail-closed to ErrNoTier)
		}
		cands = append(cands, cand{idx: i, tier: t})
	}
	if len(cands) == 0 {
		return Decision{}, ErrNoTier
	}

	// 2. SELECT by strategy.
	winner := 0 // index into cands
	switch r.strategy {
	case StrategyCostBased:
		for i := range cands {
			if cands[i].tier.CostPerMTok < cands[winner].tier.CostPerMTok {
				winner = i
			}
		}
	case StrategyLatencyBased:
		if req.Latency == LatencyBatch {
			winner = len(cands) - 1 // largest capacity == best throughput
		} else {
			winner = 0 // smallest/fastest adequate tier
		}
	default: // StrategySizeBased, StrategyHybrid: smallest adequate tier.
		winner = 0
	}

	// 3. FALLBACK: every OTHER healthy candidate, ascending by capacity (unbounded last).
	fallbacks := make([]Tier, 0, len(cands)-1)
	for i := range cands {
		if i == winner {
			continue
		}
		fallbacks = append(fallbacks, cands[i].tier)
	}
	sort.SliceStable(fallbacks, func(a, b int) bool {
		return tierCapacityLess(fallbacks[a], fallbacks[b])
	})

	reason := fmt.Sprintf("strategy=%s prompt_tokens=%d latency=%s complexity=%d",
		r.strategy, req.PromptTokens, req.Latency, req.Complexity)
	if req.MaxCostPerMTok > 0 {
		reason += fmt.Sprintf(" max_cost_per_mtok=%g", req.MaxCostPerMTok)
	}
	reason += fmt.Sprintf(" -> tier=%s", cands[winner].tier.Name)

	return Decision{
		Tier:      cands[winner].tier,
		Fallbacks: fallbacks,
		Strategy:  r.strategy,
		Reason:    reason,
	}, nil
}

// tierCapacityLess orders tiers ascending by capacity; an unbounded tier (0) sorts last.
func tierCapacityLess(a, b Tier) bool {
	if a.MaxPromptTokens == 0 {
		return false
	}
	if b.MaxPromptTokens == 0 {
		return true
	}
	return a.MaxPromptTokens < b.MaxPromptTokens
}

func Classify(promptTokens int, latency LatencyClass, complexity Complexity) RequestClass {
	if promptTokens < 0 {
		promptTokens = 0
	}
	return RequestClass{PromptTokens: promptTokens, Latency: latency, Complexity: complexity}
}
