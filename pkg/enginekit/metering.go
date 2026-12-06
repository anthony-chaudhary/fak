package enginekit

import (
	"context"
	"strconv"
	"strings"
	"sync"
	"time"
)

type UsageEvent struct {
	EngineID         string    `json:"engine_id"`
	SpecDigest       string    `json:"spec_digest"`
	Generation       int       `json:"generation,omitempty"`
	SessionID        string    `json:"session_id"`
	TenantID         string    `json:"tenant_id,omitempty"`
	PromptTokens     int       `json:"prompt_tokens"`
	CompletionTokens int       `json:"completion_tokens"`
	TotalTokens      int       `json:"total_tokens"`
	PrefillMs        float64   `json:"prefill_ms"`
	DecodeMs         float64   `json:"decode_ms"`
	CostUSD          float64   `json:"cost_usd"`
	Allowed          bool      `json:"allowed"`
	Admitted         bool      `json:"admitted"`
	Timestamp        time.Time `json:"timestamp"`
}

type BillingSink interface {
	RecordUsage(ctx context.Context, event UsageEvent) error
}

type MeteringConfig struct {
	HostHourlyRateUSD float64 `json:"host_hourly_rate_usd"`
}

type TierCostSummary struct {
	Tier           ComponentTier `json:"tier"`
	ComponentCount int           `json:"component_count"`
	CostUSD        float64       `json:"cost_usd"`
}

type ComponentCostAttribution struct {
	ComponentID    string        `json:"component_id"`
	Plane          EnginePlane   `json:"plane"`
	Tier           ComponentTier `json:"tier"`
	UnitBasis      string        `json:"unit_basis,omitempty"`
	Owner          string        `json:"owner,omitempty"`
	CostCenter     string        `json:"cost_center,omitempty"`
	RatePerUnitUSD float64       `json:"rate_per_unit_usd"`
	UnitsConsumed  float64       `json:"units_consumed"`
	CostUSD        float64       `json:"cost_usd"`
}

type MeteringSnapshot struct {
	EngineID             string                            `json:"engine_id"`
	SpecDigest           string                            `json:"spec_digest"`
	Generation           int                               `json:"generation,omitempty"`
	ActivePrefillMs      float64                           `json:"active_prefill_ms"`
	ActiveDecodeMs       float64                           `json:"active_decode_ms"`
	CompileMs            float64                           `json:"compile_ms"`
	IdleMs               float64                           `json:"idle_ms"`
	DutyCycle            float64                           `json:"duty_cycle"`
	HostHourlyRateUSD    float64                           `json:"host_hourly_rate_usd"`
	HostCostUSD          float64                           `json:"host_cost_usd"`
	ComponentCostUSD     float64                           `json:"component_cost_usd"`
	TotalCostUSD         float64                           `json:"total_cost_usd"`
	CostPerMillionTokUSD float64                           `json:"cost_per_million_tok_usd"`
	CostPerTurnUSD       float64                           `json:"cost_per_turn_usd"`
	TotalTurns           int64                             `json:"total_turns"`
	TotalTokens          int64                             `json:"total_tokens"`
	PromptTokens         int64                             `json:"prompt_tokens"`
	CompletionTokens     int64                             `json:"completion_tokens"`
	TierBreakdown        map[ComponentTier]TierCostSummary `json:"tier_breakdown,omitempty"`
	Components           []ComponentCostAttribution        `json:"components,omitempty"`
}

type CostSavingsDelta struct {
	BeforeCostPerMillionTokUSD float64 `json:"before_cost_per_million_tok_usd"`
	AfterCostPerMillionTokUSD  float64 `json:"after_cost_per_million_tok_usd"`
	DeltaCostPerMillionTokUSD  float64 `json:"delta_cost_per_million_tok_usd"`
	SavingsPctPerMillionTok    float64 `json:"savings_pct_per_million_tok"`
	BeforeCostPerTurnUSD       float64 `json:"before_cost_per_turn_usd"`
	AfterCostPerTurnUSD        float64 `json:"after_cost_per_turn_usd"`
	DeltaCostPerTurnUSD        float64 `json:"delta_cost_per_turn_usd"`
	SavingsPctPerTurn          float64 `json:"savings_pct_per_turn"`
	BeforeDutyCycle            float64 `json:"before_duty_cycle"`
	AfterDutyCycle             float64 `json:"after_duty_cycle"`
	DeltaDutyCycle             float64 `json:"delta_duty_cycle"`
	Improved                   bool    `json:"improved"`
}

func ComputeCostSavingsDelta(before, after MeteringSnapshot) CostSavingsDelta {
	deltaMtok := before.CostPerMillionTokUSD - after.CostPerMillionTokUSD
	deltaTurn := before.CostPerTurnUSD - after.CostPerTurnUSD
	var pctMtok, pctTurn float64
	if before.CostPerMillionTokUSD > 0 {
		pctMtok = (deltaMtok / before.CostPerMillionTokUSD) * 100.0
	}
	if before.CostPerTurnUSD > 0 {
		pctTurn = (deltaTurn / before.CostPerTurnUSD) * 100.0
	}
	return CostSavingsDelta{
		BeforeCostPerMillionTokUSD: before.CostPerMillionTokUSD,
		AfterCostPerMillionTokUSD:  after.CostPerMillionTokUSD,
		DeltaCostPerMillionTokUSD:  deltaMtok,
		SavingsPctPerMillionTok:    pctMtok,
		BeforeCostPerTurnUSD:       before.CostPerTurnUSD,
		AfterCostPerTurnUSD:        after.CostPerTurnUSD,
		DeltaCostPerTurnUSD:        deltaTurn,
		SavingsPctPerTurn:          pctTurn,
		BeforeDutyCycle:            before.DutyCycle,
		AfterDutyCycle:             after.DutyCycle,
		DeltaDutyCycle:             after.DutyCycle - before.DutyCycle,
		Improved:                   deltaMtok > 0 || deltaTurn > 0,
	}
}

type runnerMetering struct {
	mu                sync.Mutex
	startedAt         time.Time
	hostHourlyRateUSD float64
	activePrefillMs   float64
	activeDecodeMs    float64
	compileMs         float64
	explicitIdleMs    float64
	totalTurns        int64
	promptTokens      int64
	completionTokens  int64
	sink              BillingSink
}

func newRunnerMetering(spec EngineSpec, sink BillingSink) runnerMetering {
	return runnerMetering{
		startedAt:         time.Now(),
		hostHourlyRateUSD: parseHardwareHourlyRate(spec.Hardware),
		sink:              sink,
	}
}

func parseHardwareHourlyRate(hw HardwareTarget) float64 {
	for _, key := range []string{"cost_per_hour_usd", "hourly_rate_usd"} {
		if raw := strings.TrimSpace(hw.Metadata[key]); raw != "" {
			if v, err := strconv.ParseFloat(raw, 64); err == nil && v >= 0 {
				return v
			}
		}
	}
	return 0
}

func (m *runnerMetering) setConfig(cfg MeteringConfig) {
	m.mu.Lock()
	if cfg.HostHourlyRateUSD >= 0 {
		m.hostHourlyRateUSD = cfg.HostHourlyRateUSD
	}
	m.mu.Unlock()
}

func (m *runnerMetering) setSink(sink BillingSink) {
	m.mu.Lock()
	m.sink = sink
	m.mu.Unlock()
}

func (m *runnerMetering) billingSink() BillingSink {
	m.mu.Lock()
	s := m.sink
	m.mu.Unlock()
	return s
}

func (m *runnerMetering) recordCompile(d time.Duration) {
	if d <= 0 {
		return
	}
	m.mu.Lock()
	m.compileMs += float64(d) / float64(time.Millisecond)
	m.mu.Unlock()
}

func (m *runnerMetering) recordDutySample(prefill, decode, compile, idle time.Duration) {
	m.mu.Lock()
	if prefill > 0 {
		m.activePrefillMs += float64(prefill) / float64(time.Millisecond)
	}
	if decode > 0 {
		m.activeDecodeMs += float64(decode) / float64(time.Millisecond)
	}
	if compile > 0 {
		m.compileMs += float64(compile) / float64(time.Millisecond)
	}
	if idle > 0 {
		m.explicitIdleMs += float64(idle) / float64(time.Millisecond)
	}
	m.mu.Unlock()
}

func computeTurnSplitMs(dec DecodeResult, elapsed time.Duration) (float64, float64) {
	if elapsed > 0 {
		totalMs := float64(elapsed) / float64(time.Millisecond)
		prefillMs := dec.TTFTMs
		if prefillMs < 0 {
			prefillMs = 0
		}
		if prefillMs > totalMs {
			prefillMs = totalMs
		}
		return prefillMs, totalMs - prefillMs
	}
	prefillMs := dec.TTFTMs
	if prefillMs < 0 {
		prefillMs = 0
	}
	var decodeMs float64
	if dec.TauMsPerTok > 0 && dec.Tokens > 0 {
		decodeMs = dec.TauMsPerTok * float64(dec.Tokens)
	}
	return prefillMs, decodeMs
}

func (m *runnerMetering) recordTurn(dec DecodeResult, elapsed time.Duration) (float64, float64, float64) {
	prefillMs, decodeMs := computeTurnSplitMs(dec, elapsed)
	m.mu.Lock()
	m.totalTurns++
	m.promptTokens += int64(dec.PromptTokens)
	m.completionTokens += int64(dec.Tokens)
	m.activePrefillMs += prefillMs
	m.activeDecodeMs += decodeMs
	rate := m.hostHourlyRateUSD
	m.mu.Unlock()
	return prefillMs, decodeMs, rate
}

func componentUnitsAndCost(c Component, turns int64, totalTokens int64, windowHours, activeHours float64) (ComponentTier, float64, float64) {
	if c.Commercial == nil {
		return TierFree, 0, 0
	}
	tier := c.Commercial.Tier
	if tier == "" {
		tier = TierFree
	}
	rate := c.Commercial.RatePerUnitUSD
	if rate <= 0 {
		return tier, 0, 0
	}
	var units float64
	switch strings.ToLower(strings.TrimSpace(c.Commercial.UnitBasis)) {
	case "turn", "turns", "request", "requests":
		units = float64(turns)
	case "1m_tokens", "million_tokens", "mtok":
		units = float64(totalTokens) / 1e6
	case "1k_tokens", "ktok":
		units = float64(totalTokens) / 1e3
	case "token", "tokens":
		units = float64(totalTokens)
	case "hour", "hours", "hr":
		units = windowHours
	case "active_hour", "active_hours":
		units = activeHours
	}
	return tier, units, units * rate
}

func (m *runnerMetering) snapshot(engineID, specDigest string, gen int, components []ComponentState) MeteringSnapshot {
	m.mu.Lock()
	prefillMs := m.activePrefillMs
	decodeMs := m.activeDecodeMs
	compileMs := m.compileMs
	explicitIdleMs := m.explicitIdleMs
	turns := m.totalTurns
	promptTok := m.promptTokens
	compTok := m.completionTokens
	rate := m.hostHourlyRateUSD
	wallMs := float64(time.Since(m.startedAt)) / float64(time.Millisecond)
	m.mu.Unlock()

	activeMs := prefillMs + decodeMs
	idleMs := explicitIdleMs
	if idleMs == 0 && wallMs > activeMs+compileMs {
		idleMs = wallMs - activeMs - compileMs
	}
	totalWindowMs := activeMs + compileMs + idleMs
	var dutyCycle float64
	if totalWindowMs > 0 {
		dutyCycle = activeMs / totalWindowMs
	}

	windowHours := totalWindowMs / (1000.0 * 3600.0)
	activeHours := activeMs / (1000.0 * 3600.0)
	hostCostUSD := windowHours * rate
	totalTokens := promptTok + compTok

	tiers := make(map[ComponentTier]TierCostSummary)
	var compAttrs []ComponentCostAttribution
	var compCostUSD float64
	for _, cs := range components {
		tier, units, cost := componentUnitsAndCost(cs.Component, turns, totalTokens, windowHours, activeHours)
		summary := tiers[tier]
		summary.Tier = tier
		summary.ComponentCount++
		summary.CostUSD += cost
		tiers[tier] = summary
		compCostUSD += cost
		if cs.Component.Commercial != nil {
			compAttrs = append(compAttrs, ComponentCostAttribution{
				ComponentID:    cs.Component.ID,
				Plane:          cs.Component.Plane,
				Tier:           tier,
				UnitBasis:      cs.Component.Commercial.UnitBasis,
				Owner:          cs.Component.Commercial.Owner,
				CostCenter:     cs.Component.Commercial.CostCenter,
				RatePerUnitUSD: cs.Component.Commercial.RatePerUnitUSD,
				UnitsConsumed:  units,
				CostUSD:        cost,
			})
		}
	}

	totalCostUSD := hostCostUSD + compCostUSD
	var costPerMTok, costPerTurn float64
	if totalTokens > 0 {
		costPerMTok = (totalCostUSD / float64(totalTokens)) * 1_000_000.0
	}
	if turns > 0 {
		costPerTurn = totalCostUSD / float64(turns)
	}

	return MeteringSnapshot{
		EngineID:             engineID,
		SpecDigest:           specDigest,
		Generation:           gen,
		ActivePrefillMs:      prefillMs,
		ActiveDecodeMs:       decodeMs,
		CompileMs:            compileMs,
		IdleMs:               idleMs,
		DutyCycle:            dutyCycle,
		HostHourlyRateUSD:    rate,
		HostCostUSD:          hostCostUSD,
		ComponentCostUSD:     compCostUSD,
		TotalCostUSD:         totalCostUSD,
		CostPerMillionTokUSD: costPerMTok,
		CostPerTurnUSD:       costPerTurn,
		TotalTurns:           turns,
		TotalTokens:          totalTokens,
		PromptTokens:         promptTok,
		CompletionTokens:     compTok,
		TierBreakdown:        tiers,
		Components:           compAttrs,
	}
}

func (r *Runner) SetMeteringConfig(cfg MeteringConfig) {
	r.metering.setConfig(cfg)
}

func (r *Runner) SetBillingSink(sink BillingSink) {
	r.metering.setSink(sink)
}

func (r *Runner) RecordCompileDuration(d time.Duration) {
	r.metering.recordCompile(d)
}

func (r *Runner) RecordDutyCycleSample(prefill, decode, compile, idle time.Duration) {
	r.metering.recordDutySample(prefill, decode, compile, idle)
}

func (r *Runner) Metering() MeteringSnapshot {
	r.mu.Lock()
	eng := r.engine
	gen := r.generation
	comps := cloneComponentStates(r.components)
	r.mu.Unlock()
	return r.metering.snapshot(eng.Spec().ID, eng.SpecDigest(), gen, comps)
}
