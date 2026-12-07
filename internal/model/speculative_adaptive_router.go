package model

import (
	"context"
	"math"
	"sync"
	"time"
)

type AdaptiveSpecConfig struct {
	MaxK                    int
	MaxConcurrencyForSpec   int
	SchedulePoints          []SDSchedulePoint
	EWMAAlpha               float64
	InitialSurvival         float64
	BaseVerifyCost          float64
	ConcurrencyCostSlope    float64
	DisableHysteresisRounds int
	ProbeIntervalRounds     int
	ProbeK                  int
}

func DefaultAdaptiveSpecConfig() AdaptiveSpecConfig {
	return AdaptiveSpecConfig{
		MaxK:                    8,
		MaxConcurrencyForSpec:   16,
		EWMAAlpha:               0.25,
		InitialSurvival:         0.70,
		BaseVerifyCost:          0.25,
		ConcurrencyCostSlope:    0.05,
		DisableHysteresisRounds: 2,
		ProbeIntervalRounds:     8,
		ProbeK:                  2,
	}
}

func normalizeAdaptiveSpecConfig(cfg AdaptiveSpecConfig) AdaptiveSpecConfig {
	def := DefaultAdaptiveSpecConfig()
	if cfg.MaxK <= 0 {
		cfg.MaxK = def.MaxK
	}
	if cfg.MaxConcurrencyForSpec <= 0 {
		cfg.MaxConcurrencyForSpec = def.MaxConcurrencyForSpec
	}
	if cfg.EWMAAlpha <= 0 || cfg.EWMAAlpha > 1 {
		cfg.EWMAAlpha = def.EWMAAlpha
	}
	if cfg.InitialSurvival <= 0 || cfg.InitialSurvival > 1 {
		cfg.InitialSurvival = def.InitialSurvival
	}
	if cfg.BaseVerifyCost <= 0 || cfg.BaseVerifyCost >= 1 {
		cfg.BaseVerifyCost = def.BaseVerifyCost
	}
	if cfg.ConcurrencyCostSlope < 0 {
		cfg.ConcurrencyCostSlope = def.ConcurrencyCostSlope
	}
	if cfg.DisableHysteresisRounds <= 0 {
		cfg.DisableHysteresisRounds = def.DisableHysteresisRounds
	}
	if cfg.ProbeIntervalRounds <= 0 {
		cfg.ProbeIntervalRounds = def.ProbeIntervalRounds
	}
	if cfg.ProbeK <= 0 {
		cfg.ProbeK = def.ProbeK
	}
	if cfg.ProbeK > cfg.MaxK {
		cfg.ProbeK = cfg.MaxK
	}
	return cfg
}

func defaultSchedulePoints(maxK, maxConcurrency int) []SDSchedulePoint {
	if maxConcurrency <= 1 {
		return []SDSchedulePoint{{BatchSize: 1, K: 0}}
	}
	pts := []SDSchedulePoint{{BatchSize: 1, K: maxK}}
	prevK := maxK
	for b := 2; b < maxConcurrency; b++ {
		frac := 1.0 - float64(b-1)/float64(maxConcurrency-1)
		k := int(math.Ceil(float64(maxK) * frac))
		if k > prevK {
			k = prevK
		}
		if k < 1 {
			k = 1
		}
		if k != prevK {
			pts = append(pts, SDSchedulePoint{BatchSize: b, K: k})
			prevK = k
		}
	}
	pts = append(pts, SDSchedulePoint{BatchSize: maxConcurrency, K: 0})
	return pts
}

type AdaptiveSpecController struct {
	mu               sync.Mutex
	cfg              AdaptiveSpecConfig
	schedule         DynamicSDSchedule
	survival         []float64
	lowStreak        int
	inFallback       bool
	roundsInFallback int
	probeCount       int
}

func NewAdaptiveSpecController(cfg AdaptiveSpecConfig) *AdaptiveSpecController {
	cfg = normalizeAdaptiveSpecConfig(cfg)
	points := cfg.SchedulePoints
	if len(points) == 0 {
		points = defaultSchedulePoints(cfg.MaxK, cfg.MaxConcurrencyForSpec)
	}
	sched, err := NewDynamicSDSchedule(points, cfg.MaxConcurrencyForSpec, cfg.MaxK)
	if err != nil {
		sched, _ = NewDynamicSDSchedule(defaultSchedulePoints(cfg.MaxK, cfg.MaxConcurrencyForSpec), cfg.MaxConcurrencyForSpec, cfg.MaxK)
	}
	survival := make([]float64, cfg.MaxK)
	for i := range survival {
		survival[i] = cfg.InitialSurvival
	}
	return &AdaptiveSpecController{
		cfg:      cfg,
		schedule: sched,
		survival: survival,
	}
}

func (c *AdaptiveSpecController) MaxK() int {
	if c == nil {
		return 0
	}
	return c.cfg.MaxK
}

func (c *AdaptiveSpecController) MarginalVerifyCost(inflight int) float64 {
	if c == nil {
		return 0.25
	}
	if inflight < 1 {
		inflight = 1
	}
	cost := c.cfg.BaseVerifyCost + c.cfg.ConcurrencyCostSlope*float64(inflight-1)
	if cost < 0.05 {
		cost = 0.05
	}
	if cost > 0.99 {
		cost = 0.99
	}
	return cost
}

func (c *AdaptiveSpecController) RecommendedK(inflight int) int {
	if c == nil {
		return 0
	}
	if inflight < 1 {
		inflight = 1
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	if inflight >= c.cfg.MaxConcurrencyForSpec {
		return 0
	}

	schedK, ok := c.schedule.K(inflight)
	if !ok {
		schedK = c.cfg.MaxK
	}
	if schedK <= 0 {
		return 0
	}

	if c.inFallback {
		c.roundsInFallback++
		if c.roundsInFallback >= c.cfg.ProbeIntervalRounds {
			c.roundsInFallback = 0
			c.probeCount++
			k := c.cfg.ProbeK
			if k > schedK {
				k = schedK
			}
			return k
		}
		return 0
	}

	cost := c.MarginalVerifyCost(inflight)
	survL := 0
	limit := schedK
	if limit > len(c.survival) {
		limit = len(c.survival)
	}
	for k := 0; k < limit; k++ {
		if c.survival[k] >= cost {
			survL = k + 1
		} else {
			break
		}
	}

	if survL == 0 && c.lowStreak < c.cfg.DisableHysteresisRounds {
		return 1
	}
	return survL
}

func (c *AdaptiveSpecController) RecordOutcome(proposed, accepted int) {
	if c == nil {
		return
	}
	if proposed < 0 {
		proposed = 0
	}
	if accepted < 0 {
		accepted = 0
	}
	if accepted > proposed {
		accepted = proposed
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	if proposed == 0 {
		return
	}

	limit := proposed
	if limit > len(c.survival) {
		limit = len(c.survival)
	}
	alpha := c.cfg.EWMAAlpha
	for k := 0; k < limit; k++ {
		obs := 0.0
		if k < accepted {
			obs = 1.0
		}
		c.survival[k] = (1.0-alpha)*c.survival[k] + alpha*obs
	}

	baseCost := c.MarginalVerifyCost(1)
	if c.survival[0] < baseCost {
		c.lowStreak++
		if c.lowStreak >= c.cfg.DisableHysteresisRounds {
			c.inFallback = true
			c.roundsInFallback = 0
		}
	} else {
		c.lowStreak = 0
		if c.inFallback {
			c.inFallback = false
			c.roundsInFallback = 0
		}
	}
}

func (c *AdaptiveSpecController) SurvivalCurve() []float64 {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]float64(nil), c.survival...)
}

func (c *AdaptiveSpecController) InFallback() bool {
	if c == nil {
		return false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.inFallback
}

func (c *AdaptiveSpecController) ProbeCount() int {
	if c == nil {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.probeCount
}

type SpeculativeStrategy string

const (
	SpecStrategyNone   SpeculativeStrategy = "none"
	SpecStrategySuffix SpeculativeStrategy = "suffix"
	SpecStrategyMTP    SpeculativeStrategy = "mtp"
)

type MultiStrategyConfig struct {
	SuffixScoreThreshold   float64
	SwitchHysteresisMargin float64
	RateEWMAAlpha          float64
	MaxDraft               int
	DefaultScope           SuffixScope
	InflightFn             func() int
}

func DefaultMultiStrategyConfig() MultiStrategyConfig {
	return MultiStrategyConfig{
		SuffixScoreThreshold:   1.2,
		SwitchHysteresisMargin: 0.15,
		RateEWMAAlpha:          0.30,
		MaxDraft:               8,
	}
}

func normalizeMultiStrategyConfig(cfg MultiStrategyConfig) MultiStrategyConfig {
	def := DefaultMultiStrategyConfig()
	if cfg.SuffixScoreThreshold <= 0 {
		cfg.SuffixScoreThreshold = def.SuffixScoreThreshold
	}
	if cfg.SwitchHysteresisMargin < 0 {
		cfg.SwitchHysteresisMargin = def.SwitchHysteresisMargin
	}
	if cfg.RateEWMAAlpha <= 0 || cfg.RateEWMAAlpha > 1 {
		cfg.RateEWMAAlpha = def.RateEWMAAlpha
	}
	if cfg.MaxDraft <= 0 {
		cfg.MaxDraft = def.MaxDraft
	}
	return cfg
}

type MultiStrategyTelemetry struct {
	ActiveStrategy   SpeculativeStrategy           `json:"active_strategy"`
	LastEffectiveK   int                           `json:"last_effective_k"`
	LastInflight     int                           `json:"last_inflight"`
	LastSuffixScore  float64                       `json:"last_suffix_score"`
	SuffixTokPerMS   float64                       `json:"suffix_tok_per_ms"`
	MTPTokPerMS      float64                       `json:"mtp_tok_per_ms"`
	RoundsByStrategy map[SpeculativeStrategy]int64 `json:"rounds_by_strategy"`
	StrategySwitches int64                         `json:"strategy_switches"`
	SuffixBytesUsed  int64                         `json:"suffix_bytes_used"`
}

type MultiStrategyDrafter struct {
	mu               sync.Mutex
	cfg              MultiStrategyConfig
	suffix           *OnlineSuffixDrafter
	neural           ProposalGenerator
	controller       *AdaptiveSpecController
	activeStrategy   SpeculativeStrategy
	hasActive        bool
	lastEffectiveK   int
	lastInflight     int
	lastSuffixScore  float64
	suffixTokPerMS   float64
	mtpTokPerMS      float64
	suffixSamples    int64
	mtpSamples       int64
	roundsByStrategy map[SpeculativeStrategy]int64
	strategySwitches int64
}

func NewMultiStrategyDrafter(
	suffix *OnlineSuffixDrafter,
	neural ProposalGenerator,
	controller *AdaptiveSpecController,
	cfg MultiStrategyConfig,
) *MultiStrategyDrafter {
	cfg = normalizeMultiStrategyConfig(cfg)
	if suffix == nil {
		suffixCfg := DefaultOnlineSuffixConfig()
		suffixCfg.DefaultScope = cfg.DefaultScope
		suffix = NewOnlineSuffixDrafter(suffixCfg)
	}
	if controller == nil {
		ctrlCfg := DefaultAdaptiveSpecConfig()
		ctrlCfg.MaxK = cfg.MaxDraft
		controller = NewAdaptiveSpecController(ctrlCfg)
	}
	return &MultiStrategyDrafter{
		cfg:              cfg,
		suffix:           suffix,
		neural:           neural,
		controller:       controller,
		activeStrategy:   SpecStrategyNone,
		roundsByStrategy: make(map[SpeculativeStrategy]int64),
	}
}

func (d *MultiStrategyDrafter) Name() string {
	return "multi_strategy"
}

func (d *MultiStrategyDrafter) MaxDraft() int {
	if d == nil {
		return 0
	}
	return d.cfg.MaxDraft
}

func (d *MultiStrategyDrafter) Controller() *AdaptiveSpecController {
	if d == nil {
		return nil
	}
	return d.controller
}

func (d *MultiStrategyDrafter) SuffixDrafter() *OnlineSuffixDrafter {
	if d == nil {
		return nil
	}
	return d.suffix
}

func (d *MultiStrategyDrafter) Ingest(scope SuffixScope, tokens []int) {
	if d == nil || d.suffix == nil {
		return
	}
	d.suffix.Ingest(scope, tokens)
}

func (d *MultiStrategyDrafter) ActiveStrategy() SpeculativeStrategy {
	if d == nil {
		return SpecStrategyNone
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.activeStrategy
}

func (d *MultiStrategyDrafter) Telemetry() MultiStrategyTelemetry {
	if d == nil {
		return MultiStrategyTelemetry{ActiveStrategy: SpecStrategyNone}
	}
	d.mu.Lock()
	rounds := make(map[SpeculativeStrategy]int64, len(d.roundsByStrategy))
	for k, v := range d.roundsByStrategy {
		rounds[k] = v
	}
	t := MultiStrategyTelemetry{
		ActiveStrategy:   d.activeStrategy,
		LastEffectiveK:   d.lastEffectiveK,
		LastInflight:     d.lastInflight,
		LastSuffixScore:  d.lastSuffixScore,
		SuffixTokPerMS:   d.suffixTokPerMS,
		MTPTokPerMS:      d.mtpTokPerMS,
		RoundsByStrategy: rounds,
		StrategySwitches: d.strategySwitches,
	}
	d.mu.Unlock()
	if d.suffix != nil {
		t.SuffixBytesUsed = d.suffix.BytesUsed()
	}
	return t
}

func (d *MultiStrategyDrafter) RecordRound(strategy SpeculativeStrategy, proposed, accepted int, duration time.Duration) {
	if d == nil {
		return
	}
	if d.controller != nil && proposed > 0 {
		d.controller.RecordOutcome(proposed, accepted)
	}
	if duration <= 0 {
		return
	}
	ms := float64(duration) / float64(time.Millisecond)
	if ms <= 0 {
		return
	}
	rate := float64(accepted) / ms

	d.mu.Lock()
	defer d.mu.Unlock()
	alpha := d.cfg.RateEWMAAlpha
	switch strategy {
	case SpecStrategySuffix:
		if d.suffixSamples == 0 {
			d.suffixTokPerMS = rate
		} else {
			d.suffixTokPerMS = (1.0-alpha)*d.suffixTokPerMS + alpha*rate
		}
		d.suffixSamples++
	case SpecStrategyMTP:
		if d.mtpSamples == 0 {
			d.mtpTokPerMS = rate
		} else {
			d.mtpTokPerMS = (1.0-alpha)*d.mtpTokPerMS + alpha*rate
		}
		d.mtpSamples++
	}
}

func (d *MultiStrategyDrafter) currentInflight() int {
	if d.cfg.InflightFn != nil {
		if n := d.cfg.InflightFn(); n > 0 {
			return n
		}
	}
	return 1
}

func (d *MultiStrategyDrafter) selectStrategyLocked(effectiveK int, suffixPasses bool) SpeculativeStrategy {
	if effectiveK <= 0 {
		return SpecStrategyNone
	}
	mtpAvailable := d.neural != nil
	if suffixPasses && !mtpAvailable {
		return SpecStrategySuffix
	}
	if !suffixPasses && mtpAvailable {
		return SpecStrategyMTP
	}
	if !suffixPasses && !mtpAvailable {
		return SpecStrategyNone
	}

	if d.suffixSamples > 0 && d.mtpSamples > 0 {
		margin := 1.0 + d.cfg.SwitchHysteresisMargin
		if d.activeStrategy == SpecStrategyMTP {
			if d.suffixTokPerMS > d.mtpTokPerMS*margin {
				return SpecStrategySuffix
			}
			return SpecStrategyMTP
		}
		if d.mtpTokPerMS > d.suffixTokPerMS*margin {
			return SpecStrategyMTP
		}
		return SpecStrategySuffix
	}
	return SpecStrategySuffix
}

func (d *MultiStrategyDrafter) recordSelectionLocked(chosen SpeculativeStrategy, effectiveK, inflight int, suffixScore float64) {
	if d.hasActive && d.activeStrategy != chosen {
		d.strategySwitches++
	}
	d.hasActive = true
	d.activeStrategy = chosen
	d.lastEffectiveK = effectiveK
	d.lastInflight = inflight
	d.lastSuffixScore = suffixScore
	d.roundsByStrategy[chosen]++
}

func (d *MultiStrategyDrafter) Propose(ctx context.Context, committed []int, maxDraft int) (DraftProposal, error) {
	if err := ctx.Err(); err != nil {
		return DraftProposal{}, err
	}
	inflight := d.currentInflight()
	effectiveK := d.controller.RecommendedK(inflight)
	if maxDraft > 0 && effectiveK > maxDraft {
		effectiveK = maxDraft
	}
	if effectiveK > d.cfg.MaxDraft {
		effectiveK = d.cfg.MaxDraft
	}

	scope, ok := SuffixScopeFromContext(ctx)
	if !ok {
		scope = d.cfg.DefaultScope
	}

	var suffixRes SuffixProposalResult
	if effectiveK > 0 && d.suffix != nil {
		suffixRes = d.suffix.ProposeScoped(scope, committed, effectiveK)
	}
	suffixPasses := len(suffixRes.Tokens) > 0 && suffixRes.ExpectedScore > d.cfg.SuffixScoreThreshold

	d.mu.Lock()
	chosen := d.selectStrategyLocked(effectiveK, suffixPasses)
	d.mu.Unlock()

	if chosen == SpecStrategyMTP && d.neural != nil {
		prop, err := d.neural.Propose(ctx, committed, effectiveK)
		if err != nil {
			return DraftProposal{}, err
		}
		if len(prop.Tokens) > effectiveK {
			prop.Tokens = prop.Tokens[:effectiveK]
		}
		if len(prop.Tokens) == 0 {
			chosen = SpecStrategyNone
		} else {
			d.mu.Lock()
			d.recordSelectionLocked(chosen, effectiveK, inflight, suffixRes.ExpectedScore)
			d.mu.Unlock()
			if prop.Metadata == nil {
				prop.Metadata = make(map[string]any, 6)
			}
			prop.Metadata["proposer"] = "multi_strategy"
			prop.Metadata["strategy"] = string(chosen)
			prop.Metadata["neural_proposer"] = d.neural.Name()
			prop.Metadata["effective_k"] = effectiveK
			prop.Metadata["inflight"] = inflight
			prop.Metadata["suffix_score"] = suffixRes.ExpectedScore
			return prop, nil
		}
	}

	d.mu.Lock()
	d.recordSelectionLocked(chosen, effectiveK, inflight, suffixRes.ExpectedScore)
	d.mu.Unlock()

	meta := map[string]any{
		"proposer":     "multi_strategy",
		"strategy":     string(chosen),
		"effective_k":  effectiveK,
		"inflight":     inflight,
		"suffix_score": suffixRes.ExpectedScore,
	}
	if chosen == SpecStrategySuffix {
		meta["match_depth"] = suffixRes.MatchDepth
		meta["confidence"] = suffixRes.Confidence
		return NewLinearProposal(suffixRes.Tokens, meta), nil
	}
	return DraftProposal{Metadata: meta}, nil
}
