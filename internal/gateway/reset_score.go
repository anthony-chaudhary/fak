package gateway

type ResetReason string

const (
	// ResetReasonHealthy: the cached prefix is still landing -- keep cutting, do not reset.
	ResetReasonHealthy     ResetReason = "healthy_cache"
	ResetReasonStalePrefix ResetReason = "stale_prefix"
	ResetReasonDecay       ResetReason = "cache_decay"
	ResetReasonCooldown    ResetReason = "cooldown"
	ResetReasonUnknown     ResetReason = "unknown_provider"
)

const (
	DefaultMinObservedTurns   = 4
	DefaultHealthyReadRatio   = 0.30
	DefaultStaleReadRatio     = 0.05
	DefaultResetCooldownTurns = 8
)

type CacheHealthState struct {
	// ObservedTurns is how many compaction-eligible turns have been seen for this session.
	ObservedTurns     int
	RecentReadRatio   float64
	HasProviderSignal bool
	ProviderIdleHint  bool
	TurnsSinceReset   int
}

type ResetDecision struct {
	ShouldReset bool
	Score       float64
	// Reason is why, from the closed ResetReason vocabulary.
	Reason ResetReason
}

type ResetPolicy struct {
	MinObservedTurns int
	HealthyReadRatio float64
	StaleReadRatio   float64
	CooldownTurns    int
}

// DefaultResetPolicy returns the conservative, cut-by-default knobs.
func DefaultResetPolicy() ResetPolicy {
	return ResetPolicy{
		MinObservedTurns: DefaultMinObservedTurns,
		HealthyReadRatio: DefaultHealthyReadRatio,
		StaleReadRatio:   DefaultStaleReadRatio,
		CooldownTurns:    DefaultResetCooldownTurns,
	}
}

func (p ResetPolicy) ResetScore(s CacheHealthState) ResetDecision {
	// Rung 1: not enough signal -> unknown, cut-by-default.
	if !s.HasProviderSignal || s.ObservedTurns < p.MinObservedTurns {
		return ResetDecision{ShouldReset: false, Score: 0, Reason: ResetReasonUnknown}
	}

	// Rung 2: the prefix is still landing -> keep cutting.
	if s.RecentReadRatio >= p.HealthyReadRatio {
		return ResetDecision{ShouldReset: false, Score: 0, Reason: ResetReasonHealthy}
	}

	// The prefix is degraded. Decide HOW degraded (hard crater vs soft decay) and SCORE it.
	stale := s.RecentReadRatio <= p.StaleReadRatio || s.ProviderIdleHint
	reason := ResetReasonDecay
	if stale {
		reason = ResetReasonStalePrefix
	}
	score := stalenessScore(s.RecentReadRatio, p, s.ProviderIdleHint)

	if s.TurnsSinceReset < p.CooldownTurns {
		return ResetDecision{ShouldReset: false, Score: score, Reason: ResetReasonCooldown}
	}

	return ResetDecision{ShouldReset: true, Score: score, Reason: reason}
}

func stalenessScore(readRatio float64, p ResetPolicy, idleHint bool) float64 {
	var score float64
	switch {
	case readRatio <= p.StaleReadRatio:
		score = 1
	case readRatio >= p.HealthyReadRatio:
		score = 0
	default:
		span := p.HealthyReadRatio - p.StaleReadRatio
		if span <= 0 {
			score = 1 // degenerate config: any sub-healthy ratio is full pressure
		} else {
			score = (p.HealthyReadRatio - readRatio) / span
		}
	}
	if idleHint && score < 0.5 {
		score = 0.5
	}
	return score
}
