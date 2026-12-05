package radixkv

// TurnBlockCount records loader-derived block counts for a single turn in a named phase.
// It uses block counts directly without tracking runtime hash IDs.
type TurnBlockCount struct {
	Phase        string
	TotalBlocks  int
	CachedBlocks int
}

// PrefixCacheSummary aggregates phase-scoped theoretical prefix-cache hit accounting.
type PrefixCacheSummary struct {
	Phase        string
	Turns        int
	TotalBlocks  int64
	HitBlocks    int64
	MissBlocks   int64
	HitRate      float64
	ClampedTurns int
}

// PrefixCacheAccountant tracks theoretical prefix-cache hit/miss block counts per phase.
type PrefixCacheAccountant struct {
	phases map[string]*PrefixCacheSummary
}

// NewPrefixCacheAccountant creates an empty phase-scoped prefix-cache accountant.
func NewPrefixCacheAccountant() *PrefixCacheAccountant {
	return &PrefixCacheAccountant{
		phases: make(map[string]*PrefixCacheSummary),
	}
}

// Record adds a turn's block counts to its phase bucket, clamping CachedBlocks to [0, TotalBlocks].
func (a *PrefixCacheAccountant) Record(turn TurnBlockCount) {
	phase := turn.Phase
	if phase == "" {
		phase = "default"
	}
	s, ok := a.phases[phase]
	if !ok {
		s = &PrefixCacheSummary{Phase: phase}
		a.phases[phase] = s
	}

	total := turn.TotalBlocks
	if total < 0 {
		total = 0
	}
	cached := turn.CachedBlocks
	clamped := false
	if cached < 0 {
		cached = 0
		clamped = true
	} else if cached > total {
		cached = total
		clamped = true
	}

	s.Turns++
	if clamped {
		s.ClampedTurns++
	}
	s.TotalBlocks += int64(total)
	s.HitBlocks += int64(cached)
	s.MissBlocks += int64(total - cached)
	if s.TotalBlocks > 0 {
		s.HitRate = float64(s.HitBlocks) / float64(s.TotalBlocks)
	} else {
		s.HitRate = 0
	}
}

// PhaseSummary returns a copy of the summary for the given phase.
func (a *PrefixCacheAccountant) PhaseSummary(phase string) (PrefixCacheSummary, bool) {
	if phase == "" {
		phase = "default"
	}
	s, ok := a.phases[phase]
	if !ok {
		return PrefixCacheSummary{}, false
	}
	return *s, true
}

// AllPhases returns a snapshot of all phase summaries.
func (a *PrefixCacheAccountant) AllPhases() map[string]PrefixCacheSummary {
	out := make(map[string]PrefixCacheSummary, len(a.phases))
	for k, v := range a.phases {
		out[k] = *v
	}
	return out
}
