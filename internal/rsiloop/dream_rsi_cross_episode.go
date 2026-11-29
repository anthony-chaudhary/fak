package rsiloop

// EpisodeKnobState holds a fixed within-episode beta and cooldown counter.
type EpisodeKnobState struct {
	Beta             float64
	Locked           bool
	EpisodesSinceChg int
}

// LockForEpisode freezes beta for the duration of an episode.
func (s *EpisodeKnobState) LockForEpisode() {
	s.Locked = true
}

// ProposeBetaUpdate unlocks after an episode and applies a clamped update in
// [0.1, 0.2] only when both live trend and offline sweep agree and cooldown passed.
func (s *EpisodeKnobState) ProposeBetaUpdate(liveTrend, offlineDelta float64, minCooldown int) (float64, bool) {
	s.Locked = false
	if s.EpisodesSinceChg < minCooldown {
		s.EpisodesSinceChg++
		return s.Beta, false
	}
	if liveTrend == 0 || offlineDelta == 0 || (liveTrend > 0) != (offlineDelta > 0) {
		s.EpisodesSinceChg++
		return s.Beta, false
	}
	step := 0.15
	if liveTrend < 0 {
		step = -0.15
	}
	next := s.Beta + step
	if next < 0 {
		next = 0
	} else if next > 1 {
		next = 1
	}
	if next == s.Beta {
		return s.Beta, false
	}
	s.Beta = next
	s.EpisodesSinceChg = 0
	return s.Beta, true
}
