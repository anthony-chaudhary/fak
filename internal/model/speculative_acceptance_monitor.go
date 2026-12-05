package model

func (e *SpeculativeEngine) RecordVerificationOutcome(generated, accepted, rollback int, bonusEmitted bool) {
	if e == nil {
		return
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	e.stats.DraftTokensGenerated += generated
	e.stats.DraftTokensAccepted += accepted
	if bonusEmitted {
		e.stats.BonusTokensEmitted++
	}
	e.stats.VerificationRounds++
	e.stats.RollbackTokensCount += rollback
	if e.stats.VerificationRounds > 0 {
		e.stats.MeanAcceptanceRate = float64(e.stats.DraftTokensAccepted) / float64(e.stats.VerificationRounds)
	}
	e.recordRollingAcceptanceLocked(generated, accepted)
}

func (e *SpeculativeEngine) recordRollingAcceptanceLocked(generated, accepted int) {
	if generated <= 0 {
		return
	}
	if accepted < 0 {
		accepted = 0
	}
	if accepted > generated {
		accepted = generated
	}
	e.ensureWindowLocked()
	for i := 0; i < generated; i++ {
		outcome := i < accepted
		if len(e.windowOutcomes) < e.cfg.AcceptanceWindow {
			e.windowOutcomes = append(e.windowOutcomes, outcome)
			continue
		}
		e.windowOutcomes[e.windowHead] = outcome
		e.windowHead = (e.windowHead + 1) % e.cfg.AcceptanceWindow
	}
	e.evaluateFallbackLocked()
}

func (e *SpeculativeEngine) ensureWindowLocked() {
	if e.cfg.AcceptanceWindow <= 0 {
		e.cfg.AcceptanceWindow = 32
	}
	if cap(e.windowOutcomes) < e.cfg.AcceptanceWindow {
		grown := make([]bool, len(e.windowOutcomes), e.cfg.AcceptanceWindow)
		copy(grown, e.windowOutcomes)
		e.windowOutcomes = grown
	}
	if len(e.windowOutcomes) > e.cfg.AcceptanceWindow {
		e.windowOutcomes = e.windowOutcomes[len(e.windowOutcomes)-e.cfg.AcceptanceWindow:]
		e.windowHead = 0
	}
	if len(e.windowOutcomes) > 0 && e.windowHead >= len(e.windowOutcomes) {
		e.windowHead = 0
	}
}

func (e *SpeculativeEngine) evaluateFallbackLocked() {
	if !e.cfg.FallbackToSerial || e.cfg.MinAcceptanceRate <= 0 {
		return
	}
	if e.inFallback {
		return
	}
	if len(e.windowOutcomes) < e.cfg.AcceptanceWindow {
		return
	}
	accepted := 0
	for _, ok := range e.windowOutcomes {
		if ok {
			accepted++
		}
	}
	rate := float64(accepted) / float64(len(e.windowOutcomes))
	if rate < e.cfg.MinAcceptanceRate {
		e.inFallback = true
		e.tripwireTripped = true
		e.fallbackReason = "rolling acceptance rate below floor"
	}
}

func (e *SpeculativeEngine) ResetAcceptanceMonitor() {
	if e == nil {
		return
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	e.windowOutcomes = e.windowOutcomes[:0]
	e.windowHead = 0
	e.inFallback = false
	e.fallbackReason = ""
	e.tripwireTripped = false
}
