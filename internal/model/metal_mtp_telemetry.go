package model

import (
	"fmt"
	"math"
	"time"
)

// InFallback reports whether the coordinator is currently operating in serial decode fallback mode.
func (c *MetalMTPCoordinator) InFallback() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.governor != nil && c.governor.CurrentDepth() == 0 {
		return true
	}
	return c.inFallback
}

// ResetFallback resets the fallback state back to speculative decoding.
func (c *MetalMTPCoordinator) ResetFallback() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.inFallback = false
	c.fallbackReason = ""
	c.windowOutcomes = c.windowOutcomes[:0]
	c.windowHead = 0
	if c.governor != nil {
		c.governor.Reset()
	}
}

// CheckSamplingTripwire validates sampling parameters against the greedy temperature-zero tripwire.
func (c *MetalMTPCoordinator) CheckSamplingTripwire(temperature float64, repeatPenalty float64) error {
	c.mu.Lock()
	defer c.mu.Unlock()

	if !c.cfg.EnforceGreedyTripwire {
		return nil
	}
	if temperature > 1e-6 || (repeatPenalty > 0 && math.Abs(repeatPenalty-1.0) > 1e-6) {
		c.tripwireTripped = true
		c.tripwireReason = fmt.Sprintf("greedy temperature-zero tripwire triggered: temperature=%.3f, repeat_penalty=%.3f", temperature, repeatPenalty)
		return ErrMetalMTPTripwireDiverged
	}
	return nil
}

// recordAcceptanceLocked updates the rolling tested-position window and lifetime
// metrics under lock. Verification stops at the first rejection; later proposed
// positions have no observed outcome and must not bias the fallback statistic.
// The lifetime proposal and rollback counters still include the full draft.
func (c *MetalMTPCoordinator) recordAcceptanceLocked(proposed, accepted int) {
	c.recordObservedAcceptanceLocked(proposed, accepted, accepted, accepted < proposed)
}

// recordObservedAcceptanceLocked separates admitted lifetime accounting from
// verification outcomes. Admission limits and tree exhaustion are not rejection.
func (c *MetalMTPCoordinator) recordObservedAcceptanceLocked(proposed, accepted, verifiedAccepted int, rejected bool) {
	c.totalProposed += proposed
	c.totalAccepted += accepted
	if accepted < proposed {
		c.totalRollbacks += (proposed - accepted)
	}

	observed := verifiedAccepted
	if rejected {
		observed++
	}
	for i := 0; i < observed; i++ {
		isAcc := i < verifiedAccepted
		if len(c.windowOutcomes) < c.cfg.WindowSize {
			c.windowOutcomes = append(c.windowOutcomes, isAcc)
		} else {
			c.windowOutcomes[c.windowHead] = isAcc
			c.windowHead = (c.windowHead + 1) % c.cfg.WindowSize
		}
	}

	// Smoothly fall back to serial autoregressive decode if rolling acceptance < 50%
	// (only active when adaptive governor is not managing dynamic depth and target-only escape)
	if c.governor == nil && c.cfg.FallbackToSerial && len(c.windowOutcomes) >= 8 {
		rate := c.windowRateLocked()
		if rate < c.cfg.MinAcceptanceRate {
			c.inFallback = true
			c.fallbackReason = fmt.Sprintf("rolling acceptance rate %.1f%% dropped below %.1f%% threshold across %d tokens",
				rate*100, c.cfg.MinAcceptanceRate*100, len(c.windowOutcomes))
		}
	}
}

func (c *MetalMTPCoordinator) observeSpeculativeRoundLocked(start time.Time, proposed, accepted int) error {
	return c.observeObservedSpeculativeRoundLocked(start, proposed, accepted, accepted, accepted < proposed)
}

func (c *MetalMTPCoordinator) observeObservedSpeculativeRoundLocked(start time.Time, proposed, accepted, verifiedAccepted int, rejected bool) error {
	c.recordObservedAcceptanceLocked(proposed, accepted, verifiedAccepted, rejected)
	if c.governor == nil {
		return nil
	}
	obs := Qwen38AdaptiveStepObservation{
		ProposedTokens: proposed,
		AcceptedTokens: accepted,
		StepLatency:    time.Since(start),
		TargetLatency:  c.targetLatency,
	}
	if c.stepCostFn != nil {
		obs = c.stepCostFn(proposed, accepted, obs)
	}
	_, _, err := c.governor.ObserveStep(obs)
	return err
}

func (c *MetalMTPCoordinator) windowRateLocked() float64 {
	if len(c.windowOutcomes) == 0 {
		return 1.0
	}
	acc := 0
	for _, ok := range c.windowOutcomes {
		if ok {
			acc++
		}
	}
	return float64(acc) / float64(len(c.windowOutcomes))
}

// Stats returns a snapshot of runtime metrics.
func (c *MetalMTPCoordinator) Stats() MetalMTPAcceptanceStats {
	c.mu.Lock()
	defer c.mu.Unlock()

	var winAcc int
	for _, ok := range c.windowOutcomes {
		if ok {
			winAcc++
		}
	}

	rollingRate := 1.0
	if len(c.windowOutcomes) > 0 {
		rollingRate = float64(winAcc) / float64(len(c.windowOutcomes))
	}

	lifetimeRate := 1.0
	if c.totalProposed > 0 {
		lifetimeRate = float64(c.totalAccepted) / float64(c.totalProposed)
	}

	var committedPages, freedPages int
	if c.draftState != nil {
		committedPages = c.draftState.CommittedPages
		freedPages = c.draftState.FreedPages
	}

	stats := MetalMTPAcceptanceStats{
		TotalProposed:   c.totalProposed,
		TotalAccepted:   c.totalAccepted,
		TotalRollbacks:  c.totalRollbacks,
		WindowProposed:  len(c.windowOutcomes),
		WindowAccepted:  winAcc,
		RollingRate:     rollingRate,
		LifetimeRate:    lifetimeRate,
		InFallback:      c.inFallback,
		FallbackReason:  c.fallbackReason,
		TripwireTripped: c.tripwireTripped,
		TripwireReason:  c.tripwireReason,
		CommittedPages:  committedPages,
		FreedPages:      freedPages,
		TotalGenerated:  c.totalGenerated,
	}

	if c.governor != nil {
		stats.ActiveDraftDepth = c.governor.CurrentDepth()
		stats.DowngradeReason = c.governor.DowngradeReason()
		receipt := c.governor.Receipt()
		stats.AdaptiveReceipt = &receipt
		if c.governor.CurrentDepth() == 0 {
			stats.InFallback = true
			if stats.FallbackReason == "" {
				stats.FallbackReason = string(c.governor.DowngradeReason())
			}
		}
	} else {
		stats.ActiveDraftDepth = c.cfg.DraftDepth
		if c.inFallback {
			stats.DowngradeReason = Qwen38MTPNetLatencyRegressed
		} else {
			stats.DowngradeReason = Qwen38MTPEligible
		}
	}

	return stats
}

// LastTargetVerificationReceipt returns the most recent speculative target
// verification receipt. The bool is false when the latest round did not run a
// target verification transaction (for example, target-only fallback).
func (c *MetalMTPCoordinator) LastTargetVerificationReceipt() (MetalMTPTargetVerificationReceipt, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()

	if !c.hasTargetVerification {
		return MetalMTPTargetVerificationReceipt{}, false
	}
	receipt := c.lastTargetVerification
	if receipt.Shape != nil {
		shape := *receipt.Shape
		receipt.Shape = &shape
	}
	if receipt.Panel != nil {
		panel := *receipt.Panel
		panel.GDNCheckpointLayers = append([]int(nil), receipt.Panel.GDNCheckpointLayers...)
		panel.GDNCheckpointLineageSHA256 = append([]string(nil), receipt.Panel.GDNCheckpointLineageSHA256...)
		receipt.Panel = &panel
	}
	return receipt, true
}

func (c *MetalMTPCoordinator) recordTargetVerificationLocked(tx *qwen35MTPTargetTransaction) {
	if tx == nil {
		return
	}
	c.lastTargetVerification = MetalMTPTargetVerificationReceipt{TargetVerificationReceipt: tx.VerificationReceipt()}
	if tx.panelReceipt != nil {
		panel := *tx.panelReceipt
		panel.GDNCheckpointLayers = append([]int(nil), tx.panelReceipt.GDNCheckpointLayers...)
		panel.GDNCheckpointLineageSHA256 = append([]string(nil), tx.panelReceipt.GDNCheckpointLineageSHA256...)
		c.lastTargetVerification.Panel = &panel
	}
	c.hasTargetVerification = true
}
