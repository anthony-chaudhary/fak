package model

import "math"

const defaultSelfSpecWarmupDrafts = 32

type SelfSpecGovernor struct {
	MaxDraftDepth int

	WarmupDrafts int

	BasePageInsPerToken float64
}

func (g SelfSpecGovernor) warmupFloor() int {
	if g.WarmupDrafts > 0 {
		return g.WarmupDrafts
	}
	return defaultSelfSpecWarmupDrafts
}

func (g SelfSpecGovernor) DraftDepth(acceptRate, pageInsPerDraft float64, observedDrafts int) int {
	n := g.MaxDraftDepth
	if n <= 0 {
		return 0 // disabled / default-off: never speculate
	}
	if observedDrafts < g.warmupFloor() {
		return n // warmup: invest at the configured depth until the sample is trustworthy
	}
	if g.speculationPaysOff(acceptRate, pageInsPerDraft, n) {
		return n
	}
	return 0 // auto-off: the page-in tax is no longer repaid
}

func (g SelfSpecGovernor) speculationPaysOff(acceptRate, pageInsPerDraft float64, n int) bool {
	base := g.BasePageInsPerToken
	if base <= 0 {
		return true // cost model unarmed: never spuriously auto-off
	}
	if pageInsPerDraft <= 0 {
		return acceptRate > 0
	}
	tax := float64(n) * pageInsPerDraft
	saving := base * (expectedTokensPerCycle(acceptRate, n) - 1)
	return tax < saving
}

func expectedTokensPerCycle(acceptRate float64, n int) float64 {
	a := clamp01(acceptRate)
	if n <= 0 {
		return 1 // no drafts: only the guaranteed token
	}
	if a >= 1 {
		return float64(n + 1)
	}
	return (1 - math.Pow(a, float64(n+1))) / (1 - a)
}
