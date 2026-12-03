package model

import "github.com/anthony-chaudhary/fak/internal/polymodel"

// DraftDepthWithConfidence composes the existing scalar/economic governor with
// the optional calibrated per-position controller. The scalar decision is made
// first and remains authoritative whenever the confidence gate is disabled or
// cannot prove calibration, preserving the pre-existing decode path.
func (g *SelfSpecGovernor) DraftDepthWithConfidence(
	acceptRate float64,
	pageInsPerDraft float64,
	observedDrafts int,
	gate polymodel.SpecDepthConfidenceGate,
	predicted []float64,
	profile []polymodel.AcceptancePosition,
	calibrationErrorBound float64,
	maxVerifyBudget int,
) polymodel.SpecDepthConfidenceDecision {
	fallbackDepth := g.DraftDepth(acceptRate, pageInsPerDraft, observedDrafts)
	return gate.DraftDepth(predicted, profile, calibrationErrorBound, maxVerifyBudget, fallbackDepth)
}

// DraftDepthWithRuntimeCurve composes DraftDepthWithConfidence with an optional
// runtime-corrected decode performance curve. When curve is nil or cannot cover
// the batch, the confidence/scalar decision is returned unchanged.
func (g *SelfSpecGovernor) DraftDepthWithRuntimeCurve(
	acceptRate float64,
	pageInsPerDraft float64,
	observedDrafts int,
	gate polymodel.SpecDepthConfidenceGate,
	predicted []float64,
	profile []polymodel.AcceptancePosition,
	calibrationErrorBound float64,
	maxVerifyBudget int,
	numSeqs int,
	curve *polymodel.SpecDepthRuntimeCurve,
) polymodel.SpecDepthConfidenceDecision {
	decision := g.DraftDepthWithConfidence(
		acceptRate, pageInsPerDraft, observedDrafts,
		gate, predicted, profile, calibrationErrorBound, maxVerifyBudget,
	)
	if curve == nil || decision.DraftDepth <= 0 || numSeqs <= 0 {
		return decision
	}
	selected := curve.SelectDraftDepth(numSeqs, decision.DraftDepth, predicted)
	if selected < decision.DraftDepth {
		decision.DraftDepth = selected
		decision.Reason = "runtime-corrected speculative curve"
	}
	return decision
}
