package model

import "io"

// v41_hot_expert_residency.go: backward-compatible DS4.1 aliases for the model-agnostic
// hot-expert residency sizer in moe_hot_expert_residency.go.

const v41PrefillStagingSlots = moePrefillStagingSlots

// V41HotResidencyInput is everything the residency sizing needs.
type V41HotResidencyInput = MoEHotResidencyInput

// V41HotResidencyOutcome is the sizing result.
type V41HotResidencyOutcome = MoEHotResidencyOutcome

// ComputeV41HotResidency forwards to ComputeMoEHotResidency.
func ComputeV41HotResidency(in V41HotResidencyInput) (V41HotResidencyOutcome, error) {
	return ComputeMoEHotResidency(in)
}

func v41HeatShares(heat []V41HotExpert, hostLayers []int, numExperts int) map[[2]int]float64 {
	return moeHeatShares(heat, hostLayers, numExperts)
}

func logV41HotResidency(log io.Writer, out V41HotResidencyOutcome) {
	logMoEHotResidency(log, out)
}

func v41PrefillPanelOn() bool {
	return moePrefillPanelOn()
}
