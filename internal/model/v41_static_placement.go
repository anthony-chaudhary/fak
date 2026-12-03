package model

import "io"

// v41_static_placement.go: backward-compatible DS4.1 aliases for the model-agnostic
// static hybrid placement planner in moe_static_placement.go.

// V41StaticPlacementEnvVar gates the static placement mode (legacy alias for MoEStaticPlacementEnvVar).
const V41StaticPlacementEnvVar = MoEStaticPlacementLegacyEnvVar

// ErrV41StaticPlacement marks every refusal from the static placement planner.
var ErrV41StaticPlacement = ErrMoEStaticPlacement

// V41StaticPlacementEnabled reports whether static placement is enabled.
func V41StaticPlacementEnabled() bool {
	return MoEStaticPlacementEnabled()
}

// V41StaticLayerBytes is the measured routed-expert byte total of one MoE layer.
type V41StaticLayerBytes = MoEStaticLayerBytes

// V41StaticPlacementInput is everything the planner needs, all in bytes.
type V41StaticPlacementInput = MoEStaticPlacementInput

// V41StaticPlacementOutcome is the planner output. Layer slices are ascending.
type V41StaticPlacementOutcome = MoEStaticPlacementOutcome

// PlanV41StaticPlacement forwards to PlanMoEStaticPlacement.
func PlanV41StaticPlacement(in V41StaticPlacementInput) (V41StaticPlacementOutcome, error) {
	return PlanMoEStaticPlacement(in)
}

// V41HotExpert is one (layer, expert) routing-frequency record.
type V41HotExpert = MoEHotExpert

// ParseV41HotExperts forwards to ParseMoEHotExperts.
func ParseV41HotExperts(r io.Reader) ([]V41HotExpert, error) {
	return ParseMoEHotExperts(r)
}

// PlanV41HotExperts forwards to PlanMoEHotExperts.
func PlanV41HotExperts(hot []V41HotExpert, hostLayers []int, perExpertBytes map[int]int64, leftoverBytes int64) []V41HotExpert {
	return PlanMoEHotExperts(hot, hostLayers, perExpertBytes, leftoverBytes)
}
