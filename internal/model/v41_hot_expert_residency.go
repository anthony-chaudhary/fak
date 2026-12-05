package model

// v41_hot_expert_residency.go: backward-compatible DS4.1 aliases for the model-agnostic
// hot-expert residency sizer in moe_hot_expert_residency.go.

// V41HotResidencyInput is everything the residency sizing needs.
type V41HotResidencyInput = MoEHotResidencyInput

// V41HotResidencyOutcome is the sizing result.
type V41HotResidencyOutcome = MoEHotResidencyOutcome

// ComputeV41HotResidency forwards to ComputeMoEHotResidency.
func ComputeV41HotResidency(in V41HotResidencyInput) (V41HotResidencyOutcome, error) {
	return ComputeMoEHotResidency(in)
}
