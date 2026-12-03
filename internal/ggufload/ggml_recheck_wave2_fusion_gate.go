package ggufload

// DecodeFusionDecision describes whether fusing a unary epilogue onto a mat-vec
// is permitted by the decode overlap policy.
type DecodeFusionDecision struct {
	AllowFuse bool
	Reason    string
}

// ShouldFuseDecodeUnaryEpilogue refuses fusing a standalone unary epilogue onto
// a mat-vec when independent mat-vec work is available to overlap with it.
func ShouldFuseDecodeUnaryEpilogue(hasIndependentMatVecOverlap, isCriticalPathMatVec bool) DecodeFusionDecision {
	if hasIndependentMatVecOverlap && isCriticalPathMatVec {
		return DecodeFusionDecision{
			AllowFuse: false,
			Reason:    "preserve cross-kernel overlap; avoid placing unary epilogue on mat-vec critical path",
		}
	}
	return DecodeFusionDecision{
		AllowFuse: true,
		Reason:    "no cross-kernel overlap lost",
	}
}

// DefaultWave2MoEFusionAndMVEnabled enables the wave-2 fusion gate and
// small-batch MV crossover policy by default for MoE token dispatch.
var DefaultWave2MoEFusionAndMVEnabled = true

// Wave2MoEDispatchPlan captures the default-on small-batch MoE kernel and
// epilogue fusion selection.
type Wave2MoEDispatchPlan struct {
	Kernel              Q4KMatDispatchKind
	FuseUnaryEpilogue   bool
	FusionReason        string
	DefaultPolicyActive bool
}

// SelectWave2MoEDispatch applies the default-enabled wave-2 MV crossover and
// decode fusion gate for small-batch MoE tokens.
func SelectWave2MoEDispatch(batchTokens int, hasIndependentMatVecOverlap, isCriticalPathMatVec bool) Wave2MoEDispatchPlan {
	kernel := SelectQ4KMatDispatch(batchTokens)
	if !DefaultWave2MoEFusionAndMVEnabled {
		return Wave2MoEDispatchPlan{
			Kernel:              Q4KDispatchMatMul,
			FuseUnaryEpilogue:   false,
			FusionReason:        "wave2 fusion and mv crossover disabled",
			DefaultPolicyActive: false,
		}
	}
	fusion := ShouldFuseDecodeUnaryEpilogue(hasIndependentMatVecOverlap, isCriticalPathMatVec)
	return Wave2MoEDispatchPlan{
		Kernel:              kernel,
		FuseUnaryEpilogue:   fusion.AllowFuse,
		FusionReason:        fusion.Reason,
		DefaultPolicyActive: true,
	}
}
