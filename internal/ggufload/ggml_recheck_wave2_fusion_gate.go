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
