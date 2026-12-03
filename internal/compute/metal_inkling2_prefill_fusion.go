package compute

import "fmt"

// MetalInkling2SubmitBudgetMSPerTok caps W6 command-buffer submit overhead per token.
const MetalInkling2SubmitBudgetMSPerTok = 0.15

// MetalInkling2EpiloguePlan describes whether Metal prefill attention and
// norm-projection epilogues can be encoded into a single command buffer without
// an intermediate flush, reducing W6 command-buffer submit overhead.
type MetalInkling2EpiloguePlan struct {
	FuseAttentionNormProj bool
	EstimatedSubmitMS     float64
	WithinW6Budget        bool
	Reason                string
}

// PlanMetalInkling2PrefillEpilogue evaluates whether prefill attention and
// norm-projection epilogues should be fused into one Metal command buffer.
// When T > 0 and profileFlushes is false, fusing eliminates the intermediate
// submit boundary and keeps W6 submit overhead within <= 0.15 ms/tok.
func PlanMetalInkling2PrefillEpilogue(tokens int, profileFlushes bool, perSubmitOverheadMS float64) (MetalInkling2EpiloguePlan, error) {
	if tokens <= 0 {
		return MetalInkling2EpiloguePlan{}, fmt.Errorf("metal inkling2 prefill epilogue: tokens=%d must be positive", tokens)
	}
	if perSubmitOverheadMS < 0 {
		return MetalInkling2EpiloguePlan{}, fmt.Errorf("metal inkling2 prefill epilogue: negative submit overhead %v", perSubmitOverheadMS)
	}
	if profileFlushes {
		est := (3.0 * perSubmitOverheadMS) / float64(tokens)
		return MetalInkling2EpiloguePlan{
			FuseAttentionNormProj: false,
			EstimatedSubmitMS:     est,
			WithinW6Budget:        est <= MetalInkling2SubmitBudgetMSPerTok,
			Reason:                "FAK_INK2P_PROFILE=1 forces per-op flushes",
		}, nil
	}
	est := perSubmitOverheadMS / float64(tokens)
	return MetalInkling2EpiloguePlan{
		FuseAttentionNormProj: true,
		EstimatedSubmitMS:     est,
		WithinW6Budget:        est <= MetalInkling2SubmitBudgetMSPerTok,
		Reason:                "single command-buffer attention + norm-projection epilogue",
	}, nil
}
