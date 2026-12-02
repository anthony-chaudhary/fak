package compute

// v41_prefill_routed_seam.go -- the untagged, backend-neutral contract the model prefill path uses
// to drive the fused per-layer routed MoE (cuda/v41_prefill_routed.cuh). It carries no build tag so
// the model package compiles and is testable without CUDA. A backend opts in by implementing
// V41PrefillRoutedBackend; no backend does today (the CUDA adapter that uploads host activations and
// reads the output back is not wired), so the model seam declines with a counted reason.
//
// Handles are opaque to the model: Stage returns a handle for one layer's packed expert blob and
// Run consumes it. The blob contract is the one of V41PrefillRoutedLayer: len(groups.Experts)
// experts packed as gate [I,H], up [I,H], down [H,I] raw bytes in groups.Experts order.

// V41PrefillRoutedBackend is the optional fused routed-layer prefill operation set.
type V41PrefillRoutedBackend interface {
	// V41PrefillRoutedQualified admits the fused path for serving. It must be false unless the
	// operator opted in (FAK_V41_PREFILL_EXPERT_PANEL=1) and the backend qualified the kernels.
	V41PrefillRoutedQualified() bool
	// V41PrefillRoutedStage issues the async staging of one layer's packed blob and returns its handle.
	V41PrefillRoutedStage(blob []byte) (any, error)
	// V41PrefillRoutedRelease frees the staging slot named by handle. A nil handle is a no-op.
	V41PrefillRoutedRelease(handle any) error
	// V41PrefillRoutedRun contracts one ubatch of tokens through the staged layer. x is the normalized
	// hidden rows [T*H] row-major f32; the result is the weighted routed sum [T*H] row-major f32. It
	// returns ErrV41PrefillFP16Fallback when the fp16 range guard trips, so the caller runs the
	// per-projection arm for that layer.
	V41PrefillRoutedRun(handle any, dt Dtype, H, I, T, E int, x []float32, groups V41RoutedGroups, limit float32) ([]float32, error)
}
