package model

// v41_prefill_routed_hook.go -- the multi-row prefill call site of the fused routed MoE driver
// (v41_prefill_routed_fused.go). v41LayerRoutedContractionPacked offers a cold, multi-row, host-residual
// layer here before the grouped or token-major contraction. Every decline is counted by reason and
// falls through to the historical contraction, so with FAK_V41_PREFILL_EXPERT_PANEL unset this file
// performs no work at all: the opt-in is checked before any counting or source lookup.
//
// Inputs the fused call needs beyond the backend: a raw quantized expert blob per layer. The model keeps
// dequantized f32 expert weights, not raw GGUF bytes, so the blob comes from a V41PrefillRoutedSource
// installed on the forward state. No production installer exists yet; a layer with no source is counted
// under v41PrefillReasonNoBlobSource and runs the historical path.

import (
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41PrefillReasonNoBlobSource counts a layer declined because no raw expert blob source is installed
// (or the source returned no bytes).
const v41PrefillReasonNoBlobSource = "no_raw_blob"

// v41PrefillRoutedSource supplies the raw quantized expert blob one layer's fused call stages. Dtype is
// the quantized dtype of every routed projection. Blob returns the layer's experts packed as gate [I,H],
// up [I,H], down [H,I] raw bytes, in the given expert order (ascending id, as groups.Experts is).
type v41PrefillRoutedSource struct {
	Dtype compute.Dtype
	Blob  func(layer int, experts []int) ([]byte, error)
}

// v41PrefillRoutedFused offers one cold multi-row layer to the fused driver. handled=false with a nil
// error means the caller must run its historical contraction for this layer; the refusal is counted.
// The returned rows are the weighted routed sums the historical contraction would return, so the shared
// expert add and the mHC post-mix consume them unchanged.
func (m *Model) v41PrefillRoutedFused(in v41LayerMoEInput, st *v41ForwardState, ffnInputs [][]float32, perTokenPicks [][]routePick) ([][]float32, bool, error) {
	if !v41PrefillRoutedOptedIn() || st == nil {
		return nil, false, nil
	}
	if st.prefillRouted == nil {
		st.prefillRouted = &v41PrefillRoutedStats{}
	}
	stats := st.prefillRouted
	src := st.prefillRoutedSource
	if src == nil || src.Blob == nil {
		stats.fallback(v41PrefillReasonNoBlobSource)
		return nil, false, nil
	}
	var backend compute.Backend
	if st.callbackOwner != nil {
		backend = st.callbackOwner.Backend
	}
	ops, reason := v41PrefillRoutedAdmit(backend, len(ffnInputs), src.Dtype)
	if reason != "" {
		stats.fallback(reason)
		return nil, false, nil
	}
	cfg := m.Cfg
	groups, err := v41PrefillRoutedGroups(perTokenPicks, cfg.NumExperts)
	if err != nil {
		stats.fallback(v41PrefillReasonBadRoutes)
		return nil, false, nil
	}
	blob, err := src.Blob(in.l, groups.Experts)
	if err != nil {
		return nil, false, fmt.Errorf("v41 prefill routed blob layer %d: %w", in.l, err)
	}
	if len(blob) == 0 {
		stats.fallback(v41PrefillReasonNoBlobSource)
		return nil, false, nil
	}
	pipe := newV41PrefillRoutedPipeline(ops, stats, v41PrefillUbatch())
	return pipe.compute(v41PrefillRoutedLayerPlan{
		Layer:  in.l,
		Dtype:  src.Dtype,
		H:      in.H,
		I:      cfg.MoEIntermediateSize,
		E:      cfg.NumExperts,
		Limit:  float32(cfg.SwigluLimit),
		Groups: groups,
		Blob:   blob,
		X:      ffnInputs,
	})
}
