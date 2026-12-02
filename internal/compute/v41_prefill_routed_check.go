package compute

import (
	"errors"
	"fmt"
	"math"
)

// v41_prefill_routed_check.go -- pure-Go refusals for the fused device routed MoE of one DS4.1 prefill
// layer (cuda/v41_prefill_routed.cuh). The CUDA seam calls these before any device work, so every
// refusal is testable on CPU. This file carries no build tag.

// V41PrefillFP16Bound is the magnitude above which an fp16 operand of the routed layer (the gathered
// rows, or the SwiGLU activations) is out of range. The device flags any |v| > V41PrefillFP16Bound
// (and NaN), and the layer falls back to the per-projection f32 arm.
const V41PrefillFP16Bound = 60000

// ErrV41PrefillFP16Fallback reports that the fp16 range guard tripped for a layer. The routed output
// of that layer must not be used; the caller runs the per-projection f32 GEMV arm for the layer.
var ErrV41PrefillFP16Fallback = errors.New("compute: v41 prefill routed layer fp16 range guard tripped; run the per-projection f32 arm")

// ErrV41PrefillCapacity reports that the fused routed path cannot serve a layer for capacity reasons: the
// staging ring is full or unreserved, the blob does not fit a slot, or the window exceeds the prepared
// tokens. It is not a fault in the layer. The model driver counts it as a fallback and runs the
// historical contraction for that layer. Backends wrap it with %w so callers can test errors.Is.
var ErrV41PrefillCapacity = errors.New("compute: v41 prefill routed capacity refused; run the historical contraction")

// V41RoutedGeometry is the device-side shape of one routed layer call. XLen, RowsLen and WeightsLen are
// the element counts of the device tensors x, rowsF and weightsF; BlobBytes is the staged blob size and
// ExpertStride the bytes per used expert (2*gate + down).
type V41RoutedGeometry struct {
	T, H, I, E   int
	XLen         int
	RowsLen      int
	WeightsLen   int
	BlobBytes    int
	ExpertStride int
}

// V41CheckRoutedGroups refuses a grouped routing list that the device kernels cannot consume safely:
// empty or mismatched arrays, offsets that are not monotone from 0 to P, groups larger than T, experts
// that are not strictly ascending or not below E, row ids that are not integers in [0,T), rows that are
// not strictly ascending inside a group (a duplicate would put one token twice in a group), and
// non-finite route weights.
func V41CheckRoutedGroups(g V41RoutedGroups, T, E int) error {
	if T <= 0 || E <= 0 {
		return fmt.Errorf("compute: v41 routed groups: refused bounds T=%d E=%d", T, E)
	}
	U := len(g.Experts)
	P := len(g.Rows)
	if U == 0 || P == 0 {
		return fmt.Errorf("compute: v41 routed groups: empty U=%d P=%d", U, P)
	}
	if len(g.GroupOff) != U+1 || len(g.Weights) != P {
		return fmt.Errorf("compute: v41 routed groups: mismatched lengths off=%d experts=%d rows=%d weights=%d",
			len(g.GroupOff), U, P, len(g.Weights))
	}
	if g.GroupOff[0] != 0 || int(g.GroupOff[U]) != P {
		return fmt.Errorf("compute: v41 routed groups: offsets [%d..%d] do not span P=%d", g.GroupOff[0], g.GroupOff[U], P)
	}
	// Every offset is checked before any row is indexed: an interior offset above P (for example
	// [0,5,2,2] with P=2) would otherwise index past Rows.
	for u := 0; u < U; u++ {
		if g.GroupOff[u] < 0 || int(g.GroupOff[u]) > P || g.GroupOff[u+1] < g.GroupOff[u] {
			return fmt.Errorf("compute: v41 routed groups: offsets not monotone within [0,P=%d] at group %d (%d..%d)", P, u, g.GroupOff[u], g.GroupOff[u+1])
		}
	}
	prevExpert := -1
	for u := 0; u < U; u++ {
		e := g.Experts[u]
		if e <= prevExpert || e >= E {
			return fmt.Errorf("compute: v41 routed groups: expert %d at slot %d not strictly ascending below E=%d", e, u, E)
		}
		prevExpert = e
		lo, hi := int(g.GroupOff[u]), int(g.GroupOff[u+1])
		if hi-lo > T {
			return fmt.Errorf("compute: v41 routed groups: group %d has %d rows > T=%d", u, hi-lo, T)
		}
		prevRow := -1
		for i := lo; i < hi; i++ {
			r := g.Rows[i]
			ri := int(r)
			if float32(ri) != r || ri < 0 || ri >= T {
				return fmt.Errorf("compute: v41 routed groups: row %v at pair %d outside [0,%d)", r, i, T)
			}
			if ri <= prevRow {
				return fmt.Errorf("compute: v41 routed groups: row %d not strictly ascending in group %d", ri, u)
			}
			prevRow = ri
			w := float64(g.Weights[i])
			if math.IsNaN(w) || math.IsInf(w, 0) {
				return fmt.Errorf("compute: v41 routed groups: non-finite weight at pair %d", i)
			}
		}
	}
	return nil
}

// V41CheckRoutedLayer refuses one routed layer call: the grouped list must pass V41CheckRoutedGroups,
// H and I must be positive, x must hold T*H elements, rowsF and weightsF must hold P elements each, and
// the staged blob must hold len(groups.Experts) experts of ExpertStride bytes.
func V41CheckRoutedLayer(g V41RoutedGroups, geo V41RoutedGeometry) error {
	if err := V41CheckRoutedGroups(g, geo.T, geo.E); err != nil {
		return err
	}
	if geo.H <= 0 || geo.I <= 0 || geo.ExpertStride <= 0 {
		return fmt.Errorf("compute: v41 routed layer refused H=%d I=%d stride=%d", geo.H, geo.I, geo.ExpertStride)
	}
	P := len(g.Rows)
	if geo.XLen < geo.T*geo.H {
		return fmt.Errorf("compute: v41 routed layer x holds %d < T*H=%d", geo.XLen, geo.T*geo.H)
	}
	if geo.RowsLen < P || geo.WeightsLen < P {
		return fmt.Errorf("compute: v41 routed layer rows %d / weights %d < P=%d", geo.RowsLen, geo.WeightsLen, P)
	}
	if need := len(g.Experts) * geo.ExpertStride; need > geo.BlobBytes {
		return fmt.Errorf("compute: v41 routed layer blob %d < %d experts x %d bytes", geo.BlobBytes, len(g.Experts), geo.ExpertStride)
	}
	return nil
}
