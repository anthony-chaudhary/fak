package model

import (
	"fmt"
	"io"
	"os"
	"strings"
)

// v41_hot_expert_residency.go: hot-expert residency sizing for the static hybrid placement mode
// (ticket ds41-hot-expert-residency-20261202). After the whole device layers are placed, the
// VRAM left over (minus the prefill staging slots when the prefill expert panel is on) is filled
// with the hottest routed experts of HOST-placed layers, ranked by the heat counters. Pinned
// experts are then served from the device q8 pointer tables and the rest from the host kernel
// (v41_hot_expert_split.go).
//
// Sizing is pure: it takes the placement outcome, the heat records and the per-layer routed bytes.
// Per-expert bytes are the layer's routed bytes divided by the expert count; the division must be
// exact (every expert of a layer has the same shape and format), otherwise sizing refuses.

// v41PrefillStagingSlots is the number of prefill staging slots reserved when the prefill expert
// panel is on: two (double buffer), each sized to the largest host layer's routed set.
const v41PrefillStagingSlots = 2

// V41HotResidencyInput is everything the residency sizing needs.
type V41HotResidencyInput struct {
	Placement V41StaticPlacementOutcome
	Heat      []V41HotExpert
	// LayerBytes maps a routed layer to its total expert bytes (all experts).
	LayerBytes map[int]int64
	NumExperts int
	TopK       int
	// PrefillPanel reserves the prefill staging slots out of the leftover VRAM.
	PrefillPanel bool
}

// V41HotResidencyOutcome is the sizing result.
type V41HotResidencyOutcome struct {
	// Pinned lists the (layer, expert) pairs to make device-resident, hottest first.
	Pinned []V41HotExpert
	// PinnedBytes is the device bytes of Pinned.
	PinnedBytes int64
	// LeftoverBytes is the VRAM after device layers and staging, before any hot expert is pinned.
	LeftoverBytes int64
	// StagingBytes is the prefill staging reserve taken out of the leftover (0 when the panel is off).
	StagingBytes int64
	// HostBytesPerTokenBefore is the expected host routed bytes per decode token with no hot pins.
	HostBytesPerTokenBefore float64
	// HostBytesPerTokenAfter is the expected host routed bytes per decode token with Pinned resident.
	HostBytesPerTokenAfter float64
	// ExpertBytes maps each host layer to the bytes of one expert.
	ExpertBytes map[int]int64
}

// ComputeV41HotResidency sizes the hot-expert pin set. It fails closed on a malformed input
// (no experts, no top-k, a layer whose bytes do not split evenly over the experts). Leftover VRAM
// that cannot hold any hot expert simply yields an empty pin set; that is not an error.
func ComputeV41HotResidency(in V41HotResidencyInput) (V41HotResidencyOutcome, error) {
	if in.NumExperts <= 0 || in.TopK <= 0 {
		return V41HotResidencyOutcome{}, fmt.Errorf("%w: experts=%d top_k=%d", ErrV41HybridRouting, in.NumExperts, in.TopK)
	}
	out := V41HotResidencyOutcome{ExpertBytes: make(map[int]int64, len(in.Placement.HostLayers))}
	var maxHostLayer int64
	for _, l := range in.Placement.HostLayers {
		total, ok := in.LayerBytes[l]
		if !ok || total <= 0 {
			return V41HotResidencyOutcome{}, fmt.Errorf("%w: host layer %d has no routed bytes", ErrV41HybridRouting, l)
		}
		if total%int64(in.NumExperts) != 0 {
			return V41HotResidencyOutcome{}, fmt.Errorf("%w: host layer %d bytes %d do not split over %d experts",
				ErrV41HybridRouting, l, total, in.NumExperts)
		}
		out.ExpertBytes[l] = total / int64(in.NumExperts)
		if total > maxHostLayer {
			maxHostLayer = total
		}
	}
	if in.PrefillPanel {
		out.StagingBytes = v41PrefillStagingSlots * maxHostLayer
	}
	out.LeftoverBytes = in.Placement.DeviceBudgetBytes - in.Placement.DeviceRoutedBytes - out.StagingBytes
	if out.LeftoverBytes < 0 {
		out.LeftoverBytes = 0
	}
	out.Pinned = PlanV41HotExperts(in.Heat, in.Placement.HostLayers, out.ExpertBytes, out.LeftoverBytes)
	for _, p := range out.Pinned {
		out.PinnedBytes += out.ExpertBytes[p.Layer]
	}
	pinnedSet := make(map[[2]int]bool, len(out.Pinned))
	for _, p := range out.Pinned {
		pinnedSet[[2]int{p.Layer, p.Expert}] = true
	}
	shares := v41HeatShares(in.Heat, in.Placement.HostLayers, in.NumExperts)
	for _, l := range in.Placement.HostLayers {
		eb := float64(in.TopK) * float64(out.ExpertBytes[l])
		for e := 0; e < in.NumExperts; e++ {
			p := shares[[2]int{l, e}]
			out.HostBytesPerTokenBefore += eb * p
			if !pinnedSet[[2]int{l, e}] {
				out.HostBytesPerTokenAfter += eb * p
			}
		}
	}
	return out, nil
}

// v41HeatShares returns p(layer, expert) for every host layer: the expert's share of that layer's
// routed picks. A layer with no recorded picks is treated as uniform over its experts.
func v41HeatShares(heat []V41HotExpert, hostLayers []int, numExperts int) map[[2]int]float64 {
	host := make(map[int]bool, len(hostLayers))
	for _, l := range hostLayers {
		host[l] = true
	}
	totals := make(map[int]int64)
	counts := make(map[[2]int]int64)
	for _, h := range heat {
		if !host[h.Layer] || h.Expert < 0 || h.Expert >= numExperts {
			continue
		}
		totals[h.Layer] += h.Count
		counts[[2]int{h.Layer, h.Expert}] += h.Count
	}
	shares := make(map[[2]int]float64, len(hostLayers)*numExperts)
	for _, l := range hostLayers {
		for e := 0; e < numExperts; e++ {
			if totals[l] == 0 {
				shares[[2]int{l, e}] = 1 / float64(numExperts)
				continue
			}
			shares[[2]int{l, e}] = float64(counts[[2]int{l, e}]) / float64(totals[l])
		}
	}
	return shares
}

// logV41HotResidency writes the one-line summary the install path logs: the hot set size and the
// expected host bytes per token before and after the pins. log nil discards.
func logV41HotResidency(log io.Writer, out V41HotResidencyOutcome) {
	if log == nil {
		log = io.Discard
	}
	fmt.Fprintf(log, "v41 hot expert residency: pinned_experts=%d pinned_bytes=%d leftover_bytes=%d staging_bytes=%d host_bytes_per_token_before=%.0f host_bytes_per_token_after=%.0f\n",
		len(out.Pinned), out.PinnedBytes, out.LeftoverBytes, out.StagingBytes, out.HostBytesPerTokenBefore, out.HostBytesPerTokenAfter)
}

// v41PrefillPanelOn reports whether FAK_V41_PREFILL_EXPERT_PANEL=1 is set, the flag that reserves
// prefill staging slots.
func v41PrefillPanelOn() bool {
	return strings.TrimSpace(os.Getenv(v41PrefillRoutedGateEnv)) == "1"
}
