package model

import (
	"fmt"
)

// v41_hot_expert_split.go: per-pick split routing for host-placed layers that have hot experts
// pinned in VRAM (ticket ds41-hot-expert-residency-20261202). Gated by the same flag as the rest of
// the static placement; the hot set is empty unless residency sizing pinned something.
//
// Contract. The routed sum of one layer is out = ((0 + w_0*y_0) + w_1*y_1) + ... in pick order,
// where y_k is the unweighted down projection of pick k and every product and sum is a float32
// operation (v41HybridAccumulate). Each y_k is a pure function of (layer, expert, q8 hidden row),
// so it is the same whichever side computes it. The split therefore keeps the pick order and only
// changes WHERE each y_k is computed:
//
//   - a hot (VRAM-resident) pick is evaluated on the device as a one-pick row (rows=n_hot, K=1,
//     weight 1): the device's ordered combine of one term returns y_k exactly, and the host applies
//     the pick weight itself, in pick order;
//   - every other pick is evaluated by the host q8 kernel on the single q8 hidden row.
//
// The device and host halves run concurrently; the combine waits for both and then runs in pick
// order. Padding picks (negative expert id) contribute nothing and are skipped; adding a zero term
// to a +0 accumulator is exact, so skipping them does not change the sum.

// v41HotSplitStats counts one split call.
type v41HotSplitStats struct {
	Device int
	Host   int
}

// v41HotDeviceHook reports whether (layer, expert) is VRAM-resident for the hot set. nil means no
// expert is resident.
type v41HotDeviceHook func(layer, expert int) bool

// v41HotSplitLayerRouted computes the routed sum of one host-placed layer with hot experts split
// between the device dispatcher dev and the host kernel kern. With dev nil or resident nil every
// pick goes to the host, and the result equals V41HybridHostLayerRouted bit for bit.
func v41HotSplitLayerRouted(kern v41HostQ8ExpertKernel, dev v41DeviceQ8Dispatcher, resident v41HotDeviceHook,
	layer int, picks []v41HybridPick, hidden []float32, dim int) ([]float32, v41HotSplitStats, error) {
	var st v41HotSplitStats
	if kern == nil {
		return nil, st, fmt.Errorf("%w: nil host q8 expert kernel", ErrV41HybridRouting)
	}
	if len(hidden) != dim {
		return nil, st, fmt.Errorf("%w: hidden width %d, want %d", ErrV41HybridRouting, len(hidden), dim)
	}
	xq, err := v41QuantizeRowQ8(hidden)
	if err != nil {
		return nil, st, fmt.Errorf("%w: %v", ErrV41HybridRouting, err)
	}
	valid := make([]bool, len(picks))
	ys := make([][]float32, len(picks))
	var devIdx []int
	var devPicks []v41HybridPick
	var hostIdx []int
	for k, p := range picks {
		if p.Expert < 0 {
			continue
		}
		if !finite32(p.Weight) {
			return nil, st, fmt.Errorf("%w: non-finite weight at pick %d", ErrV41HybridRouting, k)
		}
		valid[k] = true
		if dev != nil && resident != nil && resident(layer, p.Expert) {
			devIdx = append(devIdx, k)
			devPicks = append(devPicks, v41HybridPick{Expert: p.Expert, Weight: 1})
			continue
		}
		hostIdx = append(hostIdx, k)
	}
	var devCall v41DeviceQ8Call
	if len(devPicks) > 0 {
		x := make([]float32, len(devPicks)*dim)
		for i := range devPicks {
			copy(x[i*dim:(i+1)*dim], hidden)
		}
		devCall = v41DeviceQ8Call{Layer: layer, Rows: len(devPicks), K: 1, Hidden: dim, Picks: devPicks, X: x}
		// A refused device call sends its hot picks to the host kernel; the sum is unchanged.
		if reason := v41DeviceQ8Refusal(dev != nil, devCall); reason != "" {
			hostIdx = append(hostIdx, devIdx...)
			devIdx, devPicks, devCall = nil, nil, v41DeviceQ8Call{}
		}
	}
	st.Device, st.Host = len(devIdx), len(hostIdx)

	var devOut []float32
	var devErr error
	done := make(chan struct{})
	if len(devPicks) > 0 {
		go func() {
			defer close(done)
			devOut, devErr = dev.DispatchRoutedQ8(devCall)
		}()
	} else {
		close(done)
	}

	var hostErr error
	for _, k := range hostIdx {
		y, err := kern.ExpertForwardQ8(layer, picks[k].Expert, xq)
		if err != nil {
			hostErr = fmt.Errorf("%w: layer %d expert %d: %v", ErrV41HybridRouting, layer, picks[k].Expert, err)
			break
		}
		if len(y) != dim {
			hostErr = fmt.Errorf("%w: expert output width %d, want %d", ErrV41HybridRouting, len(y), dim)
			break
		}
		ys[k] = y
	}
	<-done
	if hostErr != nil {
		return nil, st, hostErr
	}
	if devErr != nil {
		return nil, st, fmt.Errorf("%w: hot device layer %d: %v", ErrV41HybridRouting, layer, devErr)
	}
	if len(devPicks) > 0 {
		if len(devOut) != len(devPicks)*dim {
			return nil, st, fmt.Errorf("%w: hot device layer %d output width %d, want %d",
				ErrV41HybridRouting, layer, len(devOut), len(devPicks)*dim)
		}
		for i, k := range devIdx {
			ys[k] = devOut[i*dim : (i+1)*dim]
		}
	}

	out := make([]float32, dim)
	for k, p := range picks {
		if !valid[k] {
			continue
		}
		v41HybridAccumulate(out, p.Weight, ys[k])
	}
	return out, st, nil
}

// v41HotResidentSet is the pinned (layer, expert) set of the hot-expert residency. It is built
// once at install and read by every decode call, so it is immutable after construction.
type v41HotResidentSet struct {
	pinned map[[2]int]bool
	// perLayer counts pinned experts per layer; a layer with none takes the plain host route.
	perLayer map[int]int
}

// newV41HotResidentSet builds the set from the residency outcome's pins.
func newV41HotResidentSet(pins []V41HotExpert) *v41HotResidentSet {
	s := &v41HotResidentSet{pinned: make(map[[2]int]bool, len(pins)), perLayer: make(map[int]int)}
	for _, p := range pins {
		key := [2]int{p.Layer, p.Expert}
		if s.pinned[key] {
			continue
		}
		s.pinned[key] = true
		s.perLayer[p.Layer]++
	}
	return s
}

// resident reports whether (layer, expert) is pinned. A nil set pins nothing.
func (s *v41HotResidentSet) resident(layer, expert int) bool {
	return s != nil && s.pinned[[2]int{layer, expert}]
}

// hasLayer reports whether any expert of the layer is pinned.
func (s *v41HotResidentSet) hasLayer(layer int) bool {
	return s != nil && s.perLayer[layer] > 0
}

// size returns the number of pinned experts.
func (s *v41HotResidentSet) size() int {
	if s == nil {
		return 0
	}
	return len(s.pinned)
}

// bindV41HotDevice installs the device dispatcher for pinned hot experts. A nil dispatcher clears
// it, and every host layer then takes the plain host route. The write is serialized with the
// decode read through the state's hotMu.
func (m *Model) bindV41HotDevice(d v41DeviceQ8Dispatcher) {
	if m == nil || m.v41Hybrid == nil {
		return
	}
	hs := m.v41Hybrid
	hs.hotMu.Lock()
	defer hs.hotMu.Unlock()
	hs.hotDev = d
}

// v41HotDispatcherFor returns the hot device dispatcher and the resident set for one decode call.
// Both are read under hotMu so a bind between two calls cannot tear the pair.
func (hs *v41HybridServeState) v41HotDispatcherFor() (v41DeviceQ8Dispatcher, *v41HotResidentSet) {
	hs.hotMu.Lock()
	defer hs.hotMu.Unlock()
	return hs.hotDev, hs.hot
}
