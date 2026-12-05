package model

import (
	"fmt"
)

// moeHotSplitStats counts one split call.
type moeHotSplitStats struct {
	Device int
	Host   int
}

type moeHotDeviceHook func(layer, expert int) bool

func moeHotSplitLayerRouted(kern v41HostQ8ExpertKernel, dev v41DeviceQ8Dispatcher, resident moeHotDeviceHook,
	layer int, picks []v41HybridPick, hidden []float32, dim int) ([]float32, moeHotSplitStats, error) {
	var st moeHotSplitStats
	if kern == nil {
		return nil, st, fmt.Errorf("%w: nil host q8 expert kernel", ErrMoEHybridRouting)
	}
	if len(hidden) != dim {
		return nil, st, fmt.Errorf("%w: hidden width %d, want %d", ErrMoEHybridRouting, len(hidden), dim)
	}
	xq, err := v41QuantizeRowQ8(hidden)
	if err != nil {
		return nil, st, fmt.Errorf("%w: %v", ErrMoEHybridRouting, err)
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
			return nil, st, fmt.Errorf("%w: non-finite weight at pick %d", ErrMoEHybridRouting, k)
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
			hostErr = fmt.Errorf("%w: layer %d expert %d: %v", ErrMoEHybridRouting, layer, picks[k].Expert, err)
			break
		}
		if len(y) != dim {
			hostErr = fmt.Errorf("%w: expert output width %d, want %d", ErrMoEHybridRouting, len(y), dim)
			break
		}
		ys[k] = y
	}
	<-done
	if hostErr != nil {
		return nil, st, hostErr
	}
	if devErr != nil {
		return nil, st, fmt.Errorf("%w: hot device layer %d: %v", ErrMoEHybridRouting, layer, devErr)
	}
	if len(devPicks) > 0 {
		if len(devOut) != len(devPicks)*dim {
			return nil, st, fmt.Errorf("%w: hot device layer %d output width %d, want %d",
				ErrMoEHybridRouting, layer, len(devOut), len(devPicks)*dim)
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

type moeHotResidentSet struct {
	pinned map[[2]int]bool
	// perLayer counts pinned experts per layer; a layer with none takes the plain host route.
	perLayer map[int]int
}

// newMoEHotResidentSet builds the set from the residency outcome's pins.
func newMoEHotResidentSet(pins []MoEHotExpert) *moeHotResidentSet {
	s := &moeHotResidentSet{pinned: make(map[[2]int]bool, len(pins)), perLayer: make(map[int]int)}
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
func (s *moeHotResidentSet) resident(layer, expert int) bool {
	return s != nil && s.pinned[[2]int{layer, expert}]
}

// hasLayer reports whether any expert of the layer is pinned.
func (s *moeHotResidentSet) hasLayer(layer int) bool {
	return s != nil && s.perLayer[layer] > 0
}

// size returns the number of pinned experts.
func (s *moeHotResidentSet) size() int {
	if s == nil {
		return 0
	}
	return len(s.pinned)
}

func (m *Model) bindMoEHotDevice(d v41DeviceQ8Dispatcher) {
	if m == nil || m.v41Hybrid == nil {
		return
	}
	hs := m.v41Hybrid
	hs.hotMu.Lock()
	defer hs.hotMu.Unlock()
	hs.hotDev = d
}

func (hs *v41HybridServeState) moeHotDispatcherFor() (v41DeviceQ8Dispatcher, *moeHotResidentSet) {
	hs.hotMu.Lock()
	defer hs.hotMu.Unlock()
	return hs.hotDev, hs.hot
}
