package model

import (
	"expvar"
	"fmt"
	"io"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/compute/hostiq"
)

var moeHybridVars = expvar.NewMap("fak_moe_hybrid")

var v41HybridVars = moeHybridVars

const (
	v41HybridVarHostCalls   = "host_layer_calls"
	v41HybridVarDeviceQ8    = "device_q8_calls"
	v41HybridVarHotDevice   = "hot_device_picks"
	v41HybridVarHostPicks   = "hot_split_host_picks"
	v41HybridVarFallback    = "fallback_"
	v41HybridReasonNoPlace  = "no_placement"
	v41HybridReasonNoKernel = "no_host_kernel"
	v41HybridReasonHostErr  = "host_error"
)

func v41HybridCount(key string) { v41HybridVars.Add(key, 1) }

func (hs *v41HybridServeState) recordHeat(layer int, picks []routePick) {
	if hs == nil || hs.heat == nil || len(picks) == 0 {
		return
	}
	ids := make([]int, len(picks))
	for i, p := range picks {
		ids[i] = p.expert
	}
	hs.heat.Record(layer, ids)
}

type v41HybridServeState struct {
	placement V41StaticPlacementOutcome
	host      map[int]bool
	kernel    v41HostQ8ExpertKernel
	// device runs device-placed layers under FAK_V41_Q8_CONTRACT=1; nil counts a fallback.
	device v41DeviceQ8Dispatcher
	// stager owns the device tables and arenas behind device; released with the hybrid state.
	stager v41DeviceQ8Stager
	// binder tracks MoE expert slot residency and refill transport for device layers.
	binder *MoEExpertBinder
	// deviceSkip marks device layers with a non-resident projection; they keep the existing route.
	deviceSkip map[int]bool
	// heat counts routed picks per (layer, expert) under the static mode; seeded from FAK_MOE_EXPERT_HEAT_FILE.
	heat *moeExpertHeat
	// hot is the pinned hot-expert set of host layers; nil or empty means no host layer is split.
	hot *moeHotResidentSet
	// hotDev evaluates pinned hot experts on the device; nil keeps every host pick on the host kernel.
	hotDev v41DeviceQ8Dispatcher
	// hotMu guards hotDev and hot against a bind racing a decode call.
	hotMu sync.Mutex
}

func newV41HybridServeState(placement V41StaticPlacementOutcome, kernel v41HostQ8ExpertKernel) *v41HybridServeState {
	host := make(map[int]bool, len(placement.HostLayers))
	for _, l := range placement.HostLayers {
		host[l] = true
	}
	return &v41HybridServeState{placement: placement, host: host, kernel: kernel, heat: newV41ExpertHeat()}
}

func v41HybridLoadPlacement(layers []V41StaticLayerBytes, nonRouted, freeVRAM, reserve int64, log io.Writer) (V41StaticPlacementOutcome, error) {
	if log == nil {
		log = io.Discard
	}
	placement, err := PlanV41StaticPlacement(V41StaticPlacementInput{
		Layers:         layers,
		NonRoutedBytes: nonRouted,
		FreeVRAMBytes:  freeVRAM,
		ReserveBytes:   reserve,
	})
	if err != nil {
		return V41StaticPlacementOutcome{}, err
	}
	fmt.Fprintf(log, "moe static placement: device_layers=%d host_layers=%d device_bytes=%d host_bytes=%d\n",
		len(placement.DeviceLayers), len(placement.HostLayers), placement.DeviceRoutedBytes, placement.HostRoutedBytes)
	return placement, nil
}

func v41HybridQ8Blocks(x v41Q8Row) ([]hostiq.Q8KBlock, error) {
	return v41HybridQ8BlocksInto(nil, x)
}

func v41HybridQ8BlocksInto(dst []hostiq.Q8KBlock, x v41Q8Row) ([]hostiq.Q8KBlock, error) {
	nb := len(x.Scales)
	if nb == 0 || len(x.Quants) != nb*v41Q8BlockSize {
		return nil, fmt.Errorf("%w: q8 row blocks=%d quants=%d", ErrV41HybridRouting, nb, len(x.Quants))
	}
	out := dst
	if cap(out) < nb {
		out = make([]hostiq.Q8KBlock, nb)
	}
	out = out[:nb]
	for b := range out {
		out[b].D = x.Scales[b]
		copy(out[b].Qs[:], x.Quants[b*v41Q8BlockSize:(b+1)*v41Q8BlockSize])
	}
	return out, nil
}

// v41HostExpertMatsFunc returns the hostiq matrices of one routed expert of one layer.
type v41HostExpertMatsFunc func(layer, expert int) (gate, up, down hostiq.Matrix, err error)

type hostiqExpertQ8Kernel struct {
	mats        v41HostExpertMatsFunc
	swigluLimit float32
	mu          sync.Mutex
	h1, h2      []float32
	// Reused per call: the q8 activation blocks, the one-matrix lists, and the routing id.
	qx, qa []hostiq.Q8KBlock
	m1     [1]hostiq.Matrix
	ids    [1]int32
}

func (k *hostiqExpertQ8Kernel) ExpertForwardQ8(layer, expert int, x v41Q8Row) ([]float32, error) {
	if k == nil || k.mats == nil {
		return nil, fmt.Errorf("%w: no host expert matrices", ErrV41HybridRouting)
	}
	k.mu.Lock()
	defer k.mu.Unlock()
	gate, up, down, err := k.mats(layer, expert)
	if err != nil {
		return nil, err
	}
	for _, m := range []hostiq.Matrix{gate, up, down} {
		if err := m.Validate(); err != nil {
			return nil, err
		}
	}
	cols := len(x.Quants)
	if gate.Cols != cols || up.Cols != cols || gate.Rows != up.Rows || down.Cols != gate.Rows || down.Rows != cols {
		return nil, fmt.Errorf("%w: expert shape gate=%dx%d up=%dx%d down=%dx%d hidden=%d",
			ErrV41HybridRouting, gate.Rows, gate.Cols, up.Rows, up.Cols, down.Rows, down.Cols, cols)
	}
	k.qx, err = v41HybridQ8BlocksInto(k.qx, x)
	if err != nil {
		return nil, err
	}
	ffn := gate.Rows
	k.h1 = grownF32(k.h1, ffn)
	k.h2 = grownF32(k.h2, ffn)
	h1, h2 := k.h1, k.h2
	ids := k.ids[:]
	p := hostiq.SharedCrew()
	k.m1[0] = gate
	if err := hostiq.MulMatIDQ8(p, k.m1[:], ids, k.qx, 1, 1, h1); err != nil {
		return nil, err
	}
	k.m1[0] = up
	if err := hostiq.MulMatIDQ8(p, k.m1[:], ids, k.qx, 1, 1, h2); err != nil {
		return nil, err
	}
	for i := range h1 {
		h1[i] = hostiq.SwiGLUClamped(h1[i], h2[i], k.swigluLimit)
	}
	k.qa, err = hostiq.QuantizeTokensInto(k.qa, h1, 1, ffn)
	if err != nil {
		return nil, err
	}
	y := make([]float32, cols)
	k.m1[0] = down
	if err := hostiq.MulMatIDQ8(p, k.m1[:], ids, k.qa, 1, 1, y); err != nil {
		return nil, err
	}
	return y, nil
}

func (m *Model) v41HybridHostRouted(layer int, ffnX []float32, picks []routePick) ([]float32, bool, error) {
	if !MoEStaticPlacementEnabled() {
		return nil, false, nil
	}
	hs := m.v41Hybrid
	if hs == nil {
		v41HybridCount(v41HybridVarFallback + v41HybridReasonNoPlace)
		return nil, false, nil
	}
	if !hs.host[layer] {
		return nil, false, nil
	}
	hs.recordHeat(layer, picks)
	if hs.kernel == nil {
		v41HybridCount(v41HybridVarFallback + v41HybridReasonNoKernel)
		return nil, false, nil
	}
	hp := make([]v41HybridPick, len(picks))
	for i, p := range picks {
		hp[i] = v41HybridPick{Expert: p.expert, Weight: p.weight}
	}
	dev, hot := hs.moeHotDispatcherFor()
	if dev != nil && hot.hasLayer(layer) {
		out, st, err := moeHotSplitLayerRouted(hs.kernel, dev, hot.resident, layer, hp, ffnX, m.Cfg.HiddenSize)
		if err != nil {
			v41HybridCount(v41HybridVarFallback + v41HybridReasonHostErr)
			return nil, true, err
		}
		v41HybridVars.Add(v41HybridVarHotDevice, int64(st.Device))
		v41HybridVars.Add(v41HybridVarHostPicks, int64(st.Host))
		v41HybridCount(v41HybridVarHostCalls)
		return out, true, nil
	}
	out, err := V41HybridHostLayerRouted(hs.kernel, layer, hp, ffnX, m.Cfg.HiddenSize)
	if err != nil {
		v41HybridCount(v41HybridVarFallback + v41HybridReasonHostErr)
		return nil, true, err
	}
	v41HybridCount(v41HybridVarHostCalls)
	return out, true, nil
}
