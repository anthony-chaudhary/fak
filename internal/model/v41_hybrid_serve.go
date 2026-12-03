package model

import (
	"expvar"
	"fmt"
	"io"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/compute/hostiq"
)

// v41_hybrid_serve.go: decode-side wiring for the static hybrid placement mode (ticket
// ds41-hybrid-serve-20261202, lane P2). Everything here is gated by
// FAK_V41_STATIC_PLACEMENT=1 (V41StaticPlacementEnabled); with the flag unset every hook
// returns at its first check and the greedy decode path is untouched.
//
// Pieces:
//
//  1. Load-time placement. v41HybridLoadPlacement runs PlanV41StaticPlacement on measured
//     per-layer routed bytes and the free VRAM, fails closed on refusal, and logs one
//     placement line. Preload and device pinning are not wired here yet (see the lane report).
//
//  2. Host expert kernel. hostiqExpertQ8Kernel implements v41HostQ8ExpertKernel on the
//     hostiq q8 contract: the q8 row handed in by V41HybridHostLayerRouted is converted to
//     hostiq Q8K blocks with no second quantization, then gate/up/down run through
//     MulMatIDQ8 and the SwiGLU uses the model's swiglu_limit clamp.
//
//  3. Decode hook. v41HybridHostRouted answers a host-placed layer's routed sum from the
//     host kernel. Device-placed layers return handled=false and keep the existing route.
//     Every decision is counted on the expvar map fak_moe_hybrid.

// moeHybridVars counts hybrid decode decisions on expvar map fak_moe_hybrid. Keys:
// host_layer_calls, device_q8_calls, hot_device_picks, hot_split_host_picks, and fallback_<reason>.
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

// recordHeat counts the picks of one routed layer call into the heat counters. Padding ids are
// skipped by the counter itself.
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

// v41HybridServeState is the per-model hybrid state the loader installs. host is the set of
// host-placed layers from the placement outcome; kernel evaluates their routed experts.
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

// newV41HybridServeState builds the decode state for a placement outcome. A nil kernel is
// allowed: host layers then fall back to the existing route and count fallback_no_host_kernel.
func newV41HybridServeState(placement V41StaticPlacementOutcome, kernel v41HostQ8ExpertKernel) *v41HybridServeState {
	host := make(map[int]bool, len(placement.HostLayers))
	for _, l := range placement.HostLayers {
		host[l] = true
	}
	return &v41HybridServeState{placement: placement, host: host, kernel: kernel, heat: newV41ExpertHeat()}
}

// v41HybridLoadPlacement computes the static placement from measured layer bytes and the
// free VRAM. It fails closed through PlanV41StaticPlacement and writes one summary line to
// log (nil discards). It does not preload or pin any tensor.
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

// v41HybridQ8Blocks reinterprets one v41Q8Row as hostiq Q8K blocks. The row already holds
// the contract's per-block scale and int8 quants, so the blocks are copied, not requantized.
func v41HybridQ8Blocks(x v41Q8Row) ([]hostiq.Q8KBlock, error) {
	return v41HybridQ8BlocksInto(nil, x)
}

// v41HybridQ8BlocksInto is v41HybridQ8Blocks writing into dst's capacity, so the decode
// path keeps one buffer per kernel and allocates nothing once warm.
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

// hostiqExpertQ8Kernel is the hostiq implementation of v41HostQ8ExpertKernel. It keeps its
// own f32 and q8 scratch, which is reused across calls. mu serializes ExpertForwardQ8 so the
// one kernel installed per model can be reached from more than one decode session: without it
// a concurrent call could overwrite k.m1[0] between the assignment and the MulMatIDQ8 read and
// silently run the wrong expert matrix.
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

// ExpertForwardQ8 evaluates one routed expert on a q8 activation row and returns its
// hidden-width output in the q8 contract's float order.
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

// v41HybridHostRouted answers the routed sum of one host-placed decode layer through the
// hybrid q8 host path. handled=false means the caller keeps the existing route. The error
// is returned, not swallowed, when the host path runs and fails.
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
