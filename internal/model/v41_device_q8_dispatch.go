package model

import (
	"fmt"
	"sync"
	"unsafe"
)

// v41_device_q8_dispatch.go: device q8 MMID dispatch for device-placed layers in the static
// hybrid placement mode (ticket ds41-hybrid-serve-20261202, W3). Gated by BOTH
// FAK_V41_STATIC_PLACEMENT=1 and FAK_V41_Q8_CONTRACT=1. With either flag unset the hook
// returns at its first check and the existing device route is untouched.
//
// For one device-placed layer, every routed pick of the token (and every row when a call
// carries several) goes to the device in ONE dispatcher call. The device quantizes the
// normalized hidden rows under the q8 contract itself (fcuda_v41q8c_mmid takes f32 X), so no
// host quantization happens on this path. The routed sum comes back as host f32 for the
// existing layer caller.
//
// Binding. The dispatcher needs device-resident expert stacks for the layer. Nothing in the
// production load path binds one yet, so the hook counts fallback_no_device_dispatcher and
// keeps the existing route. The CUDA implementation (v41_device_q8_cuda.go) is compiled only
// under the cuda && cgo tags; other builds get the nil stub in v41_device_q8_stub.go.

// v41DeviceQ8Call is one device-layer routed dispatch. Picks holds Rows*K entries, row-major.
// X holds Rows*Hidden normalized hidden values.
type v41DeviceQ8Call struct {
	Layer  int
	Rows   int
	K      int
	Hidden int
	Picks  []v41HybridPick
	X      []float32
}

// v41DeviceQ8Dispatcher runs every routed pick of one device-placed layer and returns the
// Rows*Hidden routed sums. An error means the device path ran and failed; the caller
// surfaces it rather than silently taking another route.
type v41DeviceQ8Dispatcher interface {
	DispatchRoutedQ8(call v41DeviceQ8Call) ([]float32, error)
}

// Counted reasons for device q8 fallbacks. They land on the fak_moe_hybrid expvar map as
// fallback_<reason>.
const (
	v41HybridReasonNoDispatcher = "no_device_dispatcher"
	v41HybridReasonBadShape     = "device_bad_shape"
	v41HybridReasonNoPicks      = "device_no_picks"
	v41HybridReasonNonFinite    = "device_nonfinite_weight"
	v41HybridReasonHidden       = "device_hidden_width"
	v41HybridReasonDeviceErr    = "device_error"
)

// v41DeviceQ8Refusal decides whether one device-layer call may go to the device. It returns
// "" when the call may go, otherwise the counted fallback reason. Pure function, no state.
func v41DeviceQ8Refusal(bound bool, call v41DeviceQ8Call) string {
	if !bound {
		return v41HybridReasonNoDispatcher
	}
	if call.Rows <= 0 || call.K <= 0 {
		return v41HybridReasonNoPicks
	}
	if call.Hidden <= 0 || call.Hidden%v41Q8BlockSize != 0 {
		return v41HybridReasonHidden
	}
	if len(call.Picks) != call.Rows*call.K || len(call.X) != call.Rows*call.Hidden {
		return v41HybridReasonBadShape
	}
	for _, p := range call.Picks {
		if !finite32(p.Weight) {
			return v41HybridReasonNonFinite
		}
	}
	return ""
}

// v41DeviceQ8Args holds the device pointers for one routed-layer call. The CUDA call site
// copies them into compute.V41Q8CLayerArgs. Fmt is the device weight format code (0 = IQ2_XXS).
type v41DeviceQ8Args struct {
	Fmt                 int
	Wg, Wu, Wd          unsafe.Pointer
	EstrideGU, EstrideD uintptr
	// PtrTables marks Wg/Wu/Wd as device arrays of NExpert per-expert base pointers
	// (fcuda_v41q8c_mmid_pt) instead of fixed-stride expert stacks. Strides are then unused.
	PtrTables        bool
	FF, NExpert      int
	SwigluLimit      float32
	X, Ids, PW       unsafe.Pointer
	ScratchQD        unsafe.Pointer
	ScratchQQ        unsafe.Pointer
	H, HQD, HQQ, Out unsafe.Pointer
}

// v41DeviceQ8Stager supplies device buffers for one call and reads the sums back. Stage
// uploads call.X and the picks and returns the layer args with Out set. Read copies n floats
// from out to host f32. Implementations are backend-specific and live beside the CUDA build.
type v41DeviceQ8Stager interface {
	Stage(call v41DeviceQ8Call) (v41DeviceQ8Args, error)
	Read(out unsafe.Pointer, n int) ([]float32, error)
	// release frees the device tables and arenas. It runs at re-install and weight teardown,
	// before the pinned residents the tables address are released.
	release()
}

// v41DeviceQ8Launch runs one staged layer call on the device. Production passes the CUDA launch;
// tests pass a fake.
type v41DeviceQ8Launch func(a v41DeviceQ8Args, call v41DeviceQ8Call) error

// v41DeviceQ8RunStaged stages call, launches it and reads the Rows*Hidden sums back. mu is held
// across the whole sequence: a layer's arena is shared, so a second call must not overwrite the
// uploads between Stage and the launch or the read-back.
func v41DeviceQ8RunStaged(mu *sync.Mutex, stage v41DeviceQ8Stager, call v41DeviceQ8Call, launch v41DeviceQ8Launch) ([]float32, error) {
	mu.Lock()
	defer mu.Unlock()
	a, err := stage.Stage(call)
	if err != nil {
		return nil, err
	}
	if a.Out == nil {
		return nil, fmt.Errorf("%w: device q8 stager returned no output buffer", ErrV41HybridRouting)
	}
	if err := launch(a, call); err != nil {
		return nil, fmt.Errorf("%w: device q8 layer %d: %v", ErrV41HybridRouting, call.Layer, err)
	}
	return stage.Read(a.Out, call.Rows*call.Hidden)
}

// v41ReleaseDeviceQ8 frees the device stager of the hybrid state and unbinds its dispatcher, so
// no device layer can launch against freed tables. It is safe on a nil or unbound state.
func (m *Model) v41ReleaseDeviceQ8() {
	if m == nil || m.v41Hybrid == nil {
		return
	}
	hs := m.v41Hybrid
	hs.device = nil
	if hs.binder != nil {
		hs.binder.Close()
		hs.binder = nil
	}
	if hs.stager != nil {
		hs.stager.release()
		hs.stager = nil
	}
}

// bindV41DeviceQ8 installs the device q8 dispatcher on the model's hybrid state. A nil
// dispatcher clears it. It does nothing when the static placement is not installed.
func (m *Model) bindV41DeviceQ8(d v41DeviceQ8Dispatcher) {
	if m == nil || m.v41Hybrid == nil {
		return
	}
	m.v41Hybrid.device = d
}

// v41HybridDeviceRouted answers the routed sum of one device-placed decode layer through
// the device q8 dispatcher. handled=false keeps the existing route; a counted reason says
// why. An error from a dispatched call is returned with handled=true.
func (m *Model) v41HybridDeviceRouted(layer int, ffnX []float32, picks []routePick) ([]float32, bool, error) {
	if !MoEStaticPlacementEnabled() {
		return nil, false, nil
	}
	hs := m.v41Hybrid
	if hs == nil || hs.host[layer] {
		// Host-placed layers belong to v41HybridHostRouted; nil state has counted already.
		return nil, false, nil
	}
	// Heat counts device-placed layers under STATIC_PLACEMENT alone, so the heat file is complete
	// even when the q8 contract is off. Recorded before the q8 gate.
	hs.recordHeat(layer, picks)
	if !MoEQ8ContractEnabled() {
		return nil, false, nil
	}
	if v41HybridRouteFor(hs.placement, layer, true, true) != v41RouteDeviceQ8 {
		return nil, false, nil
	}
	if hs.deviceSkip[layer] {
		v41HybridCount(v41HybridVarFallback + v41HybridReasonUnpinned)
		return nil, false, nil
	}
	hp := make([]v41HybridPick, len(picks))
	for i, p := range picks {
		hp[i] = v41HybridPick{Expert: p.expert, Weight: p.weight}
	}
	call := v41DeviceQ8Call{
		Layer:  layer,
		Rows:   1,
		K:      len(picks),
		Hidden: m.Cfg.HiddenSize,
		Picks:  hp,
		X:      ffnX,
	}
	if reason := v41DeviceQ8Refusal(hs.device != nil, call); reason != "" {
		v41HybridCount(v41HybridVarFallback + reason)
		return nil, false, nil
	}
	out, err := hs.device.DispatchRoutedQ8(call)
	if err != nil {
		v41HybridCount(v41HybridVarFallback + v41HybridReasonDeviceErr)
		return nil, true, fmt.Errorf("%w: device q8 layer %d: %v", ErrV41HybridRouting, layer, err)
	}
	if len(out) != call.Rows*call.Hidden {
		v41HybridCount(v41HybridVarFallback + v41HybridReasonDeviceErr)
		return nil, true, fmt.Errorf("%w: device q8 layer %d output width %d, want %d",
			ErrV41HybridRouting, layer, len(out), call.Rows*call.Hidden)
	}
	v41HybridCount(v41HybridVarDeviceQ8)
	return out, true, nil
}
