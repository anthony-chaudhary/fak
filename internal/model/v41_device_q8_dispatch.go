package model

import (
	"fmt"
	"sync"
	"unsafe"
)

type v41DeviceQ8Call struct {
	Layer  int
	Rows   int
	K      int
	Hidden int
	Picks  []v41HybridPick
	X      []float32
}

type v41DeviceQ8Dispatcher interface {
	DispatchRoutedQ8(call v41DeviceQ8Call) ([]float32, error)
}

const (
	v41HybridReasonNoDispatcher = "no_device_dispatcher"
	v41HybridReasonBadShape     = "device_bad_shape"
	v41HybridReasonNoPicks      = "device_no_picks"
	v41HybridReasonNonFinite    = "device_nonfinite_weight"
	v41HybridReasonHidden       = "device_hidden_width"
	v41HybridReasonDeviceErr    = "device_error"
)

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

type v41DeviceQ8Args struct {
	Fmt                 int
	Wg, Wu, Wd          unsafe.Pointer
	EstrideGU, EstrideD uintptr
	PtrTables           bool
	FF, NExpert         int
	SwigluLimit         float32
	X, Ids, PW          unsafe.Pointer
	ScratchQD           unsafe.Pointer
	ScratchQQ           unsafe.Pointer
	H, HQD, HQQ, Out    unsafe.Pointer
}

type v41DeviceQ8Stager interface {
	Stage(call v41DeviceQ8Call) (v41DeviceQ8Args, error)
	Read(out unsafe.Pointer, n int) ([]float32, error)
	release()
}

type v41DeviceQ8Launch func(a v41DeviceQ8Args, call v41DeviceQ8Call) error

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

func (m *Model) bindV41DeviceQ8(d v41DeviceQ8Dispatcher) {
	if m == nil || m.v41Hybrid == nil {
		return
	}
	m.v41Hybrid.device = d
}

func (m *Model) v41HybridDeviceRouted(layer int, ffnX []float32, picks []routePick) ([]float32, bool, error) {
	if !MoEStaticPlacementEnabled() {
		return nil, false, nil
	}
	hs := m.v41Hybrid
	if hs == nil || hs.host[layer] {
		// Host-placed layers belong to v41HybridHostRouted; nil state has counted already.
		return nil, false, nil
	}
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
