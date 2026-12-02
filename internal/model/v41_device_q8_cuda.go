//go:build cuda && cgo

package model

import (
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41_device_q8_cuda.go: the CUDA call site for the device q8 dispatch (ds41-hybrid-serve-20261202,
// W3). One compute.V41Q8CMMIDLayer call per device-placed layer runs every routed pick of the
// call's rows. The device quantizes X under the q8 contract itself. Only this file, built under
// cuda && cgo, reaches the device entry point. The other builds use v41_device_q8_stub.go.

// cudaV41DeviceQ8Dispatcher runs one device layer through a backend stager.
type cudaV41DeviceQ8Dispatcher struct {
	stage v41DeviceQ8Stager
}

// DispatchRoutedQ8 stages the call, runs the layer in one device call, and reads the Rows*Hidden
// sums back. The output is read back once per layer, not per pick.
func (d *cudaV41DeviceQ8Dispatcher) DispatchRoutedQ8(call v41DeviceQ8Call) ([]float32, error) {
	a, err := d.stage.Stage(call)
	if err != nil {
		return nil, err
	}
	if a.Out == nil {
		return nil, fmt.Errorf("%w: device q8 stager returned no output buffer", ErrV41HybridRouting)
	}
	args := compute.V41Q8CLayerArgs{
		Fmt:         compute.V41Q8CFormat(a.Fmt),
		Wg:          a.Wg,
		Wu:          a.Wu,
		Wd:          a.Wd,
		EstrideGU:   a.EstrideGU,
		EstrideD:    a.EstrideD,
		Hidden:      call.Hidden,
		FF:          a.FF,
		K:           call.K,
		T:           call.Rows,
		NExpert:     a.NExpert,
		X:           a.X,
		Ids:         a.Ids,
		PW:          a.PW,
		SwigluLimit: a.SwigluLimit,
		ScratchQD:   a.ScratchQD,
		ScratchQQ:   a.ScratchQQ,
		H:           a.H,
		HQD:         a.HQD,
		HQQ:         a.HQQ,
		Out:         a.Out,
	}
	if err := compute.V41Q8CMMIDLayer(args); err != nil {
		return nil, fmt.Errorf("%w: device q8 layer %d: %v", ErrV41HybridRouting, call.Layer, err)
	}
	return d.stage.Read(a.Out, call.Rows*call.Hidden)
}

// v41NewDeviceQ8Dispatcher returns the CUDA dispatcher over stage, or nil when stage is nil.
// Nil means no device dispatcher, and the hook counts fallback_no_device_dispatcher.
func v41NewDeviceQ8Dispatcher(stage v41DeviceQ8Stager) v41DeviceQ8Dispatcher {
	if stage == nil {
		return nil
	}
	return &cudaV41DeviceQ8Dispatcher{stage: stage}
}
