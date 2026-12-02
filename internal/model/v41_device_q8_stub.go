//go:build !(cuda && cgo)

package model

import "github.com/anthony-chaudhary/fak/internal/compute"

// v41_device_q8_stub.go: non-CUDA builds have no device q8 dispatcher. The hook then counts
// fallback_no_device_dispatcher and keeps the existing route. The CUDA call site is in
// v41_device_q8_cuda.go.
func v41NewDeviceQ8Dispatcher(stage v41DeviceQ8Stager) v41DeviceQ8Dispatcher {
	_ = stage
	return nil
}

// v41NewDeviceQ8Stager returns no device stager on a non-CUDA build: the device tables and arenas
// need the CUDA backend. A nil stager leaves every device layer on the existing route.
func v41NewDeviceQ8Stager(m *Model, be compute.Backend, ring *pagedRing, layers []int) (v41DeviceQ8Stager, error) {
	_, _, _, _ = m, be, ring, layers
	return nil, nil
}
