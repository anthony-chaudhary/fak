//go:build !(cuda && cgo)

package model

// v41_device_q8_stub.go: non-CUDA builds have no device q8 dispatcher. The hook then counts
// fallback_no_device_dispatcher and keeps the existing route. The CUDA call site is in
// v41_device_q8_cuda.go.
func v41NewDeviceQ8Dispatcher(stage v41DeviceQ8Stager) v41DeviceQ8Dispatcher {
	_ = stage
	return nil
}
