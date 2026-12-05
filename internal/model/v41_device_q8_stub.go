//go:build !(cuda && cgo)

package model

import "github.com/anthony-chaudhary/fak/internal/compute"

func v41NewDeviceQ8Dispatcher(stage v41DeviceQ8Stager) v41DeviceQ8Dispatcher {
	_ = stage
	return nil
}

func v41NewDeviceQ8Stager(m *Model, be compute.Backend, ring *pagedRing, layers []int) (v41DeviceQ8Stager, error) {
	_, _, _, _ = m, be, ring, layers
	return nil, nil
}
