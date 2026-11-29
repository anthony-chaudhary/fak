// SPDX-License-Identifier: Apache-2.0

package modelloadplan

import (
	"errors"
	"fmt"
)

// ErrNoDeviceFits indicates a module or atomic group exceeds every device's remaining budget.
var ErrNoDeviceFits = errors.New("modelloadplan: no device fits module group")

// DeviceBudget describes one target device's capacity in bytes.
type DeviceBudget struct {
	ID       string
	MaxBytes uint64
}

// ModuleUnit describes a layer or atomic no-split module group to place.
type ModuleUnit struct {
	Name        string
	Bytes       uint64
	NoSplit     bool
	TiedGroupID string
}

// DeviceAssignment records the chosen device for a module unit and whether
// its allocation was deduplicated against an earlier tied-weight unit.
type DeviceAssignment struct {
	UnitName     string
	DeviceID     string
	ChargedBytes uint64
	Deduplicated bool
}

// TiedWeightMap tracks canonical device allocations for tied weight groups so
// shared parameters are only charged once per device.
type TiedWeightMap struct {
	allocs map[string]string
}

// NewTiedWeightMap constructs an empty tied-weight deduplication table.
func NewTiedWeightMap() *TiedWeightMap {
	return &TiedWeightMap{allocs: make(map[string]string)}
}

// Resolve returns the existing device ID for tiedGroupID if already placed, or
// records deviceID as the canonical owner when first seen.
func (m *TiedWeightMap) Resolve(tiedGroupID, deviceID string) (owner string, reused bool) {
	if tiedGroupID == "" {
		return deviceID, false
	}
	if prev, ok := m.allocs[tiedGroupID]; ok {
		return prev, true
	}
	m.allocs[tiedGroupID] = deviceID
	return deviceID, false
}

// InferAutoDeviceMap greedily assigns ordered module units to devices under MaxBytes
// while preserving tied-weight deduplication and atomic no-split units.
func InferAutoDeviceMap(devices []DeviceBudget, units []ModuleUnit) ([]DeviceAssignment, error) {
	if len(devices) == 0 {
		return nil, errors.New("modelloadplan: at least one device budget is required")
	}
	used := make([]uint64, len(devices))
	devIdxByID := make(map[string]int, len(devices))
	for i, d := range devices {
		if d.ID == "" {
			return nil, fmt.Errorf("modelloadplan: device at index %d has empty ID", i)
		}
		if _, dup := devIdxByID[d.ID]; dup {
			return nil, fmt.Errorf("modelloadplan: duplicate device ID %q", d.ID)
		}
		devIdxByID[d.ID] = i
	}

	tied := NewTiedWeightMap()
	assignments := make([]DeviceAssignment, 0, len(units))
	curDev := 0

	for _, u := range units {
		if u.Name == "" {
			return nil, errors.New("modelloadplan: module unit name is required")
		}
		if u.TiedGroupID != "" {
			if owner, reused := tied.Resolve(u.TiedGroupID, ""); reused {
				assignments = append(assignments, DeviceAssignment{
					UnitName:     u.Name,
					DeviceID:     owner,
					ChargedBytes: 0,
					Deduplicated: true,
				})
				continue
			}
		}

		placed := false
		for curDev < len(devices) {
			rem := uint64(0)
			if devices[curDev].MaxBytes >= used[curDev] {
				rem = devices[curDev].MaxBytes - used[curDev]
			}
			if u.Bytes <= rem {
				used[curDev] += u.Bytes
				devID := devices[curDev].ID
				if u.TiedGroupID != "" {
					tied.allocs[u.TiedGroupID] = devID
				}
				assignments = append(assignments, DeviceAssignment{
					UnitName:     u.Name,
					DeviceID:     devID,
					ChargedBytes: u.Bytes,
					Deduplicated: false,
				})
				placed = true
				break
			}
			curDev++
		}
		if !placed {
			return nil, fmt.Errorf("%w: unit %q (%d bytes, no_split=%v)", ErrNoDeviceFits, u.Name, u.Bytes, u.NoSplit)
		}
	}
	return assignments, nil
}
