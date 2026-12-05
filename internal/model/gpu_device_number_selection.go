package model

import (
	"fmt"
	"os"
	"strconv"
	"strings"
)

const EnvGPUDevice = "FAK_GPU_DEVICE"

type GPUDeviceSelection struct {
	Raw   string
	Index int
	All   bool
	Unset bool
}

func ParseGPUDeviceSelection(raw string) (GPUDeviceSelection, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return GPUDeviceSelection{
			Raw:   raw,
			Index: 0,
			Unset: true,
		}, nil
	}
	if strings.EqualFold(trimmed, "all") {
		return GPUDeviceSelection{
			Raw: raw,
			All: true,
		}, nil
	}
	idx, err := strconv.Atoi(trimmed)
	if err != nil {
		return GPUDeviceSelection{}, fmt.Errorf("invalid %s value %q: must be a non-negative integer or \"all\"", EnvGPUDevice, trimmed)
	}
	if idx < 0 {
		return GPUDeviceSelection{}, fmt.Errorf("invalid %s value %d: device index must be non-negative", EnvGPUDevice, idx)
	}
	return GPUDeviceSelection{
		Raw:   raw,
		Index: idx,
	}, nil
}

// ValidateGPUDeviceSelection checks a parsed selection against the available device count.
func ValidateGPUDeviceSelection(sel GPUDeviceSelection, availableDevices int) error {
	if availableDevices <= 0 {
		return fmt.Errorf("no GPU devices available (count=%d)", availableDevices)
	}
	if sel.All {
		return nil
	}
	if sel.Index < 0 || sel.Index >= availableDevices {
		return fmt.Errorf("selected GPU device index %d out of range [0, %d)", sel.Index, availableDevices)
	}
	return nil
}

// SelectedDeviceIndices returns the concrete device indices for a validated selection.
func SelectedDeviceIndices(sel GPUDeviceSelection, availableDevices int) ([]int, error) {
	if err := ValidateGPUDeviceSelection(sel, availableDevices); err != nil {
		return nil, err
	}
	if sel.All {
		indices := make([]int, availableDevices)
		for i := range indices {
			indices[i] = i
		}
		return indices, nil
	}
	return []int{sel.Index}, nil
}

func SelectGPUDeviceFromEnv(getenv func(string) string, availableDevices int) (GPUDeviceSelection, error) {
	if getenv == nil {
		getenv = os.Getenv
	}
	sel, err := ParseGPUDeviceSelection(getenv(EnvGPUDevice))
	if err != nil {
		return GPUDeviceSelection{}, err
	}
	if err := ValidateGPUDeviceSelection(sel, availableDevices); err != nil {
		return GPUDeviceSelection{}, err
	}
	return sel, nil
}
