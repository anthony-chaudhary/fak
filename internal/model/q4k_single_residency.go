package model

import "github.com/anthony-chaudhary/fak/internal/compute"

func q4kHostCopyReleasable(s *Session, name string, qt *q4kTensor, uploadOK bool) bool {
	if s == nil || qt == nil || !uploadOK {
		return false
	}
	mode := compute.Q4KSingleResidencyModeFromEnv()
	if mode == compute.Q4KSingleResidencyOff {
		return false
	}
	if !s.useHALQ4KWeights() {
		return false
	}
	if qt.lazy != nil {
		return false
	}
	tier := s.Backend.Tier()
	if compute.Q4KSingleResidencyRelease(tier, true) {
		return true
	}
	deviceMemory := s.Backend.Caps().DeviceMemory
	if !compute.Q4KSingleResidencyReleaseMode(tier, deviceMemory, mode) {
		return false
	}
	return q4kDiscreteHostCopyReleasable(s, name)
}

func q4kDiscreteHostCopyReleasable(s *Session, name string) bool {
	if isRoutedExpertWeight(name) || s.M == nil {
		return false
	}
	return s.M.immutableDeviceWeights(s.Backend) != nil
}
