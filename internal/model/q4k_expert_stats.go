package model

type Q4KExpertStats struct {
	RoutedExperts              int64 `json:"routed_experts"`
	MetalFusedQ6KDownExperts   int64 `json:"metal_fused_q6k_down_experts"`
	MetalFusedQ6KDownBatches   int64 `json:"metal_fused_q6k_down_batches"`
	MetalFusedQ6KDownFallbacks int64 `json:"metal_fused_q6k_down_fallbacks"`

	RoutedExpertsDeviceHAL int64 `json:"routed_experts_device_hal"`
	RoutedExpertsOffHAL    int64 `json:"routed_experts_off_hal"`
}

func (s Q4KExpertStats) RoutedExpertDeviceHALFraction() float64 {
	total := s.RoutedExpertsDeviceHAL + s.RoutedExpertsOffHAL
	if total == 0 {
		return 0
	}
	return float64(s.RoutedExpertsDeviceHAL) / float64(total)
}

func (s Q4KExpertStats) MetalFusedQ6KDownFraction() float64 {
	if s.RoutedExperts == 0 {
		return 0
	}
	return float64(s.MetalFusedQ6KDownExperts) / float64(s.RoutedExperts)
}

// Q4KExpertStats returns a copy of this session's resident-Q4_K expert counters.
func (s *Session) Q4KExpertStats() Q4KExpertStats {
	if s == nil {
		return Q4KExpertStats{}
	}
	return s.q4kExpertStats
}

func (s *Session) ResetQ4KExpertStats() {
	if s == nil {
		return
	}
	s.q4kExpertStats = Q4KExpertStats{}
}

func (s *Session) recordQ4KExpertRoute(n int) {
	if s == nil || n <= 0 {
		return
	}
	s.q4kExpertStats.RoutedExperts += int64(n)
}

func (s *Session) recordMetalFusedQ6KDownExperts(n int, batched bool) {
	if s == nil || n <= 0 {
		return
	}
	s.q4kExpertStats.MetalFusedQ6KDownExperts += int64(n)
	if batched {
		s.q4kExpertStats.MetalFusedQ6KDownBatches++
	}
}

func (s *Session) recordRoutedExpertDeviceHAL(n int) {
	if s == nil || n <= 0 {
		return
	}
	s.q4kExpertStats.RoutedExpertsDeviceHAL += int64(n)
}

func (s *Session) recordRoutedExpertOffHAL(n int) {
	if s == nil || n <= 0 {
		return
	}
	s.q4kExpertStats.RoutedExpertsOffHAL += int64(n)
}

func (s *Session) recordMetalFusedQ6KDownFallback(n int) {
	if s == nil || n <= 0 {
		return
	}
	s.q4kExpertStats.MetalFusedQ6KDownFallbacks += int64(n)
}
