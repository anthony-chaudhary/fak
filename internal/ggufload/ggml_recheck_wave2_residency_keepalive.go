package ggufload

import "time"

const DefaultResidencyKeepAlive = 180 * time.Second

// ResidencyKeepAliveState tracks whether resident weight/KV sets should be
// refreshed by the keep-alive heartbeat or allowed to release after idle.
type ResidencyKeepAliveState struct {
	KeepAlive   time.Duration
	LastCompute time.Time
}

// Refresh records a graph compute timestamp.
func (s *ResidencyKeepAliveState) Refresh(now time.Time) {
	s.LastCompute = now
}

// ShouldKeepResident returns true if now is within KeepAlive of LastCompute.
func (s *ResidencyKeepAliveState) ShouldKeepResident(now time.Time) bool {
	if s.LastCompute.IsZero() {
		return false
	}
	ka := s.KeepAlive
	if ka <= 0 {
		ka = DefaultResidencyKeepAlive
	}
	return now.Sub(s.LastCompute) <= ka
}
