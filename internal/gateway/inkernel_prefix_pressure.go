package gateway

import "github.com/anthony-chaudhary/fak/internal/agent"

func (s *Server) InKernelKVPrefixPressureSource() agent.KVPrefixPressureSource {
	if s == nil {
		return nil
	}
	planner, ok := s.planner.(*agent.InKernelPlanner)
	if !ok {
		return nil
	}
	return planner
}
