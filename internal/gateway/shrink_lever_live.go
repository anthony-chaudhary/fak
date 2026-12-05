package gateway

import (
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/guardvars"
)

type debugShrinkLeverVars = guardvars.ShrinkLeverVars

func (s *Server) wireRunsShrinkLevers() bool {
	if s == nil {
		return false
	}
	if s.anthropicPassthrough() {
		return true
	}
	_, inKernel := s.planner.(*agent.InKernelPlanner)
	return inKernel
}

func shrinkLeverVars(wireRunsLevers, dualLocal bool, provider string, compactHistoryBudget int, elideStaleReads, deferColdTools bool) *debugShrinkLeverVars {
	configured := []struct {
		token string
		on    bool
	}{
		{guardvars.ShrinkLeverCompactHistoryBudget, compactHistoryBudget > 0},
		{guardvars.ShrinkLeverElideStaleReads, elideStaleReads},
		{guardvars.ShrinkLeverDeferColdTools, deferColdTools},
	}
	block := &debugShrinkLeverVars{WireRunsLevers: wireRunsLevers, Wire: provider, DualLocalRouting: dualLocal}
	for _, l := range configured {
		if !l.on {
			continue
		}
		if wireRunsLevers {
			block.LiveOnWire = append(block.LiveOnWire, l.token)
		} else {
			block.InertOnWire = append(block.InertOnWire, l.token)
		}
	}
	if len(block.LiveOnWire) == 0 && len(block.InertOnWire) == 0 {
		return nil
	}
	if len(block.InertOnWire) > 0 {
		block.Finding = guardvars.FindingShrinkLeverInertOnWire
	}
	return block
}

func (s *Server) dualRoutesLocalModels() bool {
	if s == nil {
		return false
	}
	_, dual := s.planner.(*DualPlanner)
	return dual
}
