package model

import "github.com/anthony-chaudhary/fak/internal/expertaccess"

type ExpertHotSetAdvisor struct {
	l *ExpertHotSetLearner
}

func NewExpertHotSetAdvisor(budget int, hysteresis float64) *ExpertHotSetAdvisor {
	return &ExpertHotSetAdvisor{l: NewExpertHotSetLearner(budget, hysteresis)}
}

func (a *ExpertHotSetAdvisor) Learner() *ExpertHotSetLearner {
	if a == nil {
		return nil
	}
	return a.l
}

func (a *ExpertHotSetAdvisor) Observe(layer, expert int) {
	if a == nil || a.l == nil {
		return
	}
	a.l.Observe(layer, expert)
}

// ObserveTrace folds one recorded routed-expert window into the heat.
func (a *ExpertHotSetAdvisor) ObserveTrace(t ExpertAccessTrace) {
	if a == nil || a.l == nil {
		return
	}
	a.l.ObserveTrace(t)
}

func (a *ExpertHotSetAdvisor) Absorb(h *ExpertUsageHistogram) {
	if a == nil || a.l == nil {
		return
	}
	a.l.absorb(h)
}

func (a *ExpertHotSetAdvisor) Learn() []ExpertHotSetSwap {
	if a == nil || a.l == nil {
		return nil
	}
	return a.l.Learn()
}

// Heat returns the accumulated activation heat for (layer, expert); 0 for a never-observed unit.
func (a *ExpertHotSetAdvisor) Heat(layer, expert int) float64 {
	if a == nil || a.l == nil {
		return 0
	}
	return a.l.heat.Count(layer, expert)
}

func (a *ExpertHotSetAdvisor) Admit(chHeat, vHeat float64) bool {
	if a == nil || a.l == nil {
		return false
	}
	m := a.l.margin()
	return chHeat > vHeat+vHeat*m+hotSetMarginAbs
}

func (a *ExpertHotSetAdvisor) HotSet() []expertaccess.Access {
	if a == nil || a.l == nil {
		return nil
	}
	units := a.l.HotSet()
	out := make([]expertaccess.Access, len(units))
	for i, u := range units {
		out[i] = expertaccess.Access{Layer: u.Layer, Expert: u.Expert}
	}
	return out
}

func (a *ExpertHotSetAdvisor) ObservedCount() int {
	if a == nil || a.l == nil {
		return 0
	}
	return a.l.heat.Len()
}

func (a *ExpertHotSetAdvisor) MarkResident(layer, expert int) {
	if a == nil || a.l == nil {
		return
	}
	a.l.MarkResident(layer, expert)
}

func (a *ExpertHotSetAdvisor) ClearResident(layer, expert int) {
	if a == nil || a.l == nil {
		return
	}
	a.l.ClearResident(layer, expert)
}
