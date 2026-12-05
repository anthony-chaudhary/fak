package model

import "sort"

const DefaultExpertHotSetHysteresis = 0.25

const hotSetMarginAbs = 4.0

type ExpertHotSetSwap struct {
	OutLayer, OutExpert int     // the currently committed coldest unit displaced, or -1,-1 on a fill
	InLayer, InExpert   int     // the challenger admitted
	OutHeat, InHeat     float64 // their heats at the decision
}

type ExpertHotSetLearner struct {
	// budget is how many (layer,expert) units the committed hot-set holds. <= 0 makes Learn a no-op.
	budget     int
	hysteresis float64
	heat       *ExpertUsageHistogram
	current    map[expertUsageKey]bool
	resident   map[expertUsageKey]bool
	priorRank  map[expertUsageKey]int
}

func NewExpertHotSetLearner(budget int, hysteresis float64) *ExpertHotSetLearner {
	return &ExpertHotSetLearner{
		budget:     budget,
		hysteresis: hysteresis,
		heat:       NewExpertUsageHistogram(),
		current:    map[expertUsageKey]bool{},
	}
}

func (l *ExpertHotSetLearner) margin() float64 {
	if l == nil || l.hysteresis <= 0 {
		return DefaultExpertHotSetHysteresis
	}
	return l.hysteresis
}

func (l *ExpertHotSetLearner) Observe(layer, expert int) {
	if l == nil || l.heat == nil || layer < 0 || expert < 0 {
		return
	}
	l.heat.Observe(layer, expert, 1)
}

func (l *ExpertHotSetLearner) ObserveTrace(t ExpertAccessTrace) {
	if l == nil || l.heat == nil {
		return
	}
	l.heat.ObserveTrace(t)
}

func (l *ExpertHotSetLearner) absorb(h *ExpertUsageHistogram) {
	if l == nil || l.heat == nil || h == nil {
		return
	}
	l.heat.Add(h)
}

func (l *ExpertHotSetLearner) MarkResident(layer, expert int) {
	if l == nil || layer < 0 || expert < 0 {
		return
	}
	if l.resident == nil {
		l.resident = map[expertUsageKey]bool{}
	}
	l.resident[expertUsageKey{layer, expert}] = true
}

func (l *ExpertHotSetLearner) ClearResident(layer, expert int) {
	if l == nil || l.resident == nil || layer < 0 || expert < 0 {
		return
	}
	delete(l.resident, expertUsageKey{layer, expert})
}

func (l *ExpertHotSetLearner) LoadWarmStartProfile(profile []ExpertUsageCount) {
	if l == nil || len(profile) == 0 {
		return
	}
	for r, p := range profile {
		if p.Layer < 0 || p.Expert < 0 {
			continue
		}
		k := expertUsageKey{p.Layer, p.Expert}
		if _, ok := l.priorRank[k]; ok {
			continue // first occurrence already fixed this unit's rank
		}
		if l.priorRank == nil {
			l.priorRank = map[expertUsageKey]int{}
		}
		l.priorRank[k] = r
	}
}

func expertUnitLess(a, b ExpertUsageCount, resident map[expertUsageKey]bool, priorRank map[expertUsageKey]int) bool {
	ka, kb := expertUsageKey{a.Layer, a.Expert}, expertUsageKey{b.Layer, b.Expert}
	if ra, rb := resident[ka], resident[kb]; ra != rb {
		return ra // resident experts first
	}
	if a.Count != b.Count {
		return a.Count > b.Count // routing-frequency heat descending
	}
	pa, oka := priorRank[ka]
	pb, okb := priorRank[kb]
	switch {
	case oka && !okb:
		return true // a ranked profile entry beats an unranked one
	case !oka && okb:
		return false
	case oka && okb && pa != pb:
		return pa < pb // earlier profile rank first
	}
	if a.Layer != b.Layer {
		return a.Layer < b.Layer
	}
	return a.Expert < b.Expert
}

func (l *ExpertHotSetLearner) rankedObserved() []ExpertUsageCount {
	ranked := l.heat.sortedCounts()
	sort.Slice(ranked, func(i, j int) bool {
		return expertUnitLess(ranked[i], ranked[j], l.resident, l.priorRank)
	})
	return ranked
}

func (l *ExpertHotSetLearner) Learn() []ExpertHotSetSwap {
	if l == nil || l.heat == nil || l.budget <= 0 {
		return nil
	}
	ranked := l.rankedObserved() // ported rank_learned_profile order over the observed population
	if len(ranked) == 0 {
		return nil
	}
	var swaps []ExpertHotSetSwap
	// Fuel-bounded: at most len(ranked) fills then at most len(ranked) distinct displacements.
	for fuel := 0; fuel <= l.budget+len(ranked); fuel++ {
		if len(l.current) < l.budget {
			challenger, ok := l.hottestUncommitted(ranked)
			if !ok {
				break // no observed unit left to admit
			}
			l.current[expertUsageKey{challenger.Layer, challenger.Expert}] = true
			swaps = append(swaps, ExpertHotSetSwap{
				OutLayer: -1, OutExpert: -1, // filled a free slot; nothing was displaced
				InLayer: challenger.Layer, InExpert: challenger.Expert, InHeat: challenger.Count,
			})
			continue
		}
		cold, coldHeat, ok := l.coldestCommitted()
		if !ok {
			break
		}
		challenger, ok := l.hottestUncommitted(ranked)
		if !ok {
			break
		}
		if challenger.Count <= coldHeat+coldHeat*l.margin()+hotSetMarginAbs {
			break // inside the hysteresis band: the incumbent stays, and nothing hotter is waiting
		}
		delete(l.current, cold)
		l.current[expertUsageKey{challenger.Layer, challenger.Expert}] = true
		swaps = append(swaps, ExpertHotSetSwap{
			OutLayer: cold.layer, OutExpert: cold.expert, OutHeat: coldHeat,
			InLayer: challenger.Layer, InExpert: challenger.Expert, InHeat: challenger.Count,
		})
	}
	return swaps
}

func (l *ExpertHotSetLearner) hottestUncommitted(ranked []ExpertUsageCount) (ExpertUsageCount, bool) {
	for _, c := range ranked {
		if !l.current[expertUsageKey{c.Layer, c.Expert}] {
			return c, true
		}
	}
	return ExpertUsageCount{}, false
}

func (l *ExpertHotSetLearner) coldestCommitted() (expertUsageKey, float64, bool) {
	var (
		cold     ExpertUsageCount
		coldHeat float64
		found    bool
	)
	for k := range l.current {
		h := l.heat.Count(k.layer, k.expert)
		cand := ExpertUsageCount{Layer: k.layer, Expert: k.expert, Count: h}
		if !found || expertUnitLess(cold, cand, l.resident, l.priorRank) {
			cold, coldHeat, found = cand, h, true
		}
	}
	if !found {
		return expertUsageKey{}, 0, false
	}
	return expertUsageKey{cold.Layer, cold.Expert}, coldHeat, true
}

func (l *ExpertHotSetLearner) HotSet() []ExpertUsageCount {
	if l == nil || l.heat == nil {
		return nil
	}
	out := make([]ExpertUsageCount, 0, len(l.current))
	for k := range l.current {
		out = append(out, ExpertUsageCount{Layer: k.layer, Expert: k.expert, Count: l.heat.Count(k.layer, k.expert)})
	}
	sort.Slice(out, func(i, j int) bool {
		return expertUnitLess(out[i], out[j], l.resident, l.priorRank)
	})
	return out
}

func (l *ExpertHotSetLearner) SeedPins(p *ExpertPinSet) {
	if l == nil || p == nil || l.heat == nil {
		return
	}
	if p.pinned == nil {
		p.pinned = map[expertUsageKey]bool{}
	}
	if p.heat == nil {
		p.heat = NewExpertUsageHistogram()
	}
	p.heat.Add(l.heat)
	for k := range l.current {
		p.pinned[k] = true
	}
}

func (p *ExpertPinSet) applyHotSetSwaps(swaps []ExpertHotSetSwap) {
	if p == nil || len(swaps) == 0 {
		return
	}
	if p.pinned == nil {
		p.pinned = map[expertUsageKey]bool{}
	}
	if p.heat == nil {
		p.heat = NewExpertUsageHistogram()
	}
	for _, sw := range swaps {
		if sw.OutLayer >= 0 {
			delete(p.pinned, expertUsageKey{sw.OutLayer, sw.OutExpert})
		} else if p.budget > 0 && len(p.pinned) >= p.budget {
			continue
		}
		k := expertUsageKey{sw.InLayer, sw.InExpert}
		p.pinned[k] = true
		if p.heat.Count(sw.InLayer, sw.InExpert) <= 0 && sw.InHeat > 0 {
			p.heat.Observe(sw.InLayer, sw.InExpert, sw.InHeat)
		}
	}
}
