package model

import (
	"errors"
	"strings"
)

func routedExpertIdentity(name string) (layer, expert int, ok bool) {
	if !isRoutedExpertWeight(name) {
		return 0, 0, false
	}
	layer, ok = expertLayerIndex(name)
	if !ok {
		return 0, 0, false
	}
	seg := ".mlp.experts."
	i := strings.Index(name, seg)
	if i < 0 {
		seg = ".ffn.experts."
		i = strings.Index(name, seg)
	}
	if i < 0 {
		return 0, 0, false
	}
	rest := name[i+len(seg):]
	j := strings.IndexByte(rest, '.')
	if j <= 0 || j > 9 { // >9 digits is not an expert ordinal; refuse rather than overflow
		return 0, 0, false
	}
	for k := 0; k < j; k++ {
		c := rest[k]
		if c < '0' || c > '9' {
			return 0, 0, false
		}
		expert = expert*10 + int(c-'0')
	}
	return layer, expert, true
}

func (s *Session) expertPinsEnabled() bool {
	return s != nil && (s.ExpertPinBudget > 0 || s.ExpertUsagePath != "")
}

func (s *Session) warmStartExpertPins(r *pagedRing) {
	if s == nil || r == nil || !s.expertPinsEnabled() {
		return
	}
	hist := NewExpertUsageHistogram()
	if s.ExpertUsagePath != "" {
		loaded, err := LoadExpertUsageHistogram(s.ExpertUsagePath)
		if err != nil {
			s.expertPinErr = err
		} else {
			hist = loaded
		}
	}
	r.WarmStartPins(hist, s.ExpertPinBudget)
	r.turn = NewExpertUsageHistogram()
	if s.ExpertHotSetHysteresis > 0 {
		r.hotSet = NewExpertHotSetLearner(s.ExpertPinBudget, s.ExpertHotSetHysteresis)
	}
}

func (r *pagedRing) observeExpert(layer, expert int) {
	if r == nil || r.turn == nil {
		return
	}
	r.turn.Observe(layer, expert, 1)
}

func (p *ExpertPinSet) fillPins() []ExpertPinSwap {
	if p == nil || p.budget <= 0 || len(p.pinned) >= p.budget {
		return nil
	}
	var added []ExpertPinSwap
	for _, k := range p.unpinnedByHeatDesc() {
		if len(p.pinned) >= p.budget {
			break
		}
		heat := p.heat.Count(k.layer, k.expert)
		if heat <= 0 {
			break // ranked hottest-first, so the first cold candidate ends the fill
		}
		p.pinned[k] = true
		added = append(added, ExpertPinSwap{
			OutLayer: -1, OutExpert: -1, // filled a free slot; nothing was displaced
			InLayer: k.layer, InExpert: k.expert, InHeat: heat,
		})
	}
	return added
}

func (s *Session) ExpertRingEndTurn(decay float64, maxSwaps int) (swaps []ExpertPinSwap, err error) {
	scope := s.beginBackendExecution()
	defer scope.finishError(&err)
	return s.expertRingEndTurnOwned(decay, maxSwaps)
}

func (s *Session) expertRingEndTurnOwned(decay float64, maxSwaps int) ([]ExpertPinSwap, error) {
	if s == nil || s.expertRing == nil || s.expertRing.pins == nil {
		return nil, nil
	}
	r := s.expertRing
	done := s.ringEnter(r)
	defer done()
	turn := r.turn
	swaps := r.RepinPass(turn, decay, maxSwaps)
	swaps = append(swaps, r.pins.fillPins()...)
	if r.hotSet != nil {
		r.hotSet.absorb(turn)
		r.pins.applyHotSetSwaps(r.hotSet.Learn())
	}
	r.turn = NewExpertUsageHistogram()

	var dumpErr error
	if s.ExpertUsagePath != "" {
		dumpErr = r.pins.heat.Persist(s.ExpertUsagePath)
	}
	warmErr := s.expertPinErr
	s.expertPinErr = nil
	return swaps, errors.Join(warmErr, dumpErr)
}
