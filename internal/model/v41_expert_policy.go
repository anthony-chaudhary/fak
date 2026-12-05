package model

import "sort"

type V41LayerExpertHistogram struct {
	Layer      int     `json:"layer"`
	NumExperts int     `json:"num_experts"`
	Counts     []int64 `json:"counts"`
	Touches    int64   `json:"touches"`
	Unsized    int64   `json:"unsized"`
}

func (h V41LayerExpertHistogram) TopExperts(budget int) []int {
	if budget <= 0 || len(h.Counts) == 0 {
		return nil
	}
	idx := make([]int, 0, len(h.Counts))
	for e, c := range h.Counts {
		if c > 0 {
			idx = append(idx, e)
		}
	}
	sort.Slice(idx, func(a, b int) bool {
		if h.Counts[idx[a]] != h.Counts[idx[b]] {
			return h.Counts[idx[a]] > h.Counts[idx[b]]
		}
		return idx[a] < idx[b]
	})
	if budget > len(idx) {
		budget = len(idx)
	}
	return idx[:budget]
}

type V41ExpertTraceGenerator struct {
	trace      ExpertAccessTrace
	numExperts int
	emitted    map[int]bool
	order      []int
	cursor     int
}

func NewV41ExpertTraceGenerator(trace ExpertAccessTrace, numExperts int) *V41ExpertTraceGenerator {
	layers := map[int]bool{}
	maxExpert := -1
	for _, ev := range trace.Events {
		if ev.Layer < 0 || ev.Expert < 0 {
			continue
		}
		layers[ev.Layer] = true
		if ev.Expert > maxExpert {
			maxExpert = ev.Expert
		}
	}
	if numExperts <= 0 {
		numExperts = maxExpert + 1
	}
	order := make([]int, 0, len(layers))
	for l := range layers {
		order = append(order, l)
	}
	sort.Ints(order)
	return &V41ExpertTraceGenerator{
		trace: trace, numExperts: numExperts, emitted: map[int]bool{}, order: order,
	}
}

func (g *V41ExpertTraceGenerator) Progress() (emitted, remaining int) {
	if g == nil {
		return 0, 0
	}
	return g.cursor, len(g.order) - g.cursor
}

func (g *V41ExpertTraceGenerator) Next() (V41LayerExpertHistogram, bool) {
	if g == nil || g.cursor >= len(g.order) {
		return V41LayerExpertHistogram{}, false
	}
	layer := g.order[g.cursor]
	g.cursor++
	h := V41LayerExpertHistogram{Layer: layer, NumExperts: g.numExperts, Counts: make([]int64, g.numExperts)}
	for _, ev := range g.trace.Events {
		if ev.Layer != layer {
			continue
		}
		if ev.Expert < 0 || ev.Expert >= g.numExperts {
			continue
		}
		h.Counts[ev.Expert]++
		h.Touches++
	}
	h.Unsized = int64(g.trace.UnsizedTouches)
	g.emitted[layer] = true
	return h, true
}

// Reset rewinds the generator to the first layer, so a resumed run re-emits from the start.
func (g *V41ExpertTraceGenerator) Reset() {
	if g == nil {
		return
	}
	g.cursor = 0
	g.emitted = map[int]bool{}
}

func V41ExpertWarmStartPlan(trace ExpertAccessTrace, budget int) []V41LayerExpertHistogram {
	if budget <= 0 {
		return nil
	}
	g := NewV41ExpertTraceGenerator(trace, 0)
	plan := make([]V41LayerExpertHistogram, 0, len(g.order))
	for {
		h, ok := g.Next()
		if !ok {
			break
		}
		if len(h.TopExperts(budget)) == 0 {
			continue
		}
		plan = append(plan, h)
	}
	return plan
}
