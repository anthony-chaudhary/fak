package model

type RouteObserver func(layer, tokenPos int, experts []int, gateWeights []float32)

func (m *Model) SetRouteObserver(obs RouteObserver) { m.routeObs = obs }

func (m *Model) RouteObserverSet() bool { return m != nil && m.routeObs != nil }

func (m *Model) emitRouteObserved(layer int, picks []routePick) {
	if m == nil || m.routeObs == nil {
		return
	}
	experts := make([]int, len(picks))
	weights := make([]float32, len(picks))
	for i, pk := range picks {
		experts[i] = pk.expert
		weights[i] = pk.weight
	}
	m.routeObs(layer, m.routePos, experts, weights)
}
