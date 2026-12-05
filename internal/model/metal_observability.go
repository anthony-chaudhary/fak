package model

import "sync/atomic"

const metalFallbackRoutes = len(metalFallbackRouteOrder)

// metalLiveState is the lock-free live routing tally for one *Model.
type metalLiveState struct {
	fallbacks [metalFallbackRoutes]atomic.Int64
	// total counts every recorded CPU fallback across all routes.
	total          atomic.Int64
	q8Resident     atomic.Int64
	q6kResident    atomic.Int64
	residencyKnown atomic.Bool
}

func (m *Model) metalLive() *metalLiveState {
	if m == nil {
		return nil
	}
	if m.metalObs == nil {
		m.metalObs = &metalLiveState{}
	}
	return m.metalObs
}

func (m *Model) recordMetalFallbackLive(route MetalFallbackRoute) {
	st := m.metalLive()
	if st == nil {
		return
	}
	if idx, ok := metalFallbackRouteIndex(route); ok {
		st.fallbacks[idx].Add(1)
	}
	st.total.Add(1)
}

// noteMetalResidency records the latest observed device-resident Q8/Q6_K weight counts.
func (m *Model) noteMetalResidency(q6k, q8 int) {
	st := m.metalLive()
	if st == nil {
		return
	}
	st.q6kResident.Store(int64(q6k))
	st.q8Resident.Store(int64(q8))
	st.residencyKnown.Store(true)
}

type MetalFallbackSnapshot struct {
	Total    int            `json:"total"`
	ByRoute  map[string]int `json:"by_route,omitempty"`
	Observed bool           `json:"observed"`
}

func (m *Model) MetalFallbackSnapshot() MetalFallbackSnapshot {
	st := m.metalLive()
	if st == nil {
		return MetalFallbackSnapshot{}
	}
	snap := MetalFallbackSnapshot{
		Total:    int(st.total.Load()),
		ByRoute:  map[string]int{},
		Observed: st.total.Load() != 0 || st.residencyKnown.Load(),
	}
	for i := 0; i < metalFallbackRoutes; i++ {
		if n := int(st.fallbacks[i].Load()); n != 0 {
			snap.ByRoute[metalFallbackRouteByIndex(i)] += n
		}
	}
	return snap
}

func (m *Model) MetalResidencySnapshot() (q6kResident, q8Resident int, known bool) {
	st := m.metalLive()
	if st == nil {
		return 0, 0, false
	}
	return int(st.q6kResident.Load()), int(st.q8Resident.Load()), st.residencyKnown.Load()
}

func (m *Model) RefreshMetalResidency() (q6kResident, q8Resident int) {
	q6kResident, q8Resident = liveMetalWeightCounts()
	m.noteMetalResidency(q6kResident, q8Resident)
	return q6kResident, q8Resident
}
