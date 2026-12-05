package gateway

import (
	"sort"
	"sync"
	"time"
)

type ProgressRegistry struct {
	mu sync.Mutex
	hb map[uint64]*heartbeatConfig
}

func (m *gatewayMetrics) RegisterProgress(id uint64, hb *heartbeatConfig) {
	if m == nil || id == 0 || hb == nil {
		return
	}
	m.progressReg.mu.Lock()
	if m.progressReg.hb == nil {
		m.progressReg.hb = map[uint64]*heartbeatConfig{}
	}
	m.progressReg.hb[id] = hb
	m.progressReg.mu.Unlock()
}

func (m *gatewayMetrics) UnregisterProgress(id uint64) {
	if m == nil || id == 0 {
		return
	}
	m.progressReg.mu.Lock()
	delete(m.progressReg.hb, id)
	m.progressReg.mu.Unlock()
}

func (m *gatewayMetrics) ProgressFor(id uint64) (*heartbeatConfig, bool) {
	if m == nil || id == 0 {
		return nil, false
	}
	m.progressReg.mu.Lock()
	hb, ok := m.progressReg.hb[id]
	m.progressReg.mu.Unlock()
	return hb, ok
}

func (m *gatewayMetrics) beginInflight(route string, start time.Time) uint64 {
	if m == nil {
		return 0
	}
	m.inflightMu.Lock()
	m.inflightSeq++
	id := m.inflightSeq
	m.inflightReq[id] = inflightEntry{route: route, start: start}
	m.inflightMu.Unlock()
	return id
}

func (m *gatewayMetrics) endInflight(id uint64) {
	if m == nil || id == 0 {
		return
	}
	m.inflightMu.Lock()
	delete(m.inflightReq, id)
	m.inflightMu.Unlock()
	m.UnregisterProgress(id)
}

func (m *gatewayMetrics) SetInflightProgress(id uint64, pref, dec uint64) {
	if m == nil || id == 0 {
		return
	}
	now := time.Now().UnixNano()
	m.inflightMu.Lock()
	if e, ok := m.inflightReq[id]; ok {
		e.prefProg = pref
		e.decProg = dec
		e.touched = now
		if pref > 0 {
			e.prefTouched = now
		}
		if dec > 0 {
			e.decTouched = now
		}
		m.inflightReq[id] = e
	}
	m.inflightMu.Unlock()
}

func (m *gatewayMetrics) TouchInflightProgress(id uint64) {
	if m == nil || id == 0 {
		return
	}
	now := time.Now().UnixNano()
	m.inflightMu.Lock()
	if e, ok := m.inflightReq[id]; ok {
		e.touched = now
		e.prefTouched = now
		e.decTouched = now
		m.inflightReq[id] = e
	}
	m.inflightMu.Unlock()
}

type RequestSnapshot struct {
	ID uint64 `json:"id"`
	// Route is the metrics label (routeForMetrics), not a raw URL.
	Route             string `json:"route"`
	State             string `json:"state"`
	StartAgeMs        int64  `json:"start_age_ms"`
	PrefProg          uint64 `json:"prefill_progress,omitempty"`
	DecProg           uint64 `json:"decode_progress,omitempty"`
	TouchedUnixNanos  int64  `json:"last_progress_unix_nanos,omitempty"`
	LastProgressAgeMs *int64 `json:"last_progress_age_ms,omitempty"`
	PrefillChunks     uint64 `json:"prefill_chunks,omitempty"`
	DecodeChunks      uint64 `json:"decode_chunks,omitempty"`
	LastPrefillAgeMs  *int64 `json:"last_prefill_age_ms,omitempty"`
	LastDecodeAgeMs   *int64 `json:"last_decode_age_ms,omitempty"`
}

const inflightAgeFloorMs = 100

// inflightAgeMsFloor clamps a raw registry age to the reporting floor.
func inflightAgeMsFloor(ageMs int64) int64 {
	if ageMs < inflightAgeFloorMs {
		return inflightAgeFloorMs
	}
	return ageMs
}

func (m *gatewayMetrics) SnapshotInflight(now time.Time) []RequestSnapshot {
	out := []RequestSnapshot{}
	if m == nil {
		return out
	}
	m.inflightMu.Lock()
	out = make([]RequestSnapshot, 0, len(m.inflightReq))
	for id, e := range m.inflightReq {
		row := RequestSnapshot{
			ID:         id,
			Route:      e.route,
			State:      "active",
			StartAgeMs: inflightAgeMsFloor(now.Sub(e.start).Milliseconds()),
		}
		if e.touched != 0 {
			row.PrefProg = e.prefProg
			row.DecProg = e.decProg
			row.TouchedUnixNanos = e.touched
			age := now.UnixNano() - e.touched
			if age < 0 {
				age = 0
			}
			lp := age / int64(time.Millisecond)
			row.LastProgressAgeMs = &lp
			if e.prefTouched != 0 {
				row.PrefillChunks = e.prefProg
				pa := now.UnixNano() - e.prefTouched
				if pa < 0 {
					pa = 0
				}
				pam := pa / int64(time.Millisecond)
				row.LastPrefillAgeMs = &pam
			}
			if e.decTouched != 0 {
				row.DecodeChunks = e.decProg
				da := now.UnixNano() - e.decTouched
				if da < 0 {
					da = 0
				}
				dam := da / int64(time.Millisecond)
				row.LastDecodeAgeMs = &dam
			}
		}
		out = append(out, row)
	}
	m.inflightMu.Unlock()
	sort.Slice(out, func(i, j int) bool {
		if out[i].StartAgeMs != out[j].StartAgeMs {
			return out[i].StartAgeMs > out[j].StartAgeMs
		}
		return out[i].ID < out[j].ID
	})
	return out
}
