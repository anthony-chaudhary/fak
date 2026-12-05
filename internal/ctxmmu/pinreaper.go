package ctxmmu

import (
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

func holdNowMillis() int64 { return time.Now().UnixMilli() }

func (m *MMU) touchLocked(id string, nowUnixMillis int64) {
	if m.lastTouch == nil {
		m.lastTouch = map[string]int64{}
	}
	m.lastTouch[id] = nowUnixMillis
}

func (m *MMU) TouchPin(id string, nowUnixMillis int64) bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, ok := m.held[id]; !ok {
		return false
	}
	m.touchLocked(id, nowUnixMillis)
	return true
}

func (m *MMU) ReapExpiredPins(nowUnixMillis int64, ttlMillis int64) (reaped int) {
	if ttlMillis <= 0 {
		return 0
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	for id, h := range m.held {
		stamp, ok := m.lastTouch[id]
		if !ok {
			m.touchLocked(id, nowUnixMillis)
			continue
		}
		if nowUnixMillis-stamp <= ttlMillis {
			continue
		}
		abi.UnpinResolved(h)
		delete(m.held, id)
		delete(m.cleared, id)
		delete(m.lastTouch, id)
		atomic.AddInt64(&m.forcedUnpins, 1)
		reaped++
	}
	return reaped
}

func (m *MMU) ForcedUnpins() int64 { return atomic.LoadInt64(&m.forcedUnpins) }
