package ctxmmu

import (
	"context"
	"fmt"
	"sync/atomic"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

func (m *MMU) capPagedNext() string {
	return fmt.Sprintf("c%d", atomic.AddInt64(&m.capPaged, 1))
}

func (m *MMU) PageOutBody(ctx context.Context, body []byte) (id string, ok bool) {
	if len(body) == 0 {
		return "", false
	}
	handle := m.pageOut(ctx, body)
	if handle.Digest == "" {
		return "", false
	}
	id = m.capPagedNext()
	m.mu.Lock()
	m.held[id] = handle
	m.order = append(m.order, id)
	abi.PinResolved(handle) // pin under m.mu, exactly as quarantineResult does
	m.evictExcessLocked()
	_, stillHeld := m.held[id]
	m.mu.Unlock()
	if !stillHeld {
		return "", false
	}
	m.stagePaged(handle.Digest, body)
	m.stagePaged(id, body)
	return id, true
}

func (m *MMU) PageInBody(ctx context.Context, id string) ([]byte, error) {
	return m.PageIn(ctx, id)
}

func (m *MMU) IsHeld(id string) bool {
	m.mu.Lock()
	_, ok := m.held[id]
	m.mu.Unlock()
	return ok
}

func (m *MMU) CapPaged() int64 { return atomic.LoadInt64(&m.capPaged) }
