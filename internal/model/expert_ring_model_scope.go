package model

import (
	"errors"
	"reflect"
	"strconv"
	"sync"
	"sync/atomic"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

var ErrSharedRingUndeclared = errors.New("model: no declared routed-expert device ring budget to share")

var (
	sharedExpertRingsMu   sync.Mutex
	sharedExpertRingAgent atomic.Uint64
)

func (m *Model) EnableSharedExpertRing(be compute.Backend) (*SharedExpertRing, error) {
	return m.EnableSharedExpertRingWith(be, SharedExpertRingOptions{})
}

type SharedExpertRingOptions struct {
	Evict ExpertRingEvictPolicy
	// StableBytes is the scan-resistant stable-set ceiling (expert_ring_stable.go); 0 = off.
	StableBytes int64
}

func (m *Model) EnableSharedExpertRingWith(be compute.Backend, opts SharedExpertRingOptions) (*SharedExpertRing, error) {
	if m == nil {
		return nil, ErrSharedRingModel
	}
	if be == nil || !reflect.TypeOf(be).Comparable() {
		return nil, ErrSharedRingBackend
	}
	budget := m.expertCheckpoint.DeviceRingBudget()
	if budget <= 0 {
		return nil, ErrSharedRingUndeclared
	}
	sharedExpertRingsMu.Lock()
	defer sharedExpertRingsMu.Unlock()
	if sh := m.sharedExpertRings[be]; sh != nil {
		return sh, nil
	}
	sh, err := NewSharedExpertRing(SharedExpertRingConfig{Model: m, Backend: be, BudgetBytes: budget, Evict: opts.Evict, StableBytes: opts.StableBytes})
	if err != nil {
		return nil, err
	}
	if m.sharedExpertRings == nil {
		m.sharedExpertRings = map[compute.Backend]*SharedExpertRing{}
	}
	m.sharedExpertRings[be] = sh
	return sh, nil
}

// SharedExpertRingFor returns the model-scoped ring for be, or nil when none is enabled.
func (m *Model) SharedExpertRingFor(be compute.Backend) *SharedExpertRing {
	if m == nil || be == nil {
		return nil
	}
	sharedExpertRingsMu.Lock()
	defer sharedExpertRingsMu.Unlock()
	if len(m.sharedExpertRings) == 0 || !reflect.TypeOf(be).Comparable() {
		return nil
	}
	return m.sharedExpertRings[be]
}

func (m *Model) attachSharedExpertRing(s *Session) error {
	sh := m.SharedExpertRingFor(s.Backend)
	if sh == nil {
		return nil
	}
	return sh.attach(s, "session-"+strconv.FormatUint(sharedExpertRingAgent.Add(1), 10), true)
}

// closeSharedExpertRings frees every model-scoped ring once, after the last session detached.
func (m *Model) closeSharedExpertRings() {
	if m == nil {
		return
	}
	sharedExpertRingsMu.Lock()
	rings := m.sharedExpertRings
	m.sharedExpertRings = nil
	sharedExpertRingsMu.Unlock()
	for _, sh := range rings {
		_ = sh.Close()
	}
}
