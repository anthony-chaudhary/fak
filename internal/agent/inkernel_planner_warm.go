package agent

import (
	"context"
	"errors"
	"sort"
	"strings"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func (p *InKernelPlanner) InKernelOOMRetryStats() InKernelOOMRetryStats {
	if p == nil {
		return InKernelOOMRetryStats{}
	}
	backend := "unknown"
	if p.backend != nil {
		backend = p.backend.Name()
	}
	p.oomRetryMu.Lock()
	defer p.oomRetryMu.Unlock()
	out := InKernelOOMRetryStats{Backend: backend, Rows: make([]InKernelOOMRetryClassStats, 0, len(p.oomRetry))}
	for class, st := range p.oomRetry {
		if st == nil {
			continue
		}
		out.Rows = append(out.Rows, InKernelOOMRetryClassStats{
			Class:           class,
			Attempts:        st.attempts,
			Successes:       st.successes,
			Failures:        st.failures,
			LastFailedBytes: st.lastFailedBytes,
			LastSite:        st.lastSite,
		})
	}
	sort.SliceStable(out.Rows, func(i, j int) bool { return out.Rows[i].Class < out.Rows[j].Class })
	return out
}

func (p *InKernelPlanner) InKernelMemoryPressureTrimStats() InKernelMemoryPressureTrimStats {
	if p == nil {
		return InKernelMemoryPressureTrimStats{}
	}
	backend := "unknown"
	if p.backend != nil {
		backend = p.backend.Name()
	}
	p.pressureTrimMu.Lock()
	defer p.pressureTrimMu.Unlock()
	out := InKernelMemoryPressureTrimStats{Backend: backend, Rows: make([]InKernelMemoryPressureTrimClassStats, 0, len(p.pressureTrim))}
	for key, st := range p.pressureTrim {
		if st == nil {
			continue
		}
		out.Rows = append(out.Rows, InKernelMemoryPressureTrimClassStats{
			Scope:           key.scope,
			Class:           key.class,
			Reason:          key.reason,
			Attempts:        st.attempts,
			Trimmed:         st.trimmed,
			NoHooks:         st.noHooks,
			Resolved:        st.resolved,
			LastWantBytes:   st.lastWantBytes,
			LastBudgetBytes: st.lastBudgetBytes,
			LastMarginBytes: st.lastMarginBytes,
		})
	}
	sort.SliceStable(out.Rows, func(i, j int) bool {
		a, b := out.Rows[i], out.Rows[j]
		if a.Scope != b.Scope {
			return a.Scope < b.Scope
		}
		if a.Class != b.Class {
			return a.Class < b.Class
		}
		return a.Reason < b.Reason
	})
	return out
}

func (p *InKernelPlanner) recordInKernelOOMRetry(trigger error, success bool) {
	if p == nil {
		return
	}
	class, bytes, site := inKernelOOMRetryTrigger(trigger)
	p.oomRetryMu.Lock()
	if p.oomRetry == nil {
		p.oomRetry = map[string]*inKernelOOMRetryClassStats{}
	}
	st := p.oomRetry[class]
	if st == nil {
		st = &inKernelOOMRetryClassStats{}
		p.oomRetry[class] = st
	}
	st.attempts++
	if success {
		st.successes++
	} else {
		st.failures++
	}
	st.lastFailedBytes = bytes
	st.lastSite = site
	p.oomRetryMu.Unlock()
}

func inKernelOOMRetryTrigger(err error) (class string, bytes uint64, site string) {
	var oom *InKernelOOMError
	if errors.As(err, &oom) {
		if oom.Bytes > 0 {
			bytes = uint64(oom.Bytes)
		}
		class = strings.TrimSpace(string(oom.Class))
		site = strings.TrimSpace(oom.Site)
	}
	if class == "" {
		class = string(compute.MemoryUnknown)
	}
	return class, bytes, site
}

type InKernelWarmState struct {
	mu           sync.Mutex
	phase        warmPhase
	profileID    string
	slotComplete bool
	ctx          context.Context
	cancel       context.CancelFunc
	release      func()
	coalesced    int
	refused      int
}

type warmPhase uint8

const (
	warmStateIdle warmPhase = iota
	warmStateActive
	warmStateReleased
)

var ErrInKernelWarmReleased = errors.New("agent: in-kernel startup warm already released")

var ErrInKernelWarmProfileBusy = errors.New("agent: in-kernel startup warm slot held by another profile")

func (s *InKernelWarmState) Begin(parent context.Context, profileID string) (ctx context.Context, coalesced bool, err error) {
	if parent == nil {
		parent = context.Background()
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	switch s.phase {
	case warmStateReleased:
		return nil, false, ErrInKernelWarmReleased
	case warmStateActive:
		if !s.slotComplete && s.profileID == profileID {
			s.coalesced++
			if s.ctx == nil {
				s.ctx, s.cancel = context.WithCancel(parent)
			}
			return s.ctx, true, nil
		}
		if s.profileID != profileID || s.slotComplete {
			s.refused++
			return nil, false, ErrInKernelWarmProfileBusy
		}
	}
	s.phase = warmStateActive
	s.profileID = profileID
	s.slotComplete = false
	s.ctx, s.cancel = context.WithCancel(parent)
	return s.ctx, false, nil
}

func (s *InKernelWarmState) BindRelease(release func()) {
	s.mu.Lock()
	s.release = release
	s.mu.Unlock()
}

func (s *InKernelWarmState) Complete() {
	s.mu.Lock()
	if s.phase != warmStateActive || s.slotComplete {
		s.mu.Unlock()
		return
	}
	s.slotComplete = true
	release := s.release
	s.release = nil
	s.mu.Unlock()
	if release != nil {
		release()
	}
}

func (s *InKernelWarmState) Release() {
	s.mu.Lock()
	if s.phase == warmStateReleased {
		s.mu.Unlock()
		return
	}
	cancel := s.cancel
	release := s.release
	s.release = nil
	s.cancel = nil
	s.phase = warmStateReleased
	s.slotComplete = false
	s.profileID = ""
	s.mu.Unlock()
	if cancel != nil {
		cancel()
	}
	if release != nil {
		release()
	}
}

func (s *InKernelWarmState) Reset() {
	s.mu.Lock()
	s.phase = warmStateIdle
	s.profileID = ""
	s.slotComplete = false
	s.ctx = nil
	s.cancel = nil
	s.release = nil
	s.coalesced = 0
	s.refused = 0
	s.mu.Unlock()
}

func (s *InKernelWarmState) Active() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.phase == warmStateActive && !s.slotComplete
}

func (s *InKernelWarmState) ProfileID() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.phase != warmStateActive || s.slotComplete {
		return ""
	}
	return s.profileID
}

func (s *InKernelWarmState) CoalescedCount() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.coalesced
}

func (s *InKernelWarmState) RefusedCount() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.refused
}

func (p *InKernelPlanner) StartupWarmState() *InKernelWarmState {
	if p == nil {
		return nil
	}
	return &p.warmState
}

func (p *InKernelPlanner) ReleaseStartupWarm() {
	if p == nil {
		return
	}
	p.warmState.Release()
}

func (p *InKernelPlanner) DeviceTransientPool() (DeviceTransientPoolStats, bool) {
	if p == nil || p.backend == nil {
		return DeviceTransientPoolStats{}, false
	}
	pool, ok := p.backend.(TransientPoolBackend)
	if !ok {
		return DeviceTransientPoolStats{}, false
	}
	buffers, bytes, peak := pool.TransientPoolStats()
	return DeviceTransientPoolStats{Backend: p.backend.Name(), PooledBuffers: buffers, PooledBytes: bytes, PeakPooledBytes: peak}, true
}
