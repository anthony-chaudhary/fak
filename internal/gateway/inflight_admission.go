package gateway

import (
	"errors"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/ratelimit"
)

const DefaultInflightPrincipalSlots = 128

var ErrInflight = errors.New("gateway inflight admission refused")

var (
	ErrInflightGlobal   = errors.New("inflight global max_inflight exhausted")
	ErrInflightKey      = errors.New("inflight per-key cap exhausted")
	ErrInflightCapacity = errors.New("inflight principal slot bound exhausted")
)

type inflightRefusal struct{ cause error }

func (e *inflightRefusal) Error() string { return e.cause.Error() }

func (e *inflightRefusal) Unwrap() []error {
	return []error{e.cause, ErrInflight}
}

type InflightPolicy struct {
	MaxInflight    int
	PerKey         map[string]int
	PerPrincipal   int
	PrincipalSlots int
}

func (p InflightPolicy) enabled() bool {
	if p.MaxInflight > 0 || p.PerPrincipal > 0 {
		return true
	}
	for _, c := range p.PerKey {
		if c > 0 {
			return true
		}
	}
	return false
}

func (p InflightPolicy) slots() int {
	if p.PrincipalSlots > 0 {
		return p.PrincipalSlots
	}
	return DefaultInflightPrincipalSlots
}

type InflightGate struct {
	mu               sync.Mutex
	policy           InflightPolicy
	slots            int
	global           *TokenRateGate            // concurrency carrier: Caps.MaxConcurrent = MaxInflight (0 = unlimited)
	perKey           map[string]*TokenRateGate // one concurrency carrier per capped key
	principals       map[string]*inflightPrincipalEntry
	admitted         uint64
	rejectedGlobal   uint64
	rejectedKey      uint64
	rejectedCapacity uint64
	sheds            map[string]uint64
}

type inflightPrincipalEntry struct {
	gate *TokenRateGate
}

func NewInflightGate(p InflightPolicy) *InflightGate {
	if p.PerKey != nil {
		limits := make(map[string]int, len(p.PerKey))
		for key, limit := range p.PerKey {
			limits[key] = limit
		}
		p.PerKey = limits
	}
	return &InflightGate{
		policy:     p,
		slots:      p.slots(),
		global:     NewTokenRateGate(TokenRatePolicy{Caps: ratelimit.TokenCaps{MaxConcurrent: p.MaxInflight, TargetUtilization: 1}}),
		perKey:     map[string]*TokenRateGate{},
		principals: map[string]*inflightPrincipalEntry{},
		sheds:      map[string]uint64{},
	}
}

type InflightSnapshot struct {
	InFlight         int
	Principals       int
	Admitted         uint64
	RejectedGlobal   uint64
	RejectedKey      uint64
	RejectedCapacity uint64
}

// Snapshot returns the gate's current accounting. A nil gate reports zeros.
func (g *InflightGate) Snapshot() InflightSnapshot {
	if g == nil {
		return InflightSnapshot{}
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	return InflightSnapshot{
		InFlight:         g.global.Snapshot().InFlight,
		Principals:       len(g.principals),
		Admitted:         g.admitted,
		RejectedGlobal:   g.rejectedGlobal,
		RejectedKey:      g.rejectedKey,
		RejectedCapacity: g.rejectedCapacity,
	}
}

type InflightLease struct {
	gate         *InflightGate
	head         *TokenReservation // the global-dimension carrier; always non-nil on an admitted hold
	keyRes       *TokenReservation // the per-key carrier; nil when the key is uncapped
	principalRes *TokenReservation // the principal entry's carrier
	once         sync.Once
}

func (g *InflightGate) Acquire(principal, key string) (*InflightLease, error) {
	if g == nil || !g.policy.enabled() {
		return nil, nil
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	lease := &InflightLease{gate: g}
	head, err := g.global.Admit(ratelimit.TokenUsage{})
	if err != nil {
		g.rejectedGlobal++
		g.sheds[principal]++
		return nil, &inflightRefusal{cause: ErrInflightGlobal}
	}
	lease.head = head
	if cap := g.policy.PerKey[key]; cap > 0 {
		kres, err := g.perKeyCarrierLocked(key, cap).Admit(ratelimit.TokenUsage{})
		if err != nil {
			g.rejectedKey++
			g.sheds[principal]++
			lease.Release() // free the global carrier this refused acquire took
			return nil, &inflightRefusal{cause: ErrInflightKey}
		}
		lease.keyRes = kres
	}
	pres, err := g.principalHoldLocked(principal)
	if err != nil {
		switch {
		case errors.Is(err, ErrInflightKey):
			g.rejectedKey++
		default:
			g.rejectedCapacity++
		}
		g.sheds[principal]++
		lease.Release()
		return nil, err
	}
	lease.principalRes = pres
	lease.head.linked = pres
	if lease.keyRes != nil {
		lease.head.linked = lease.keyRes
		lease.keyRes.linked = pres
	}
	g.admitted++
	return lease, nil
}

func (l *InflightLease) Release() {
	if l == nil || l.gate == nil {
		return
	}
	l.once.Do(func() {
		l.head.Release()
		l.keyRes.Release()
		l.principalRes.Release()
	})
}

func (g *InflightGate) perKeyCarrierLocked(key string, cap int) *TokenRateGate {
	if gt := g.perKey[key]; gt != nil {
		return gt
	}
	gt := NewTokenRateGate(TokenRatePolicy{Caps: ratelimit.TokenCaps{MaxConcurrent: cap, TargetUtilization: 1}})
	g.perKey[key] = gt
	return gt
}

func (g *InflightGate) principalHoldLocked(principal string) (*TokenReservation, error) {
	if e := g.principals[principal]; e != nil {
		res, err := e.gate.Admit(ratelimit.TokenUsage{})
		if err != nil {
			return nil, &inflightRefusal{cause: ErrInflightKey}
		}
		return res, nil
	}
	if len(g.principals) >= g.slots {
		g.sweepIdleLocked()
		if len(g.principals) >= g.slots {
			return nil, &inflightRefusal{cause: ErrInflightCapacity}
		}
	}
	caps := ratelimit.TokenCaps{}
	if g.policy.PerPrincipal > 0 {
		caps = ratelimit.TokenCaps{MaxConcurrent: g.policy.PerPrincipal, TargetUtilization: 1}
	}
	e := &inflightPrincipalEntry{gate: NewTokenRateGate(TokenRatePolicy{Caps: caps})}
	g.principals[principal] = e
	res, err := e.gate.Admit(ratelimit.TokenUsage{})
	if err != nil {
		delete(g.principals, principal)
		return nil, &inflightRefusal{cause: ErrInflightKey}
	}
	return res, nil
}

func (g *InflightGate) sweepIdleLocked() {
	for p, e := range g.principals {
		if e.gate.Snapshot().InFlight != 0 {
			continue
		}
		delete(g.principals, p)
	}
}

func (s *Server) SetInflightGate(g *InflightGate) {
	if s == nil {
		return
	}
	s.admissionMu.Lock()
	s.inflightGate = g
	s.admissionMu.Unlock()
}

func (g *InflightGate) ShedCounts() map[string]uint64 {
	if g == nil {
		return map[string]uint64{}
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	out := make(map[string]uint64, len(g.sheds))
	for p, n := range g.sheds {
		if n > 0 {
			out[p] = n
		}
	}
	return out
}
