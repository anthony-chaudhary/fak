package gateway

import (
	"errors"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/ratelimit"
)

const rateTokenNs int64 = 1_000_000_000

const DefaultRatePrincipalSlots = 128

var ErrRequestRate = errors.New("gateway request-rate admission refused")

var (
	ErrRequestRateLimited  = errors.New("request rate limit exceeded")
	ErrRequestRateCapacity = errors.New("request rate principal slot bound exhausted")
)

type rateRefusal struct {
	cause       error
	retryAfterS int
}

func (e *rateRefusal) Error() string { return e.cause.Error() }

func (e *rateRefusal) Unwrap() []error {
	return []error{e.cause, ErrRequestRate}
}

func RetryAfterSeconds(err error) (int, bool) {
	var r *rateRefusal
	if errors.As(err, &r) && r.retryAfterS > 0 {
		return r.retryAfterS, true
	}
	return 0, false
}

type RateBucketPolicy struct {
	RequestsPerSecond int64
	RequestBurst      int64
	PrincipalSlots    int
}

func (p RateBucketPolicy) enabled() bool { return p.RequestsPerSecond > 0 }

// burst is the credit ceiling in requests: an explicit RequestBurst, else the rate.
func (p RateBucketPolicy) burst() int64 {
	if p.RequestBurst > 0 {
		return p.RequestBurst
	}
	return p.RequestsPerSecond
}

func (p RateBucketPolicy) capacityNs() int64 {
	return p.burst() * rateTokenNs
}

func (p RateBucketPolicy) slots() int {
	if p.PrincipalSlots > 0 {
		return p.PrincipalSlots
	}
	return DefaultRatePrincipalSlots
}

type rateBucket struct {
	principal string
	credit    int64 // ns-tokens held at updated
	updated   time.Time
	carrier   *TokenRateGate
}

func (b *rateBucket) availableNs(rate, capacity int64, now time.Time) int64 {
	if !now.After(b.updated) {
		return b.credit
	}
	missing := capacity - b.credit
	if missing <= 0 {
		return capacity
	}
	fillNs := ceilDivInt64(missing, rate)
	elapsed := now.Sub(b.updated).Nanoseconds()
	if elapsed > fillNs {
		elapsed = fillNs
	}
	credit := b.credit + elapsed*rate
	if credit > capacity {
		credit = capacity
	}
	return credit
}

func (b *rateBucket) replenishLocked(rate, capacity int64, now time.Time) {
	b.credit = b.availableNs(rate, capacity, now)
	if now.After(b.updated) {
		b.updated = now
	}
}

type RequestRateGate struct {
	mu               sync.Mutex
	policy           RateBucketPolicy
	slots            int
	now              func() time.Time // injectable clock (tests); never nil after New
	buckets          map[string]*rateBucket
	admitted         uint64
	rejectedRate     uint64
	rejectedCapacity uint64
	sheds            map[string]uint64
}

// NewRequestRateGate builds a gate under the given policy.
func NewRequestRateGate(p RateBucketPolicy) *RequestRateGate {
	return &RequestRateGate{
		policy:  p,
		slots:   p.slots(),
		now:     time.Now,
		buckets: map[string]*rateBucket{},
		sheds:   map[string]uint64{},
	}
}

// SetClock overrides the gate's time source (boundary tests).
func (g *RequestRateGate) SetClock(now func() time.Time) {
	if g == nil || now == nil {
		return
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	g.now = now
}

type RateBucketSnapshot struct {
	Buckets          int
	Admitted         uint64
	RejectedRate     uint64
	RejectedCapacity uint64
}

// Snapshot returns the gate's current accounting. A nil gate reports zeros.
func (g *RequestRateGate) Snapshot() RateBucketSnapshot {
	if g == nil {
		return RateBucketSnapshot{}
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	return RateBucketSnapshot{
		Buckets:          len(g.buckets),
		Admitted:         g.admitted,
		RejectedRate:     g.rejectedRate,
		RejectedCapacity: g.rejectedCapacity,
	}
}

type RateBucketState struct {
	Credit   int64 // ns-tokens available at now (topped up, not mutated)
	Capacity int64
	Updated  time.Time
}

func (g *RequestRateGate) BucketFor(principal string) RateBucketState {
	if g == nil || !g.policy.enabled() {
		return RateBucketState{}
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	b := g.buckets[principal]
	if b == nil {
		return RateBucketState{}
	}
	return RateBucketState{
		Credit:   b.availableNs(g.policy.RequestsPerSecond, g.policy.capacityNs(), g.now()),
		Capacity: g.policy.capacityNs(),
		Updated:  b.updated,
	}
}

type RateLease struct {
	gate      *RequestRateGate
	principal string
	requests  int64
	head      *TokenReservation // the principal entry's inert carrier; always non-nil on an admitted hold
	cancelled sync.Once
}

func (g *RequestRateGate) Take(principal string, requests int64) (*RateLease, error) {
	if g == nil || !g.policy.enabled() || requests <= 0 {
		return nil, nil
	}
	rate := g.policy.RequestsPerSecond
	capacity := g.policy.capacityNs()
	g.mu.Lock()
	defer g.mu.Unlock()
	now := g.now()
	b := g.buckets[principal]
	if b == nil {
		if len(g.buckets) >= g.slots {
			g.sweepIdleLocked(now)
			if len(g.buckets) >= g.slots {
				g.rejectedCapacity++
				g.sheds[principal]++
				return nil, &rateRefusal{cause: ErrRequestRateCapacity}
			}
		}
		b = &rateBucket{
			principal: principal,
			credit:    capacity,
			updated:   now,
			carrier:   NewTokenRateGate(TokenRatePolicy{}),
		}
		g.buckets[principal] = b
	}
	b.replenishLocked(rate, capacity, now)
	need := requests * rateTokenNs
	if b.credit < need {
		g.rejectedRate++
		g.sheds[principal]++
		waitNs := ceilDivInt64(need-b.credit, rate)
		waitS := ceilDivInt64(waitNs, rateTokenNs)
		if waitS < 1 {
			waitS = 1
		}
		return nil, &rateRefusal{cause: ErrRequestRateLimited, retryAfterS: int(waitS)}
	}
	b.credit -= need
	head, err := b.carrier.Admit(ratelimit.TokenUsage{})
	if err != nil {
		// The carrier is inert (zero caps) and cannot refuse; keep the invariant total.
		b.credit += need
		return nil, err
	}
	g.admitted++
	return &RateLease{gate: g, principal: principal, requests: requests, head: head}, nil
}

func (l *RateLease) Release() {
	if l == nil || l.head == nil {
		return
	}
	l.head.Release()
}

func (l *RateLease) Cancel() {
	if l == nil || l.gate == nil {
		return
	}
	l.cancelled.Do(func() {
		l.gate.refund(l.principal, l.requests)
		l.head.Release()
	})
}

func (g *RequestRateGate) refund(principal string, requests int64) {
	if g == nil || !g.policy.enabled() || requests <= 0 {
		return
	}
	rate := g.policy.RequestsPerSecond
	capacity := g.policy.capacityNs()
	g.mu.Lock()
	defer g.mu.Unlock()
	b := g.buckets[principal]
	if b == nil {
		return
	}
	b.replenishLocked(rate, capacity, g.now())
	b.credit += requests * rateTokenNs
	if b.credit > capacity {
		b.credit = capacity
	}
}

func (g *RequestRateGate) sweepIdleLocked(now time.Time) {
	rate := g.policy.RequestsPerSecond
	capacity := g.policy.capacityNs()
	for p, b := range g.buckets {
		if b.carrier.Snapshot().InFlight != 0 {
			continue
		}
		if b.availableNs(rate, capacity, now) < capacity {
			continue
		}
		delete(g.buckets, p)
	}
}

func ceilDivInt64(a, b int64) int64 {
	q := a / b
	if a%b > 0 {
		q++
	}
	return q
}

func (s *Server) SetRequestRateGate(g *RequestRateGate) {
	if s == nil {
		return
	}
	s.admissionMu.Lock()
	s.requestRateGate = g
	s.admissionMu.Unlock()
}

func (g *RequestRateGate) ShedCounts() map[string]uint64 {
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
