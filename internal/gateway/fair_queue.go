package gateway

// fair_queue.go — work-conserving weighted fair queueing (WFQ) with round/time aging
// and queue + active-lease preemption for multi-principal gateway admission (fak#13158).

import (
	"context"
	"math"
	"sort"
	"strings"
	"sync"
	"time"
)

const (
	// DefaultFairQueueDepth bounds queued requests awaiting fair-share admission.
	DefaultFairQueueDepth = 1024

	// DefaultFairQueueAgingRounds is the default number of scheduling rounds
	// before aging boosts a passed-over waiter's effective weight and virtual finish.
	DefaultFairQueueAgingRounds = 8
)

// FairQueueConfig configures the work-conserving WFQ scheduler with aging and preemption.
type FairQueueConfig struct {
	MaxConcurrency        int
	MaxInFlightTokens     int64
	MaxQueueDepth         int
	DefaultWeight         int
	Weights               map[string]int
	AgingRounds           int
	AgingInterval         time.Duration
	DisableAging          bool
	Preemption            bool
	RetryAfterHintSeconds int
}

// FairQueueRequest describes one request entering the FairQueueScheduler.
type FairQueueRequest struct {
	Principal   string
	Tokens      int64
	Weight      int
	Preemptable bool
}

// FairQueueLease represents an admitted slot/token hold in FairQueueScheduler.
type FairQueueLease struct {
	sched       *FairQueueScheduler
	id          uint64
	principal   string
	tokens      int64
	weight      int
	preemptable bool
	preemptCh   chan struct{}
	preemptOnce sync.Once
	releaseOnce sync.Once
}

// Preempted returns a channel closed if this active lease is preempted by a
// higher-weight or aged principal.
func (l *FairQueueLease) Preempted() <-chan struct{} {
	if l == nil {
		return nil
	}
	return l.preemptCh
}

// IsPreempted reports whether this lease was preempted.
func (l *FairQueueLease) IsPreempted() bool {
	if l == nil || l.preemptCh == nil {
		return false
	}
	select {
	case <-l.preemptCh:
		return true
	default:
		return false
	}
}

// Release frees the slot and token hold (if not already reclaimed by preemption)
// and promotes eligible waiting principals. Safe for concurrent and repeated calls.
func (l *FairQueueLease) Release() {
	if l == nil || l.sched == nil {
		return
	}
	l.releaseOnce.Do(func() {
		l.sched.release(l.id)
	})
}

type fqWaiter struct {
	seq           uint64
	principal     string
	tokens        int64
	cost          int64
	baseWeight    int
	preemptable   bool
	enqueuedRound uint64
	enqueuedAt    time.Time
	startVirtual  float64
	finishVirtual float64
	done          chan struct{}
	lease         *FairQueueLease
	err           error
}

// FairQueueSnapshot captures live FairQueueScheduler counters for deterministic witnesses.
type FairQueueSnapshot struct {
	InFlight       int
	InFlightTokens int64
	Waiting        int
	AdmittedTotal  uint64
	ShedTotal      uint64
	PreemptedTotal uint64
}

// FairQueueScheduler is a work-conserving weighted fair queue (WFQ) with round/time
// aging and queue + active-lease preemption.
type FairQueueScheduler struct {
	mu             sync.Mutex
	cfg            FairQueueConfig
	now            func() time.Time
	virtualTime    float64
	lastFinish     map[string]float64
	seq            uint64
	round          uint64
	inFlight       map[uint64]*FairQueueLease
	inFlightOrder  []uint64
	inFlightTokens int64
	waiting        []*fqWaiter
	admittedTotal  uint64
	shedTotal      uint64
	preemptedTotal uint64
	sheds          map[string]uint64
}

// NewFairQueueScheduler constructs a work-conserving WFQ scheduler.
func NewFairQueueScheduler(cfg FairQueueConfig) *FairQueueScheduler {
	weights := make(map[string]int, len(cfg.Weights))
	for k, v := range cfg.Weights {
		if v > 0 {
			weights[k] = v
		}
	}
	cfg.Weights = weights
	return &FairQueueScheduler{
		cfg:        cfg,
		now:        time.Now,
		lastFinish: make(map[string]float64),
		inFlight:   make(map[uint64]*FairQueueLease),
		sheds:      make(map[string]uint64),
	}
}

// SetClock overrides the scheduler's clock for deterministic aging tests.
func (q *FairQueueScheduler) SetClock(now func() time.Time) {
	if q == nil || now == nil {
		return
	}
	q.mu.Lock()
	defer q.mu.Unlock()
	q.now = now
}

func (q *FairQueueScheduler) enabledLocked() bool {
	return q.cfg.MaxConcurrency > 0 || q.cfg.MaxInFlightTokens > 0
}

func (q *FairQueueScheduler) maxQueueDepthLocked() int {
	if q.cfg.MaxQueueDepth > 0 {
		return q.cfg.MaxQueueDepth
	}
	return DefaultFairQueueDepth
}

func (q *FairQueueScheduler) retryHintDurationLocked() time.Duration {
	if q.cfg.RetryAfterHintSeconds > 0 {
		return time.Duration(q.cfg.RetryAfterHintSeconds) * time.Second
	}
	return time.Second
}

func (q *FairQueueScheduler) resolveWeightLocked(principal string, reqWeight int) int {
	if reqWeight > 0 {
		return reqWeight
	}
	if w, ok := q.cfg.Weights[principal]; ok && w > 0 {
		return w
	}
	if q.cfg.DefaultWeight > 0 {
		return q.cfg.DefaultWeight
	}
	return 1
}

// Snapshot returns a point-in-time read of active, waiting, admitted, shed, and preempted counts.
func (q *FairQueueScheduler) Snapshot() FairQueueSnapshot {
	if q == nil {
		return FairQueueSnapshot{}
	}
	q.mu.Lock()
	defer q.mu.Unlock()
	return FairQueueSnapshot{
		InFlight:       len(q.inFlight),
		InFlightTokens: q.inFlightTokens,
		Waiting:        len(q.waiting),
		AdmittedTotal:  q.admittedTotal,
		ShedTotal:      q.shedTotal,
		PreemptedTotal: q.preemptedTotal,
	}
}

// ShedCounts returns per-principal fair-queue shed counts.
func (q *FairQueueScheduler) ShedCounts() map[string]uint64 {
	if q == nil {
		return map[string]uint64{}
	}
	q.mu.Lock()
	defer q.mu.Unlock()
	out := make(map[string]uint64, len(q.sheds))
	for p, n := range q.sheds {
		if n > 0 {
			out[p] = n
		}
	}
	return out
}

func (q *FairQueueScheduler) fitsLocked(tokens int64) bool {
	if q.cfg.MaxConcurrency > 0 && len(q.inFlight) >= q.cfg.MaxConcurrency {
		return false
	}
	if q.cfg.MaxInFlightTokens > 0 && tokens > 0 && q.inFlightTokens+tokens > q.cfg.MaxInFlightTokens {
		return false
	}
	return true
}

func (q *FairQueueScheduler) agedStepsLocked(w *fqWaiter, now time.Time) int64 {
	if q.cfg.DisableAging {
		return 0
	}
	waited := int64(0)
	if q.round > w.enqueuedRound {
		waited = int64(q.round - w.enqueuedRound)
	}
	if q.cfg.AgingInterval > 0 && now.After(w.enqueuedAt) {
		waited += int64(now.Sub(w.enqueuedAt) / q.cfg.AgingInterval)
	}
	period := int64(q.cfg.AgingRounds)
	if period <= 0 {
		period = DefaultFairQueueAgingRounds
	}
	return waited / period
}

func (q *FairQueueScheduler) effectiveRankLocked(w *fqWaiter, now time.Time) (effFinish float64, effWeight int64, agedSteps int64) {
	agedSteps = q.agedStepsLocked(w, now)
	effWeight = int64(w.baseWeight) + agedSteps
	if agedSteps == 0 {
		return w.finishVirtual, effWeight, 0
	}
	quantum := math.Max(1.0, float64(w.cost)/8.0)
	effFinish = w.startVirtual + float64(w.cost)/float64(effWeight) - float64(agedSteps)*quantum
	return effFinish, effWeight, agedSteps
}

func (q *FairQueueScheduler) newWaiterLocked(req FairQueueRequest, now time.Time) *fqWaiter {
	p := strings.TrimSpace(req.Principal)
	tok := req.Tokens
	if tok < 0 {
		tok = 0
	}
	cost := tok
	if cost < 1 {
		cost = 1
	}
	w := q.resolveWeightLocked(p, req.Weight)
	startV := q.virtualTime
	if lf, ok := q.lastFinish[p]; ok && lf > startV {
		startV = lf
	}
	finishV := startV + float64(cost)/float64(w)
	q.lastFinish[p] = finishV
	q.seq++
	return &fqWaiter{
		seq:           q.seq,
		principal:     p,
		tokens:        tok,
		cost:          cost,
		baseWeight:    w,
		preemptable:   req.Preemptable,
		enqueuedRound: q.round,
		enqueuedAt:    now,
		startVirtual:  startV,
		finishVirtual: finishV,
		done:          make(chan struct{}),
	}
}

func (q *FairQueueScheduler) mintLeaseLocked(principal string, tokens int64, weight int, preemptable bool) *FairQueueLease {
	q.seq++
	l := &FairQueueLease{
		sched:       q,
		id:          q.seq,
		principal:   principal,
		tokens:      tokens,
		weight:      weight,
		preemptable: preemptable,
		preemptCh:   make(chan struct{}),
	}
	q.inFlight[l.id] = l
	q.inFlightOrder = append(q.inFlightOrder, l.id)
	if tokens > 0 {
		q.inFlightTokens += tokens
	}
	q.admittedTotal++
	return l
}

func (q *FairQueueScheduler) preemptQueuedVictimLocked(incoming *fqWaiter, now time.Time) bool {
	if !q.cfg.Preemption || len(q.waiting) == 0 {
		return false
	}
	counts := make(map[string]int, len(q.waiting))
	for _, w := range q.waiting {
		counts[w.principal]++
	}
	inCount := counts[incoming.principal]

	victimIdx := -1
	var victimFinish float64
	var victimWeight int64

	for i, w := range q.waiting {
		if w.principal == incoming.principal {
			continue
		}
		f, ew, aged := q.effectiveRankLocked(w, now)
		if aged > 0 {
			continue
		}
		hog := counts[w.principal] > inCount+1 && counts[w.principal] > 1
		lowerWeight := int64(incoming.baseWeight) > ew
		heavierFinish := counts[w.principal] > inCount && f > incoming.finishVirtual
		if !hog && !lowerWeight && !heavierFinish {
			continue
		}
		if victimIdx == -1 || f > victimFinish || (f == victimFinish && ew < victimWeight) {
			victimIdx = i
			victimFinish = f
			victimWeight = ew
		}
	}
	if victimIdx < 0 {
		return false
	}
	victim := q.waiting[victimIdx]
	copy(q.waiting[victimIdx:], q.waiting[victimIdx+1:])
	q.waiting[len(q.waiting)-1] = nil
	q.waiting = q.waiting[:len(q.waiting)-1]

	q.preemptedTotal++
	q.shedTotal++
	q.sheds[victim.principal]++
	victim.err = newPrincipalRateLimitError(
		victim.principal,
		"preempted",
		"queued request preempted by higher-priority fair-share principal",
		q.retryHintDurationLocked(),
	)
	close(victim.done)
	return true
}

func (q *FairQueueScheduler) tryPreemptInFlightLocked(winner *fqWaiter, winnerEffWeight, winnerAged int64) bool {
	if !q.cfg.Preemption || len(q.inFlight) == 0 {
		return false
	}
	byPrincipal := make(map[string]int, len(q.inFlight))
	for _, l := range q.inFlight {
		byPrincipal[l.principal]++
	}
	winnerRunning := byPrincipal[winner.principal]

	type candidate struct {
		lease *FairQueueLease
		order int
		hog   bool
	}
	var cands []candidate
	for idx, id := range q.inFlightOrder {
		l, ok := q.inFlight[id]
		if !ok || !l.preemptable || l.principal == winner.principal {
			continue
		}
		hog := byPrincipal[l.principal] > winnerRunning && byPrincipal[l.principal] > 1
		outweighed := winnerEffWeight > int64(l.weight) || winnerAged > 0
		if !hog && !outweighed {
			continue
		}
		cands = append(cands, candidate{lease: l, order: idx, hog: hog})
	}
	if len(cands) == 0 {
		return false
	}
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].hog != cands[j].hog {
			return cands[i].hog
		}
		if cands[i].lease.weight != cands[j].lease.weight {
			return cands[i].lease.weight < cands[j].lease.weight
		}
		return cands[i].order > cands[j].order
	})

	simSlots := len(q.inFlight)
	simTokens := q.inFlightTokens
	var chosen []*FairQueueLease
	for _, c := range cands {
		if (q.cfg.MaxConcurrency <= 0 || simSlots < q.cfg.MaxConcurrency) &&
			(q.cfg.MaxInFlightTokens <= 0 || winner.tokens <= 0 || simTokens+winner.tokens <= q.cfg.MaxInFlightTokens) {
			break
		}
		chosen = append(chosen, c.lease)
		simSlots--
		if c.lease.tokens > 0 {
			simTokens -= c.lease.tokens
		}
	}
	if (q.cfg.MaxConcurrency > 0 && simSlots >= q.cfg.MaxConcurrency) ||
		(q.cfg.MaxInFlightTokens > 0 && winner.tokens > 0 && simTokens+winner.tokens > q.cfg.MaxInFlightTokens) {
		return false
	}

	for _, victim := range chosen {
		q.removeInFlightLocked(victim.id)
		q.preemptedTotal++
		victim.preemptOnce.Do(func() {
			close(victim.preemptCh)
		})
	}
	return true
}

func (q *FairQueueScheduler) removeInFlightLocked(id uint64) bool {
	l, ok := q.inFlight[id]
	if !ok {
		return false
	}
	delete(q.inFlight, id)
	if l.tokens > 0 {
		q.inFlightTokens -= l.tokens
		if q.inFlightTokens < 0 {
			q.inFlightTokens = 0
		}
	}
	for i, oid := range q.inFlightOrder {
		if oid == id {
			copy(q.inFlightOrder[i:], q.inFlightOrder[i+1:])
			q.inFlightOrder = q.inFlightOrder[:len(q.inFlightOrder)-1]
			break
		}
	}
	return true
}

func (q *FairQueueScheduler) sortWaitingLocked(now time.Time) {
	sort.SliceStable(q.waiting, func(i, j int) bool {
		fi, wi, _ := q.effectiveRankLocked(q.waiting[i], now)
		fj, wj, _ := q.effectiveRankLocked(q.waiting[j], now)
		if fi != fj {
			return fi < fj
		}
		if wi != wj {
			return wi > wj
		}
		if q.waiting[i].enqueuedRound != q.waiting[j].enqueuedRound {
			return q.waiting[i].enqueuedRound < q.waiting[j].enqueuedRound
		}
		return q.waiting[i].seq < q.waiting[j].seq
	})
}

func (q *FairQueueScheduler) promoteLocked() {
	if len(q.waiting) == 0 {
		return
	}
	now := q.now()
	for len(q.waiting) > 0 {
		if q.cfg.MaxConcurrency > 0 && len(q.inFlight) >= q.cfg.MaxConcurrency {
			q.sortWaitingLocked(now)
			head := q.waiting[0]
			_, ew, aged := q.effectiveRankLocked(head, now)
			if !q.tryPreemptInFlightLocked(head, ew, aged) {
				return
			}
		}

		q.sortWaitingLocked(now)
		pickIdx := -1
		for i, w := range q.waiting {
			_, ew, aged := q.effectiveRankLocked(w, now)
			if q.fitsLocked(w.tokens) {
				pickIdx = i
				break
			}
			if i == 0 && q.tryPreemptInFlightLocked(w, ew, aged) && q.fitsLocked(w.tokens) {
				pickIdx = 0
				break
			}
			if i == 0 && aged >= 2 {
				return
			}
		}
		if pickIdx < 0 {
			return
		}

		winner := q.waiting[pickIdx]
		copy(q.waiting[pickIdx:], q.waiting[pickIdx+1:])
		q.waiting[len(q.waiting)-1] = nil
		q.waiting = q.waiting[:len(q.waiting)-1]

		if winner.startVirtual > q.virtualTime {
			q.virtualTime = winner.startVirtual
		}
		q.round++
		winner.lease = q.mintLeaseLocked(winner.principal, winner.tokens, winner.baseWeight, winner.preemptable)
		close(winner.done)
	}
}

func (q *FairQueueScheduler) release(id uint64) {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.removeInFlightLocked(id) {
		q.promoteLocked()
	}
}

// FairQueueTicket is an asynchronous handle returned by FairQueueScheduler.Submit.
type FairQueueTicket struct {
	sched  *FairQueueScheduler
	waiter *fqWaiter
}

// Wait blocks until the ticket is promoted to an active FairQueueLease, preempted, or ctx expires.
func (t *FairQueueTicket) Wait(ctx context.Context) (*FairQueueLease, error) {
	if t == nil || t.waiter == nil {
		return nil, nil
	}
	if ctx == nil {
		ctx = context.Background()
	}
	select {
	case <-t.waiter.done:
		return t.waiter.lease, t.waiter.err
	case <-ctx.Done():
		t.sched.cancelWaiter(t.waiter)
		return nil, ctx.Err()
	}
}

func (q *FairQueueScheduler) cancelWaiter(target *fqWaiter) {
	q.mu.Lock()
	defer q.mu.Unlock()
	if target.lease != nil {
		if q.removeInFlightLocked(target.lease.id) {
			q.promoteLocked()
		}
		return
	}
	if target.err != nil {
		return
	}
	for i, w := range q.waiting {
		if w == target {
			copy(q.waiting[i:], q.waiting[i+1:])
			q.waiting[len(q.waiting)-1] = nil
			q.waiting = q.waiting[:len(q.waiting)-1]
			q.promoteLocked()
			return
		}
	}
}

// Submit enqueues or immediately admits one request, returning a FairQueueTicket
// so tests and callers can stage competing queues deterministically before draining.
func (q *FairQueueScheduler) Submit(req FairQueueRequest) (*FairQueueTicket, error) {
	if q == nil {
		return &FairQueueTicket{}, nil
	}
	q.mu.Lock()
	defer q.mu.Unlock()

	p := strings.TrimSpace(req.Principal)
	tok := req.Tokens
	if tok < 0 {
		tok = 0
	}
	w := q.resolveWeightLocked(p, req.Weight)

	if !q.enabledLocked() {
		lease := q.mintLeaseLocked(p, tok, w, req.Preemptable)
		done := make(chan struct{})
		close(done)
		return &FairQueueTicket{sched: q, waiter: &fqWaiter{done: done, lease: lease}}, nil
	}

	if q.cfg.MaxInFlightTokens > 0 && tok > q.cfg.MaxInFlightTokens {
		q.shedTotal++
		q.sheds[p]++
		return nil, newPrincipalRateLimitError(p, "fair_queue_budget", "request tokens exceed scheduler in-flight token ceiling", q.retryHintDurationLocked())
	}

	now := q.now()
	waiter := q.newWaiterLocked(req, now)

	if len(q.waiting) == 0 && q.fitsLocked(tok) {
		if waiter.startVirtual > q.virtualTime {
			q.virtualTime = waiter.startVirtual
		}
		q.round++
		waiter.lease = q.mintLeaseLocked(waiter.principal, waiter.tokens, waiter.baseWeight, waiter.preemptable)
		close(waiter.done)
		return &FairQueueTicket{sched: q, waiter: waiter}, nil
	}

	maxDepth := q.maxQueueDepthLocked()
	if len(q.waiting) >= maxDepth {
		if !q.preemptQueuedVictimLocked(waiter, now) {
			q.shedTotal++
			q.sheds[p]++
			return nil, newPrincipalRateLimitError(p, "queue_full", "fair queue depth exhausted", q.retryHintDurationLocked())
		}
	}

	q.waiting = append(q.waiting, waiter)
	q.promoteLocked()
	return &FairQueueTicket{sched: q, waiter: waiter}, nil
}

// Acquire submits req to the WFQ scheduler and blocks until admitted, shed/preempted,
// or ctx is cancelled.
func (q *FairQueueScheduler) Acquire(ctx context.Context, req FairQueueRequest) (*FairQueueLease, error) {
	if ctx != nil && ctx.Err() != nil {
		return nil, ctx.Err()
	}
	ticket, err := q.Submit(req)
	if err != nil {
		return nil, err
	}
	return ticket.Wait(ctx)
}
