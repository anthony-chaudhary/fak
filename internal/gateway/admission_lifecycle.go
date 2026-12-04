package gateway

import (
	"context"
	"fmt"
	"strings"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/enginestep"
	"github.com/anthony-chaudhary/fak/pkg/deadlineadmit"
)

// SetClock overrides the time source used for CreatedAt defaults and TTL expiry.
func (c *AdmissionController) SetClock(clk func() time.Time) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.clock = clk
	c.refreshFastConfigLocked()
}

func (c *AdmissionController) nowLocked() time.Time {
	if c.clock != nil {
		return c.clock()
	}
	return time.Now()
}

// Offer presents a new request to the gate and classifies it. It admits straight to the
// running set only on the fast path — an underloaded node with no one already waiting and
// free headroom — so an idle node serves immediately; otherwise the request joins the
// waiting queue (VerdictQueued), is shed if that queue is at its bound (VerdictShed →
// 429), or is rejected by a denying trust verdict (VerdictDenied). Admission ORDER among
// waiters is never decided here — that is Schedule's job, so priority+aging stays the one
// place order is resolved.
func (c *AdmissionController) Offer(req SeqRequest) AdmissionVerdict {
	if req.SessionID == "" {
		req.SessionID = baseTraceID(req.TraceID)
	}
	releasedSpeculative := false
	if cfg := c.fastCfg.Load(); cfg != nil && cfg.eligible && !req.Trust.Deny && req.DecodeTTL <= 0 && req.Tokens >= 0 &&
		(cfg.maxNumSeqs <= 0 || 1 <= cfg.maxNumSeqs) &&
		(cfg.tokenBudget <= 0 || req.Tokens <= cfg.tokenBudget) &&
		c.waitingCount.Load() == 0 {
		if c.tryReserveCAS(req.Tokens, cfg.maxNumSeqs, cfg.tokenBudget) {
			if c.waitingCount.Load() == 0 {
				now := time.Now()
				if req.CreatedAt.IsZero() {
					req.CreatedAt = now
				}
				c.putRunning(req)
				c.admittedTotal.Add(1)
				c.recordDecision(req, VerdictAdmitted, "", "", now)
				return VerdictAdmitted
			}
			c.releaseReserveCAS(1, req.Tokens)
			releasedSpeculative = true
		}
	}

	c.mu.Lock()
	defer c.mu.Unlock()
	if releasedSpeculative && len(c.waiting) > 0 {
		c.scheduleLocked()
	}
	now := c.nowLocked()
	if req.CreatedAt.IsZero() {
		req.CreatedAt = now
	}
	if req.DecodeTTL > 0 && now.Sub(req.CreatedAt) >= req.DecodeTTL {
		c.expiredTotal.Add(1)
		c.recordDecisionLocked(req, VerdictExpired, "", "")
		return VerdictExpired
	}
	if req.Trust.Deny {
		c.deniedTotal.Add(1)
		c.recordDecisionLocked(req, VerdictDenied, "", req.Trust.Reason)
		return VerdictDenied
	}
	if check := c.impossibleBudgetLocked(req); check.status == batchBudgetImpossible {
		c.refusedTotal.Add(1)
		c.recordDecisionLocked(req, VerdictRefused, check.budget, check.reason)
		return VerdictRefused
	} else if check.status >= batchBudgetExhausted {
		c.shedTotal.Add(1)
		c.recordDecisionLocked(req, VerdictShed, check.budget, check.reason)
		return VerdictShed
	}
	// Fast path under mu: nobody is waiting and there is headroom now — admit immediately.
	if len(c.waiting) == 0 && c.batchBudgetStatusLocked(req).status < batchBudgetExhausted {
		if err := c.admitLocked(req); err != nil {
			if err.Budget == "fleet_tokens" {
				c.recordReservationShedLocked(req, err)
				return VerdictShed
			}
		} else {
			c.recordDecisionLocked(req, VerdictAdmitted, "", "")
			return VerdictAdmitted
		}
	}
	// The request must wait. Shed it if the waiting queue is already at its bound — the
	// backpressure surface that replaces unbounded queueing. Also enforce the queued-token
	// volume cap (#10727) before long-prompt floods destroy TTFT service levels.
	if c.policy.MaxWaiting > 0 && len(c.waiting) >= c.policy.MaxWaiting {
		c.shedTotal.Add(1)
		c.recordDecisionLocked(req, VerdictShed, "max_waiting", "waiting queue at bound")
		return VerdictShed
	}
	if c.policy.MaxQueuedTokens > 0 && c.queuedTokens+req.Tokens > c.policy.MaxQueuedTokens {
		c.shedTotal.Add(1)
		c.recordDecisionLocked(req, VerdictShed, "max_queued_tokens", "queued token volume exceeds cap")
		return VerdictShed
	}
	c.waiting = append(c.waiting, waitEntry{req: req, enqueuedRound: c.round})
	c.queuedTokens += req.Tokens
	c.syncWaitingAtomicLocked()
	c.queuedTotal.Add(1)
	c.recordDecisionLocked(req, VerdictQueued, "", "")
	return VerdictQueued
}

// Acquire is the live gateway boundary over Offer/Schedule: it either returns an
// admitted lease, returns an AdmissionError for immediate shed/deny, or waits until a
// queued request is promoted. The controller assigns an internal unique TraceID suffix
// so two concurrent HTTP requests for the same served session do not overwrite each
// other in the running map.
func (c *AdmissionController) Acquire(ctx context.Context, req SeqRequest) (*AdmissionLease, error) {
	if c == nil {
		return nil, nil
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if req.SessionID == "" {
		req.SessionID = baseTraceID(req.TraceID)
	}
	req.TraceID = c.admissionTraceID(req.TraceID)
	waitStart := time.Now()

	releasedSpeculative := false
	if cfg := c.fastCfg.Load(); cfg != nil && cfg.eligible && !req.Trust.Deny && req.DecodeTTL <= 0 && req.Tokens >= 0 &&
		(cfg.maxNumSeqs <= 0 || 1 <= cfg.maxNumSeqs) &&
		(cfg.tokenBudget <= 0 || req.Tokens <= cfg.tokenBudget) &&
		c.waitingCount.Load() == 0 {
		if c.tryReserveCAS(req.Tokens, cfg.maxNumSeqs, cfg.tokenBudget) {
			if c.waitingCount.Load() == 0 {
				if req.CreatedAt.IsZero() {
					req.CreatedAt = waitStart
				}
				c.putRunning(req)
				c.admittedTotal.Add(1)
				c.recordDecision(req, VerdictAdmitted, "", "", waitStart)
				enginestep.Default.ObservePhase(enginestep.PhaseAdmissionWait, time.Since(waitStart))
				return &AdmissionLease{ctl: c, traceID: req.TraceID}, nil
			}
			c.releaseReserveCAS(1, req.Tokens)
			releasedSpeculative = true
		}
	}

	c.mu.Lock()
	if releasedSpeculative && len(c.waiting) > 0 {
		c.scheduleLocked()
	}
	if err := ctx.Err(); err != nil {
		c.mu.Unlock()
		return nil, err
	}
	if req.Trust.Deny {
		c.deniedTotal.Add(1)
		c.recordDecisionLocked(req, VerdictDenied, "", req.Trust.Reason)
		c.mu.Unlock()
		return nil, &AdmissionError{Verdict: VerdictDenied, Reason: req.Trust.Reason}
	}
	if check := c.impossibleBudgetLocked(req); check.status == batchBudgetImpossible {
		c.refusedTotal.Add(1)
		c.recordDecisionLocked(req, VerdictRefused, check.budget, check.reason)
		c.mu.Unlock()
		return nil, &AdmissionError{Verdict: VerdictRefused, Budget: check.budget, Reason: check.reason}
	} else if check.status >= batchBudgetExhausted {
		c.shedTotal.Add(1)
		c.recordDecisionLocked(req, VerdictShed, check.budget, check.reason)
		c.mu.Unlock()
		return nil, &AdmissionError{Verdict: VerdictShed, Budget: check.budget, Reason: check.reason}
	}
	if len(c.waiting) == 0 && c.batchBudgetStatusLocked(req).status < batchBudgetExhausted {
		if err := c.admitLocked(req); err != nil {
			if err.Budget == "fleet_tokens" {
				c.recordReservationShedLocked(req, err)
				c.mu.Unlock()
				return nil, err
			}
		} else {
			c.recordDecisionLocked(req, VerdictAdmitted, "", "")
			c.mu.Unlock()
			enginestep.Default.ObservePhase(enginestep.PhaseAdmissionWait, time.Since(waitStart))
			return &AdmissionLease{ctl: c, traceID: req.TraceID}, nil
		}
	}
	if c.policy.MaxWaiting > 0 && len(c.waiting) >= c.policy.MaxWaiting {
		c.shedTotal.Add(1)
		c.recordDecisionLocked(req, VerdictShed, "max_waiting", "waiting queue at bound")
		c.mu.Unlock()
		return nil, &AdmissionError{Verdict: VerdictShed}
	}
	if c.policy.MaxQueuedTokens > 0 && c.queuedTokens+req.Tokens > c.policy.MaxQueuedTokens {
		c.shedTotal.Add(1)
		c.recordDecisionLocked(req, VerdictShed, "max_queued_tokens", "queued token volume exceeds cap")
		c.mu.Unlock()
		return nil, &AdmissionError{Verdict: VerdictShed, Reason: "queued token volume exceeds cap"}
	}
	ready := make(chan struct{})
	c.waiting = append(c.waiting, waitEntry{req: req, enqueuedRound: c.round, ready: ready, ctx: ctx})
	c.queuedTokens += req.Tokens
	c.syncWaitingAtomicLocked()
	c.queuedTotal.Add(1)
	c.recordDecisionLocked(req, VerdictQueued, "", "")
	c.scheduleLocked()
	// A same-round promotion closes ready before we wait, so refresh the receipt to
	// admitted when the lease is actually granted below.
	c.mu.Unlock()

	select {
	case <-ready:
	case <-ctx.Done():
	}
	// A cancellation and promotion may make both channels ready. Cancellation must
	// still reclaim any reservation instead of returning a lease to a dead caller.
	if err := ctx.Err(); err != nil {
		c.cancelAdmission(req.TraceID)
		c.recordCancelLocked(req)
		return nil, err
	}
	c.recordGrantLocked(req)
	enginestep.Default.ObservePhase(enginestep.PhaseAdmissionWait, time.Since(waitStart))
	return &AdmissionLease{ctl: c, traceID: req.TraceID}, nil
}

// recordGrantLocked refreshes a promoted queued request's receipt to the terminal admitted
// decision. c.mu is taken here so the caller (past its own unlock) need not hold it.
func (c *AdmissionController) recordGrantLocked(req SeqRequest) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.recordDecisionLocked(req, VerdictAdmitted, "", "")
}

// recordCancelLocked records a caller-cancelled queued request's terminal decision. There
// is no "cancelled" member in the closed AdmissionVerdict enum, so the receipt carries
// VerdictExpired (the request ended unserved) with a distinguishing Reason. c.mu is taken
// here so the caller need not hold it.
func (c *AdmissionController) recordCancelLocked(req SeqRequest) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.recordDecisionLocked(req, VerdictExpired, "", "context cancelled while waiting")
}

func (c *AdmissionController) admissionTraceID(traceID string) string {
	traceID = strings.TrimSpace(traceID)
	if traceID == "" {
		traceID = "request"
	}
	return fmt.Sprintf("%s#%d", traceID, atomic.AddUint64(&c.seq, 1))
}

// Grow tops up the token budget held by a currently running request by additionalTokens
// (issue #5268). It checks whether adding additionalTokens fits within TokenBudget (and
// fleet_tokens if c.pool != nil), updates req.Tokens += additionalTokens and c.tokens += additionalTokens,
// and returns nil or an *AdmissionError with VerdictShed if budget exhausted. Negative tokens
// refunds tokens back to the budget and wakes waiters via scheduleLocked.
func (c *AdmissionController) Grow(traceID string, additionalTokens int) error {
	if c == nil || additionalTokens == 0 {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	needSchedule := false
	found, err := c.updateRunningByExactOrBase(traceID, func(req *SeqRequest) error {
		if additionalTokens < 0 {
			tokens := -additionalTokens
			if tokens > req.Tokens {
				tokens = req.Tokens
			}
			req.Tokens -= tokens
			c.releaseReserveCAS(0, tokens)
			if c.pool != nil {
				c.pool.Return(tokens)
			}
			needSchedule = true
			return nil
		}

		if c.pool != nil {
			_, curTokens := c.runningCounts()
			if c.policy.TokenBudget > 0 && curTokens+additionalTokens > c.policy.TokenBudget {
				c.shedTotal.Add(1)
				return &AdmissionError{
					Verdict: VerdictShed,
					Budget:  "tokens",
					Reason:  fmt.Sprintf("scheduler token budget exhausted (%d in use + %d requested > %d)", curTokens, additionalTokens, c.policy.TokenBudget),
				}
			}
			rem := c.pool.Remaining()
			if rem >= 0 && rem < additionalTokens {
				c.shedTotal.Add(1)
				return &AdmissionError{
					Verdict: VerdictShed,
					Budget:  "fleet_tokens",
					Reason:  fmt.Sprintf("session pool budget exhausted (%d remaining < %d requested)", rem, additionalTokens),
				}
			}
			granted, ok := c.pool.Draw(additionalTokens)
			if !ok {
				c.pool.Return(granted)
				c.shedTotal.Add(1)
				return &AdmissionError{
					Verdict: VerdictShed,
					Budget:  "fleet_tokens",
					Reason:  fmt.Sprintf("session pool budget exhausted (%d remaining < %d requested)", rem, additionalTokens),
				}
			}
			req.Tokens += additionalTokens
			c.addResvCAS(0, additionalTokens)
			return nil
		}

		if curTokens, ok := c.tryAddTokensCAS(additionalTokens, c.policy.TokenBudget); !ok {
			c.shedTotal.Add(1)
			return &AdmissionError{
				Verdict: VerdictShed,
				Budget:  "tokens",
				Reason:  fmt.Sprintf("scheduler token budget exhausted (%d in use + %d requested > %d)", curTokens, additionalTokens, c.policy.TokenBudget),
			}
		}
		req.Tokens += additionalTokens
		return nil
	})
	if !found {
		return fmt.Errorf("trace %q not running", traceID)
	}
	if err != nil {
		return err
	}
	if needSchedule {
		c.scheduleLocked()
	}
	return nil
}

// Settle reconciles req.Tokens and reserved tokens with actual usage if over-estimated,
// freeing excess tokens back to the controller budget and promoting queued waiters (#5268).
func (c *AdmissionController) Settle(traceID string, actualTokens int) {
	if c == nil || actualTokens <= 0 {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	needSchedule := false
	_, _ = c.updateRunningByExactOrBase(traceID, func(req *SeqRequest) error {
		if actualTokens < req.Tokens {
			diff := req.Tokens - actualTokens
			req.Tokens = actualTokens
			c.releaseReserveCAS(0, diff)
			if c.pool != nil {
				c.pool.Return(diff)
			}
			needSchedule = true
		}
		return nil
	})
	if needSchedule {
		c.scheduleLocked()
	}
}

func (c *AdmissionController) refund(traceID string, tokens int) {
	_ = c.Grow(traceID, -tokens)
}

// impossibleBudgetLocked reports a capacity constraint that cannot become
// satisfiable by waiting: the composed fold still exhausts on an otherwise
// empty running set. Caller holds c.mu.
func (c *AdmissionController) impossibleBudgetLocked(req SeqRequest) batchBudgetCheck {
	return foldBatchBudgets(batchBudgetSnapshot{}, req, c.budgets)
}

// batchBudgetStatusLocked folds every independent budget against the same
// immutable running-set snapshot. Caller holds c.mu.
func (c *AdmissionController) batchBudgetStatusLocked(req SeqRequest) batchBudgetCheck {
	running, tokens := c.runningCounts()
	return foldBatchBudgets(batchBudgetSnapshot{
		running: running,
		tokens:  tokens,
	}, req, c.budgets)
}

func (r SeqRequest) promptTokens() int {
	if r.PromptTokens > 0 {
		return r.PromptTokens
	}
	return r.Tokens
}

// prefillFitsLocked adapts TGI's split batch check (prefill_tokens > prefill_budget,
// backends/v3/src/queue.rs): tickPrompt is the prompt tokens already admitted this round.
// Caller holds c.mu.
func (c *AdmissionController) prefillFitsLocked(tickPrompt int, req SeqRequest) bool {
	budget := c.policy.PrefillTokenBudget
	return budget <= 0 || tickPrompt == 0 || tickPrompt+req.promptTokens() <= budget
}

// deadlineOrder is the primary EDF order or the default policy's equal-priority
// tiebreak, adapted from microsoft/vidur EDF request queue ordering. The earlier
// effective deadline is served first; requests without deadlines sort last.
// decided is false when neither carries a deadline or both deadlines are equal, so the
// FIFO tiebreak stands.
func deadlineOrder(a, b SeqRequest) (before, decided bool) {
	da, okA := requestDeadline(a)
	db, okB := requestDeadline(b)
	switch {
	case okA && okB:
		if da.Equal(db) {
			return false, false
		}
		return da.Before(db), true
	case okA != okB:
		return okA, true
	}
	return false, false
}

func requestDeadline(r SeqRequest) (time.Time, bool) {
	deadline := r.Deadline
	if r.DecodeTTL > 0 && !r.CreatedAt.IsZero() {
		ttl := r.CreatedAt.Add(r.DecodeTTL)
		if deadline.IsZero() || ttl.Before(deadline) {
			deadline = ttl
		}
	}
	return deadline, !deadline.IsZero()
}

// sloOrderLocked is the SLO-mode order (AdmissionModeSLO), adapted from
// vllm-project/aibrix pkg/plugins/gateway/queue/slo_queue.go @ a89b94a574b2
// (its SLO comparator plus the no-SLO-info FIFO fallback): the waiter whose
// expected SLO-violation margin is largest — closest to missing its own SLO —
// is served first, and waiters without an SLO target are excluded from the
// ranking and fall back to arrival order behind every ranked waiter. The
// margin is deadlineadmit.SloRank over the waited time, the predicted service
// time (c.sloEstimate when wired; zero when it is not, so the gate never
// fabricates an expectation), and the SLO target measured from CreatedAt via
// the shared requestDeadline seam. A waiter past its target carries the
// largest possible urgency. Equal margins fall back to arrival order then
// TraceID, so the order is total and a pure function of the queued set
// (decided is always true). Caller holds c.mu.
func (c *AdmissionController) sloOrderLocked(a, b waitEntry) (before, decided bool) {
	da, okA := requestDeadline(a.req)
	db, okB := requestDeadline(b.req)
	switch {
	case okA != okB:
		// Ranked waiters precede the FIFO fallback set.
		return okA, true
	case !okA:
		// Neither carries an SLO target: the no-SLO-info FIFO fallback serves
		// them in arrival order, then TraceID.
		if a.enqueuedRound != b.enqueuedRound {
			return a.enqueuedRound < b.enqueuedRound, true
		}
		return a.req.TraceID < b.req.TraceID, true
	}
	now := c.nowLocked()
	margin := func(req SeqRequest, d time.Time) float64 {
		expected := time.Duration(0)
		if c.sloEstimate != nil {
			expected = c.sloEstimate(req.Tokens)
		}
		return deadlineadmit.SloRank(now.Sub(req.CreatedAt), expected, d.Sub(req.CreatedAt))
	}
	ma, mb := margin(a.req, da), margin(b.req, db)
	if ma != mb {
		return ma > mb, true // larger margin: closer to violating its own SLO
	}
	if a.enqueuedRound != b.enqueuedRound {
		return a.enqueuedRound < b.enqueuedRound, true
	}
	return a.req.TraceID < b.req.TraceID, true
}

// effectivePriorityLocked is a waiting request's priority adjusted for how long it has
// been passed over: it improves (decreases) by one for every AgingRounds rounds waited.
// Lower is served first, so an aged request climbs monotonically toward the head and is
// admitted within a bounded number of rounds once a slot frees — the no-starvation
// guarantee. AgingRounds ≤ 0 disables aging (raw Priority stands). Caller holds c.mu.
func (c *AdmissionController) effectivePriorityLocked(e waitEntry) int {
	if c.policy.AgingRounds <= 0 {
		return e.req.Priority
	}
	waited := c.round - e.enqueuedRound
	if waited < 0 {
		waited = 0
	}
	return e.req.Priority - int(waited/int64(c.policy.AgingRounds))
}

// Stats returns the live gauges plus cumulative counters.
func (c *AdmissionController) Stats() AdmissionStats {
	running, tokens := c.runningCounts()
	waiting := int(c.waitingCount.Load())
	var maxWait int64
	if waiting > 0 {
		c.mu.Lock()
		maxWait = c.maxWaitRoundsLocked()
		c.mu.Unlock()
	}
	return AdmissionStats{
		Running:       running,
		Waiting:       waiting,
		TokensInUse:   tokens,
		QueuedTokens:  int(c.queuedTokensAtomic.Load()),
		MaxWaitRounds: maxWait,
		Admitted:      c.admittedTotal.Load(),
		Queued:        c.queuedTotal.Load(),
		Shed:          c.shedTotal.Load(),
		Denied:        c.deniedTotal.Load(),
		Refused:       c.refusedTotal.Load(),
		Expired:       c.expiredTotal.Load(),
	}
}

// maxWaitRoundsLocked is the oldest current waiter's age in rounds (0 when the queue is
// empty) — the starvation-visibility gauge. Caller holds c.mu.
func (c *AdmissionController) maxWaitRoundsLocked() int64 {
	var oldest int64
	for _, e := range c.waiting {
		if w := c.round - e.enqueuedRound; w > oldest {
			oldest = w
		}
	}
	return oldest
}
