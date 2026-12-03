package gateway

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"sort"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/kvbudget"
	"github.com/anthony-chaudhary/fak/pkg/turncost"
)

// bindWarmupStreams uses the live admission bound, never a reporter-supplied
// stream count. A missing or unbounded controller cannot reserve fixed state.
func bindWarmupStreams(cap kvbudget.WarmupCapacity, ctl *AdmissionController) kvbudget.WarmupCapacity {
	if cap.FixedBytesPerStream > 0 {
		cap.MaxConcurrentStreams = 0
		if ctl != nil {
			cap.MaxConcurrentStreams = int64(ctl.Policy().MaxNumSeqs)
		}
	}
	return cap
}

func kvStatsWarmupCapacity(st agent.KVMemoryStats, ctl *AdmissionController) (kvbudget.WarmupCapacity, bool) {
	usable := st.FitBudgetBytes
	if usable <= 0 {
		usable = st.CapacityFreeBytes
	}
	if usable <= 0 {
		usable = st.CapacityTotalBytes
	}
	cap := bindWarmupStreams(kvbudget.WarmupCapacity{
		UsableBytes: usable, BytesPerToken: st.BytesPerToken,
		FixedBytesPerStream: st.FixedBytesPerStream,
	}, ctl)
	// Preserve legacy missing-measurement behavior for uniform layouts. Known
	// fixed state must instead reach the derive, including its refusal reasons.
	return cap, st.FixedBytesPerStream > 0 || (st.BytesPerToken > 0 && usable > 0)
}

type fixedWarmupCapacityError struct{ reason kvbudget.Reason }

func (e *fixedWarmupCapacityError) Error() string {
	return "compressed KV warmup capacity unavailable: " + string(e.reason)
}

func (s *Server) fixedWarmupAdmissionError() error {
	s.admissionMu.RLock()
	cap, ctl, fraction := s.warmupCapacity, s.admissionCtl, s.warmupReserveFraction
	s.admissionMu.RUnlock()
	return fixedWarmupCapacityAdmissionError(cap, ctl, fraction)
}

func fixedWarmupCapacityAdmissionError(cap *kvbudget.WarmupCapacity, ctl *AdmissionController, fraction float64) error {
	if cap != nil && cap.FixedBytesPerStream > 0 {
		if fraction <= 0 {
			fraction = kvbudget.DefaultReserveFraction
		}
		if derived := bindWarmupStreams(*cap, ctl).DeriveTokenBudget(fraction); !derived.Derived() {
			return &fixedWarmupCapacityError{reason: derived.Reason}
		}
	}
	return nil
}

// SetWarmupCapacity records a byte-measured warmup probe.
func (s *Server) SetWarmupCapacity(cap kvbudget.WarmupCapacity) {
	if s == nil {
		return
	}
	s.admissionMu.Lock()
	s.warmupCapacity = &cap
	ctl := s.admissionCtl
	fraction := s.warmupReserveFraction
	s.admissionMu.Unlock()

	if ctl != nil && ctl.TokenBudgetProvenance() != "explicit" {
		if fraction <= 0 {
			fraction = kvbudget.DefaultReserveFraction
		}
		derived := bindWarmupStreams(cap, ctl).DeriveTokenBudget(fraction)
		if derived.Derived() {
			ctl.SetTokenBudgetWithProvenance(int(derived.TokenBudget), "measured")
		}
	}
}

// SetWarmupBlockCapacity records a block-measured warmup probe.
func (s *Server) SetWarmupBlockCapacity(cap kvbudget.WarmupBlockCapacity) {
	if s == nil {
		return
	}
	s.admissionMu.Lock()
	s.warmupBlockCapacity = &cap
	ctl := s.admissionCtl
	fraction := s.warmupReserveFraction
	fixedCap := s.warmupCapacity
	s.admissionMu.Unlock()

	// A block-only measurement cannot replace a known compressed fixed charge.
	if fixedCap != nil && fixedCap.FixedBytesPerStream > 0 {
		return
	}
	if ctl != nil && ctl.TokenBudgetProvenance() != "explicit" {
		if fraction <= 0 {
			fraction = kvbudget.DefaultReserveFraction
		}
		derived := cap.DeriveTokenBudget(fraction)
		if derived.Derived() {
			ctl.SetTokenBudgetWithProvenance(int(derived.TokenBudget), "measured")
		}
	}
}

// SetWarmupReserveFraction configures the reserve fraction withheld from measured capacity.
func (s *Server) SetWarmupReserveFraction(fraction float64) {
	if s == nil {
		return
	}
	s.admissionMu.Lock()
	defer s.admissionMu.Unlock()
	s.warmupReserveFraction = fraction
}

// WarmupCapacity returns the measured warmup capacity and true if available.
func (s *Server) WarmupCapacity() (kvbudget.WarmupCapacity, bool) {
	if s == nil {
		return kvbudget.WarmupCapacity{}, false
	}
	s.admissionMu.RLock()
	defer s.admissionMu.RUnlock()
	if s.warmupCapacity != nil {
		return bindWarmupStreams(*s.warmupCapacity, s.admissionCtl), true
	}
	if s.planner != nil {
		if r, ok := s.planner.(WarmupCapacityReporter); ok {
			cap, found := r.WarmupCapacity()
			return bindWarmupStreams(cap, s.admissionCtl), found
		}
		if r, ok := s.planner.(interface {
			WarmupCapacity() kvbudget.WarmupCapacity
		}); ok {
			return bindWarmupStreams(r.WarmupCapacity(), s.admissionCtl), true
		}
		if r, ok := s.planner.(agent.KVMemoryReporter); ok {
			return kvStatsWarmupCapacity(r.KVMemoryStats(), s.admissionCtl)
		}
	}
	return kvbudget.WarmupCapacity{}, false
}

// WarmupDerivedBudget calculates the token budget derived from measured warmup capacity.
func (s *Server) WarmupDerivedBudget() (kvbudget.DerivedBudget, bool) {
	if s == nil {
		return kvbudget.DerivedBudget{}, false
	}
	s.admissionMu.RLock()
	cap := s.warmupCapacity
	blockCap := s.warmupBlockCapacity
	fraction := s.warmupReserveFraction
	p := s.planner
	ctl := s.admissionCtl
	s.admissionMu.RUnlock()

	if fraction <= 0 {
		fraction = kvbudget.DefaultReserveFraction
	}

	if cap != nil {
		derived := bindWarmupStreams(*cap, ctl).DeriveTokenBudget(fraction)
		if derived.Derived() || cap.FixedBytesPerStream > 0 {
			return derived, derived.Derived()
		}
	}
	if blockCap != nil {
		derived := blockCap.DeriveTokenBudget(fraction)
		if derived.Derived() {
			return derived, true
		}
	}
	if p != nil {
		if r, ok := p.(WarmupCapacityReporter); ok {
			if c, okCap := r.WarmupCapacity(); okCap {
				derived := bindWarmupStreams(c, ctl).DeriveTokenBudget(fraction)
				if derived.Derived() || c.FixedBytesPerStream > 0 {
					return derived, derived.Derived()
				}
			}
		} else if r, ok := p.(interface {
			WarmupCapacity() kvbudget.WarmupCapacity
		}); ok {
			c := r.WarmupCapacity()
			derived := bindWarmupStreams(c, ctl).DeriveTokenBudget(fraction)
			if derived.Derived() || c.FixedBytesPerStream > 0 {
				return derived, derived.Derived()
			}
		}
		if r, ok := p.(interface {
			WarmupBlockCapacity() (kvbudget.WarmupBlockCapacity, bool)
		}); ok {
			if bc, okBC := r.WarmupBlockCapacity(); okBC {
				derived := bc.DeriveTokenBudget(fraction)
				if derived.Derived() {
					return derived, true
				}
			}
		} else if r, ok := p.(interface {
			WarmupBlockCapacity() kvbudget.WarmupBlockCapacity
		}); ok {
			bc := r.WarmupBlockCapacity()
			derived := bc.DeriveTokenBudget(fraction)
			if derived.Derived() {
				return derived, true
			}
		}
		if r, ok := p.(agent.KVMemoryReporter); ok {
			if c, found := kvStatsWarmupCapacity(r.KVMemoryStats(), ctl); found {
				derived := c.DeriveTokenBudget(fraction)
				if derived.Derived() || c.FixedBytesPerStream > 0 {
					return derived, derived.Derived()
				}
			}
		}
	}
	return kvbudget.DerivedBudget{}, false
}

// SetMaxTotalTokens sets the configured upper bound on total tokens.
func (s *Server) SetMaxTotalTokens(n int) {
	if s == nil {
		return
	}
	s.admissionMu.Lock()
	defer s.admissionMu.Unlock()
	s.maxTotalTokens = n
}

// CheckMaxTotalTokens validates that n does not exceed the admission controller's token budget.
func (s *Server) CheckMaxTotalTokens(n int) error {
	if s == nil {
		return nil
	}
	s.admissionMu.RLock()
	ctl := s.admissionCtl
	s.admissionMu.RUnlock()
	if n > 0 && ctl != nil {
		budget := ctl.Policy().TokenBudget
		if n > budget {
			return fmt.Errorf("max_total_tokens (%d) exceeds admission token budget (%d); decrease --max-batch-prefill-tokens or --max-total-tokens", n, budget)
		}
	}
	return nil
}

// SetAdmissionController wires the native serving admission gate (#35) onto the Server so its
// L2 serving-metrics fragment (fak_sched_*) renders into the live /metrics surface. The host
// calls this once the native iteration scheduler (modelengine.NativeScheduler) is on the serve
// loop; passing nil detaches it (the surface goes inert — no fak_sched_* series). Settable
// after New, mirroring SetFleetMembership / SetKVResidencyReclaimer. A nil receiver is a no-op.
func (s *Server) SetAdmissionController(c *AdmissionController) {
	if s == nil {
		return
	}
	s.admissionMu.Lock()
	s.admissionCtl = c
	s.admissionMu.Unlock()
	if c != nil {
		// Retain declared fixed state even before RunWarmup. Both initialization
		// orders must enforce a refused derive on the served path, including when
		// an explicit token budget would otherwise skip measured derivation.
		if cap, found := s.WarmupCapacity(); found && cap.FixedBytesPerStream > 0 {
			s.SetWarmupCapacity(cap)
		}
		if s.table != nil {
			c.SetTable(s.table)
		}
		if s.scheduler != nil {
			c.SetSequencer(s.scheduler)
		}
		if s.pool != nil {
			c.SetFleet(s.pool)
		}
		if c.Policy().TokenBudgetProvenance != "explicit" {
			if derived, ok := s.WarmupDerivedBudget(); ok && derived.Derived() {
				c.SetTokenBudgetWithProvenance(int(derived.TokenBudget), "measured")
			}
		}
		s.admissionMu.RLock()
		maxTokens := s.maxTotalTokens
		s.admissionMu.RUnlock()
		if maxTokens > 0 {
			if err := s.CheckMaxTotalTokens(maxTokens); err != nil && s.logf != nil {
				s.logf("gateway: %v", err)
			}
		}
	}
}

// writeAdmissionMetrics folds the wired admission gate's L2 serving-metrics fragment
// (fak_sched_running/waiting/admitted/...) onto the gateway /metrics surface (#35). A Server
// with no controller attached emits nothing — no phantom zero series — the same host-injected,
// inert-by-default posture as writeFleetMembershipMetrics and the KV-residency seams.
func (s *Server) writeAdmissionMetrics(b *strings.Builder) {
	if s == nil || b == nil {
		return
	}
	s.admissionMu.RLock()
	c := s.admissionCtl
	s.admissionMu.RUnlock()
	if c == nil {
		return
	}
	c.WriteMetrics(b)
}

// writeTenantAdmissionMetrics folds the wired per-tenant admission gates' shed counters
// onto the gateway /metrics surface (#14453): one labeled counter row per tenant ever
// shed, per gate family — rate (the request-rate bucket), inflight (the request-count
// caps), token (the per-principal rolling-window allotment book). A Server with no
// tenant gate attached emits nothing — no phantom zero series — the same host-injected,
// inert-by-default posture as writeAdmissionMetrics. Rows are sorted by tenant then gate
// so a scrape is deterministic.
func (s *Server) writeTenantAdmissionMetrics(b *strings.Builder) {
	if s == nil || b == nil {
		return
	}
	s.admissionMu.RLock()
	rg, ig, book := s.requestRateGate, s.inflightGate, s.principalTokenRates
	s.admissionMu.RUnlock()
	if rg == nil && ig == nil && book == nil {
		return
	}
	type row struct {
		tenant string
		gate   string
		n      uint64
	}
	var rows []row
	for p, n := range rg.ShedCounts() {
		rows = append(rows, row{p, "rate", n})
	}
	for p, n := range ig.ShedCounts() {
		rows = append(rows, row{p, "inflight", n})
	}
	for p, n := range book.ShedCounts() {
		rows = append(rows, row{p, "token", n})
	}
	if len(rows) == 0 {
		return
	}
	sort.Slice(rows, func(i, j int) bool {
		if rows[i].tenant != rows[j].tenant {
			return rows[i].tenant < rows[j].tenant
		}
		return rows[i].gate < rows[j].gate
	})
	writeHelpType(b, "fak_tenant_admission_shed_total",
		"Cumulative per-tenant admission refusals by gate family: rate = per-tenant request-rate bucket, inflight = per-tenant request-count cap, token = per-tenant rolling-window token allotment.",
		"counter")
	for _, r := range rows {
		fmt.Fprintf(b, "fak_tenant_admission_shed_total{tenant=%q,gate=%q} %d\n", promQuote(r.tenant), promQuote(r.gate), r.n)
	}
}

// admitStreamedTurn is beginServedAdmission plus the refusal both streaming surfaces own
// identically: a refused admission is logged with the surface's own `lane` word, answered on w as
// an upstream error, and reported ok=false — the caller's cue to stop and return "response
// owned". On ok=true the caller MUST defer the returned lease's Release, exactly as it would with
// beginServedAdmission directly; the lease is nil-safe when no admission control is attached.
func (s *Server) admitStreamedTurn(ctx context.Context, w http.ResponseWriter, lane string, turn servedSessionTurn, messages []agent.Message, tools []agent.ToolDef, maxTokens int) (*AdmissionLease, bool) {
	lease, err := s.beginServedAdmission(ctx, turn, messages, tools, maxTokens)
	if err != nil {
		s.logf("gateway: scheduler admission refused (%s): %v", lane, err)
		s.writeUpstreamErr(w, err)
		return nil, false
	}
	return lease, true
}

// beginServedAdmission is the served request's admission boundary, coarsest bound
// first: the per-principal request-rate bucket (the Server's requestRateGate, #14453 —
// TensorFold borrow, integer ns-token credit on a monotonic clock, consulted ahead of
// EVERYTHING so a request arriving faster than its principal's rate is shed before it
// can queue, hold, or reserve; the one-token debit stands once admitted and a
// later-stage refusal cancels it) — then the request-count inflight gate (the Server's
// inflightGate, #14453 — TensorFold borrow, global/per-key/per-principal caps on
// concurrent requests, consulted ahead of the rest so a request that cannot fit the
// node's inflight caps never queues or reserves) — then the
// scheduler slot (admissionCtl, #35); a queued request must not hold token budget while
// it waits — then the caller's OWN per-principal allotment (principalTokenRates, #5379),
// then the shared provider token window (tokenRateGate, #2019). A shed at any stage
// frees everything the earlier stages granted. With no gate attached it is inert (nil
// lease, nil error) and the request path is byte-for-byte historical.
//
// The per-principal allotment is checked BEFORE the shared provider window on purpose: a
// tenant already over its own cap must be shed without first reserving — and briefly
// holding — a slice of the budget every other tenant is competing for. The reverse order
// would let a tenant that is going to be refused anyway still push the shared window
// toward saturation.
func (s *Server) beginServedAdmission(ctx context.Context, turn servedSessionTurn, messages []agent.Message, tools []agent.ToolDef, maxTokens int, queuedObserver ...func()) (*AdmissionLease, error) {
	if s == nil {
		return nil, nil
	}
	// Charge the output budget the planner will actually decode, after the window clamp.
	maxTokens = servedAdmissionMaxTokens(messages, tools, maxTokens, inKernelContextWindow(s.planner))
	var onQueued func()
	if len(queuedObserver) > 0 {
		onQueued = queuedObserver[0]
	}
	s.admissionMu.RLock()
	c := s.admissionCtl
	g := s.tokenRateGate
	b := s.principalTokenRates
	cap, fraction := s.warmupCapacity, s.warmupReserveFraction
	rg := s.requestRateGate
	ig := s.inflightGate
	s.admissionMu.RUnlock()
	prl := s.principalRateLimiterInstance()
	// The per-principal request-rate bucket (TensorFold borrow) is consulted FIRST —
	// coarser than even the request-count inflight gate: a host-level arrival-rate bound
	// sheds before any hold is taken, so a refusal here frees nothing. The one-token
	// debit stands once admitted (the request consumed rate budget at admission); a
	// later-stage refusal CANCELS it (the provider was never called), and the seat rides
	// the request's single lease-release path like the inflight hold. A Server with no
	// installed gate leaves the request path byte-for-byte historical.
	var rateHold *RateLease
	if rg != nil {
		p := principalFromContext(ctx)
		var err error
		rateHold, err = rg.Take(p, 1)
		if err != nil {
			return nil, &AdmissionError{Verdict: VerdictShed, Reason: rateShedReason(err)}
		}
	}
	preallocCeiling := c.preallocCeiling()
	var prlHold *PrincipalAdmissionLease
	if prl != nil {
		estTokens := int64(estimateServedAdmissionTokensWithCap(messages, tools, maxTokens, preallocCeiling))
		var err error
		prlHold, err = prl.Acquire(ctx, PrincipalAdmissionRequest{
			Principal: principalFromContext(ctx),
			Tokens:    estTokens,
		})
		if err != nil {
			rateHold.Cancel()
			return nil, err
		}
	}
	// Zero disables the controller's token limit, so a refused fixed-state
	// derive must stop here rather than install zero or retain a default budget.
	// Validate the SAME captured controller used for Acquire: a concurrent
	// replacement must not check one stream bound then acquire under another.
	if err := fixedWarmupCapacityAdmissionError(cap, c, fraction); err != nil {
		prlHold.Cancel()
		rateHold.Cancel() // nil-safe: the provider was never called
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, err
	}
	if c == nil && g == nil && b == nil && ig == nil && rateHold == nil && prlHold == nil {
		return nil, nil
	}
	// The request-count inflight gate (TensorFold borrow) is consulted ahead of the
	// scheduler slot — the coarsest COUNT bound: a request that cannot even fit the
	// node's inflight caps must not queue, reserve a slot, or touch any tenant budget.
	// TensorFold keys its per-key caps by the verified key digest — the request's
	// principal; fak's authenticated principal IS the keyset-bound identity, so both
	// axes take it. A host using the kernel directly may pass a finer key.
	var hold *InflightLease
	if ig != nil {
		p := principalFromContext(ctx)
		var err error
		hold, err = ig.Acquire(p, p)
		if err != nil {
			prlHold.Cancel()
			rateHold.Cancel() // nil-safe: refund the rate token — the provider was never called
			return nil, &AdmissionError{Verdict: VerdictShed, Reason: inflightShedReason(err)}
		}
	}
	var lease *AdmissionLease
	if c != nil {
		var err error
		timePhase(turn.turnCost, turncost.PhaseAdmission, func() {
			req := SeqRequest{
				TraceID:  turn.traceID,
				Priority: turn.state.Priority,
				Tokens:   estimateServedAdmissionTokensWithCap(messages, tools, maxTokens, preallocCeiling),
			}
			// The ingress context already carries the effective client deadline.
			// Preserve that absolute boundary for the controller's existing EDF
			// tiebreak; do not restart the original budget after request preparation.
			if ctx != nil {
				if deadline, ok := ctx.Deadline(); ok {
					req.CreatedAt = time.Now()
					req.DecodeTTL = deadline.Sub(req.CreatedAt)
				}
			}
			lease, err = acquireObserved(ctx, c, req, onQueued)
		})
		if err != nil {
			prlHold.Cancel()
			rateHold.Cancel() // nil-safe: refund the rate token — the provider was never called
			hold.Release()    // nil-safe: free the inflight hold charging nothing
			return nil, err
		}
	}
	estimate := estimateServedTokenUsageWithCap(messages, tools, maxTokens, preallocCeiling)
	var res *TokenReservation
	if b != nil {
		var err error
		// principalFromContext is "" for an unidentified caller; the book charges those to
		// its single shared allotment rather than to a fresh (bypassable) one.
		res, err = b.Admit(principalFromContext(ctx), estimate)
		if err != nil {
			prlHold.Cancel()
			rateHold.Cancel() // nil-safe: refund the rate token — the provider was never called
			hold.Release()    // nil-safe: free the inflight hold charging nothing
			lease.Release()   // nil-safe: free the scheduler slot this tenant's cap refused to feed
			return nil, err
		}
	}
	if g != nil {
		shared, err := g.Admit(estimate)
		if err != nil {
			// The provider window refused, so the provider is never called: cancel (charge
			// nothing) rather than Release (charge the estimate) the allotment this tenant
			// held for one instant — a neighbour's saturation must not spend its budget.
			prlHold.Cancel()
			rateHold.Cancel() // nil-safe: refund the rate token — the provider was never called
			res.cancel()
			hold.Release() // nil-safe: free the inflight hold charging nothing
			lease.Release()
			return nil, err
		}
		shared.linked = res // settle/release the allotment in lockstep with the shared window
		res = shared
	}
	if res != nil {
		if lease == nil {
			lease = &AdmissionLease{}
		}
		lease.tokenRes = res
	}
	// Tie the inflight hold's release to the request's single lease-release path: ride
	// the TokenReservation linked chain when a token reservation exists, or become the
	// lease's sole tokenRes when it does not (the beginCausalEmbeddingAdmission
	// precedent). A double Release cannot double-decrement: every carrier settles under
	// its own sync.Once.
	if hold != nil {
		tail := res
		for tail != nil && tail.linked != nil {
			tail = tail.linked
		}
		if tail != nil {
			tail.linked = hold.head
		} else {
			if lease == nil {
				lease = &AdmissionLease{}
			}
			lease.tokenRes = hold.head
		}
	}
	// Tie the rate seat's release to the SAME single lease-release path as the inflight
	// hold: the request consumed rate budget at admission, so the seat lives until the
	// request's lease releases (a later-stage refusal already cancelled it above, which
	// is idempotent against this release). Ride the linked chain when one exists, or
	// become the lease's sole tokenRes when it does not.
	if rateHold != nil {
		if lease == nil {
			lease = &AdmissionLease{}
		}
		tail := lease.tokenRes
		for tail != nil && tail.linked != nil {
			tail = tail.linked
		}
		if tail != nil {
			tail.linked = rateHold.head
		} else {
			lease.tokenRes = rateHold.head
		}
	}
	if prlHold != nil {
		if lease == nil {
			lease = &AdmissionLease{}
		}
		tail := lease.tokenRes
		for tail != nil && tail.linked != nil {
			tail = tail.linked
		}
		if tail != nil {
			tail.linked = prlHold.head
		} else {
			lease.tokenRes = prlHold.head
		}
	}
	return lease, nil
}

// inflightShedReason maps the live inflight gate's closed refusal classes onto the shed
// reason a client sees, naming WHICH class fired (global / key / capacity) — the
// actionable difference between "the node is full" and "your key is over its cap". The
// wording follows the borrowed upstream operator messages; HTTP mapping stays 429
// through admissionErrorStatus.
func inflightShedReason(err error) string {
	switch {
	case errors.Is(err, ErrInflightGlobal):
		return "inflight global cap: too many model requests in progress; retry after a request finishes"
	case errors.Is(err, ErrInflightKey):
		return "inflight per-key cap: too many model requests in progress for this key; retry after a request finishes"
	case errors.Is(err, ErrInflightCapacity):
		return "inflight principal capacity: request admission capacity reached; retry after the indicated interval"
	default:
		return "inflight admission refused"
	}
}

// rateShedReason maps the live rate gate's closed refusal classes onto the shed reason a
// client sees, naming WHICH class fired — the actionable difference between "you are
// sending requests too fast, wait N seconds" and "the node's rate-table is full". The
// wording follows the borrowed upstream operator messages; HTTP mapping stays 429
// through admissionErrorStatus.
func rateShedReason(err error) string {
	switch {
	case errors.Is(err, ErrRequestRateLimited):
		if ra, ok := RetryAfterSeconds(err); ok {
			return fmt.Sprintf("request rate limit: model request rate exceeded; retry after %d second(s)", ra)
		}
		return "request rate limit: model request rate exceeded; retry after the indicated interval"
	case errors.Is(err, ErrRequestRateCapacity):
		return "request rate principal capacity: request admission capacity reached; retry after the indicated interval"
	default:
		return "request rate admission refused"
	}
}

type admissionAcquireResult struct {
	lease *AdmissionLease
	err   error
}

func acquireObserved(ctx context.Context, c *AdmissionController, req SeqRequest, onQueued func()) (*AdmissionLease, error) {
	if onQueued == nil {
		return c.Acquire(ctx, req)
	}
	result := make(chan admissionAcquireResult, 1)
	go func() {
		lease, err := c.Acquire(ctx, req)
		result <- admissionAcquireResult{lease: lease, err: err}
	}()
	ticker := time.NewTicker(5 * time.Millisecond)
	defer ticker.Stop()
	queued := false
	for {
		select {
		case got := <-result:
			return got.lease, got.err
		case <-ticker.C:
			if queued {
				continue
			}
			receipt, ok := c.LastAdmissionDecision(req.TraceID)
			if ok && receipt.Verdict == VerdictQueued.String() {
				queued = true
				onQueued()
			}
		case <-ctx.Done():
			got := <-result
			return got.lease, got.err
		}
	}
}

// servedPromptChars is the raw character volume of one served turn's prompt side —
// messages plus tool schemas — shared by the scheduler gate's single-axis estimate and
// the token-rate gate's input/output split.
func servedPromptChars(messages []agent.Message, tools []agent.ToolDef) int {
	chars := 0
	for _, m := range messages {
		chars += len(m.Role) + len(m.Content) + len(m.ToolCallID) + len(m.Name)
		if m.FunctionCall != nil {
			chars += len(m.FunctionCall.Name) + len(m.FunctionCall.Arguments)
		}
		for _, tc := range m.ToolCalls {
			chars += len(tc.ID) + len(tc.Type) + len(tc.Function.Name) + len(tc.Function.Arguments)
		}
	}
	for _, t := range tools {
		chars += len(t.Type) + len(t.Function.Name) + len(t.Function.Description) + len(t.Function.Parameters)
	}
	return chars
}

func estimateServedAdmissionTokens(messages []agent.Message, tools []agent.ToolDef, maxTokens int) int {
	return estimateServedAdmissionTokensWithCap(messages, tools, maxTokens, DefaultPreallocCeiling)
}

// servedPromptTokenEstimate is the admission gate's pre-tokenization prompt size: one token per
// four characters, never zero for a non-empty prompt.
func servedPromptTokenEstimate(messages []agent.Message, tools []agent.ToolDef) int {
	chars := servedPromptChars(messages, tools)
	tokens := chars / 4
	if chars > 0 && tokens == 0 {
		tokens = 1
	}
	return tokens
}

// servedAdmissionMaxTokens applies the in-kernel context clamp to the output budget the
// admission gate charges. Without it a prompt that fits the served window is still charged
// its full max_tokens reservation, which can exceed the scheduler token budget and be refused
// as context_length_exceeded although the planner would clamp and decode. The clamp is only
// applied when the planner reports a window (in-kernel); upstream planners keep their own
// limits. When the estimate says the prompt cannot fit, the request is left unchanged and the
// planner decides from exact token counts.
func servedAdmissionMaxTokens(messages []agent.Message, tools []agent.ToolDef, maxTokens int, window int) int {
	if window <= 0 || maxTokens <= 0 {
		return maxTokens
	}
	effective, err := agent.ClampMaxNewToContextWindow(window, servedPromptTokenEstimate(messages, tools), maxTokens)
	if err != nil {
		return maxTokens
	}
	return effective
}

func estimateServedAdmissionTokensWithCap(messages []agent.Message, tools []agent.ToolDef, maxTokens int, preallocCeiling int) int {
	tokens := servedPromptTokenEstimate(messages, tools)
	if preallocCeiling <= 0 {
		preallocCeiling = DefaultPreallocCeiling
	}
	if maxTokens > 0 {
		gen := maxTokens
		if gen > preallocCeiling {
			gen = preallocCeiling
		}
		tokens += gen
	} else {
		tokens++
	}
	if tokens <= 0 {
		return 1
	}
	return tokens
}

func sampleMaxTokens(opts []agent.SampleOpt) int {
	var sp agent.SampleParams
	for _, opt := range opts {
		if opt != nil {
			opt(&sp)
		}
	}
	if sp.MaxTokens == nil {
		return 0
	}
	return *sp.MaxTokens
}

func admissionErrorStatus(err error) (status int, code, msg string, ok bool) {
	var capacityErr *fixedWarmupCapacityError
	if errors.As(err, &capacityErr) {
		return http.StatusServiceUnavailable, "warmup_capacity_unavailable", capacityErr.Error(), true
	}
	var ae *AdmissionError
	if !errors.As(err, &ae) {
		return 0, "", "", false
	}
	switch ae.Verdict {
	case VerdictRefused:
		reason := strings.TrimSpace(ae.Reason)
		if reason == "" {
			reason = "request envelope exceeds capacity"
		}
		return http.StatusBadRequest, "context_length_exceeded", reason, true
	case VerdictShed:
		msg := "scheduler overloaded — back off and retry"
		// A token-rate shed (#2019) names the provider cap that fired so the client's
		// backoff can be informed; the historical slot shed carries no reason.
		if reason := strings.TrimSpace(ae.Reason); reason != "" {
			msg += ": " + reason
		}
		return http.StatusTooManyRequests, "scheduler_overloaded", msg, true
	case VerdictDenied:
		reason := strings.TrimSpace(ae.Reason)
		if reason == "" {
			reason = "trust verdict denied admission"
		}
		return http.StatusForbidden, "scheduler_admission_denied",
			"scheduler admission denied: " + reason, true
	default:
		return http.StatusServiceUnavailable, "scheduler_unavailable",
			"scheduler admission refused", true
	}
}
