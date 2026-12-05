package gateway

import (
	"context"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/kvbudget"
	"github.com/anthony-chaudhary/fak/internal/session"
)

const DefaultPreallocCeiling = 2048

type AdmissionMode uint8

const (
	AdmissionModePriority AdmissionMode = iota
	AdmissionModeEDF
	AdmissionModeSLO
)

type AdmissionPolicy struct {
	// Mode is opt-in. Unrecognized values preserve the default ordering.
	Mode               AdmissionMode
	MaxNumSeqs         int
	TokenBudget        int
	PrefillTokenBudget int
	// TokenBudgetProvenance tracks the source of the token budget ("default", "measured", or "explicit").
	TokenBudgetProvenance string
	MaxWaiting            int
	MaxQueuedTokens       int
	AgingRounds           int
	PreallocCeiling       int
}

func DefaultAdmissionPolicy() AdmissionPolicy {
	return AdmissionPolicy{
		MaxNumSeqs:            256,
		TokenBudget:           8192,
		TokenBudgetProvenance: "default",
		MaxWaiting:            1024,
		MaxQueuedTokens:       65536,
		AgingRounds:           1,
		PreallocCeiling:       DefaultPreallocCeiling,
	}
}

func (p AdmissionPolicy) preallocCeiling() int {
	if p.PreallocCeiling <= 0 {
		return DefaultPreallocCeiling
	}
	return p.PreallocCeiling
}

func (c *AdmissionController) preallocCeiling() int {
	if c == nil {
		return DefaultPreallocCeiling
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.policy.preallocCeiling()
}

type WarmupCapacityReporter interface {
	WarmupCapacity() (kvbudget.WarmupCapacity, bool)
}

type AdmissionTrust struct {
	// Deny, when true, rejects the request regardless of headroom (VerdictDenied).
	Deny   bool
	Reason string
}

type SeqRequest struct {
	TraceID      string
	SessionID    string
	Priority     int
	Tokens       int
	Trust        AdmissionTrust
	CreatedAt    time.Time
	DecodeTTL    time.Duration
	Deadline     time.Time
	PromptTokens int
	ContextTier  string
}

const DefaultTenantTokenBucket = time.Minute

type TenantTokenWindow struct {
	Window       time.Duration
	Bucket       time.Duration
	InputWeight  int
	OutputWeight int
}

// baseTraceID strips any "#..." suffix from traceID and trims space.
func baseTraceID(traceID string) string {
	traceID = strings.TrimSpace(traceID)
	if idx := strings.Index(traceID, "#"); idx != -1 {
		traceID = traceID[:idx]
	}
	return strings.TrimSpace(traceID)
}

func admissionSuffixMatch(cand, prefix string) bool {
	if !strings.HasPrefix(cand, prefix) {
		return false
	}
	suffix := cand[len(prefix):]
	if suffix == "" || strings.Contains(suffix, "#") {
		return false
	}
	for _, r := range suffix {
		if r < '0' || r > '9' {
			return false
		}
	}
	return true
}

// AdmissionVerdict is the outcome of offering a request to the gate.
type AdmissionVerdict uint8

const (
	VerdictAdmitted AdmissionVerdict = iota
	VerdictQueued
	VerdictShed
	// VerdictDenied: a per-tenant trust verdict rejected admission (the governance gate).
	VerdictDenied
	VerdictExpired
	// VerdictRefused: the request envelope is statically impossible (e.g. req.Tokens > capacity).
	VerdictRefused
)

func (v AdmissionVerdict) String() string {
	switch v {
	case VerdictAdmitted:
		return "admitted"
	case VerdictQueued:
		return "queued"
	case VerdictShed:
		return "shed"
	case VerdictDenied:
		return "denied"
	case VerdictExpired:
		return "expired"
	case VerdictRefused:
		return "refused"
	}
	return "unknown"
}

func (v AdmissionVerdict) HTTPStatus() int {
	switch v {
	case VerdictShed:
		return http.StatusTooManyRequests
	case VerdictDenied:
		return http.StatusForbidden
	case VerdictExpired:
		return http.StatusGatewayTimeout
	case VerdictRefused:
		return http.StatusBadRequest
	default:
		return 0
	}
}

type AdmissionStats struct {
	Running       int
	Waiting       int
	TokensInUse   int
	QueuedTokens  int
	MaxWaitRounds int64
	Admitted      int64
	Queued        int64
	Shed          int64
	Denied        int64
	Expired       int64
	Refused       int64
}

const admissionDecisionHistory = 64

type AdmissionReservation struct {
	// Scope names the capacity axis the reservation holds (e.g. "tokens", "fleet_tokens").
	Scope string
	// Tokens is the estimated token footprint reserved on this scope.
	Tokens int
	// Bytes is the estimated byte footprint when an exact basis exists; 0 otherwise.
	Bytes int64
}

type AdmissionDecisionReceipt struct {
	TraceID string
	// SessionID is the caller's session/trace grouping (base trace, suffix stripped).
	SessionID string
	// Tokens is the request's estimated/planned token footprint charged to the gate.
	Tokens int
	// Priority is the request's raw priority (lower is higher, Priority-ascending).
	Priority int
	// Verdict is the outcome token (AdmissionVerdict.String()).
	Verdict      string
	Admitted     bool
	Budget       string
	Reason       string
	At           time.Time
	Reservations []AdmissionReservation
}

const reservationObservationHistory = 64

type ReservationObservation struct {
	// TraceID is the hinted session's trace id, as the scheduler's table reports it.
	TraceID string
	// Prefix is the exact KV prefix identity the advisory reservation holds.
	Prefix     string
	Generation uint64
	// Action is the lifecycle token: "created" | "expired" | "canceled".
	Action string
	// Reason is a non-empty human-readable token for the transition.
	Reason string
	At     time.Time
}

type trackedReservation struct {
	sourceRev         uint64
	generation        uint64
	expiresAtUnixNano int64
}

type AdmissionController struct {
	mu                 sync.Mutex
	policy             AdmissionPolicy
	budgets            []batchBudget // independent capacity axes folded for every admission
	waiting            []waitEntry   // waiting queue, re-sorted by effective priority each round
	queuedTokens       int           // Σ waiting[*].req.Tokens, maintained incrementally (#10727)
	round              int64         // monotone admission-round counter (drives aging)
	seq                uint64        // internal per-request suffix for duplicate caller traces
	clock              func() time.Time
	table              *session.Table
	scheduler          *session.Scheduler
	pool               *session.Pool
	orderPolicy        session.Policy
	sloEstimate        func(tokens int) time.Duration
	credits            map[string]int64
	tenantWindow       TenantTokenWindow
	tenantTokens       map[string]map[time.Time]int
	reservationObs     []ReservationObservation
	reservationTracked map[string]trackedReservation
	reservationGen     uint64
	tierPool           *kvbudget.TierPool
	tierLeases         map[string]kvbudget.TierLease
	leaseToTrace       map[uint64]string

	// Lock-free reservation CAS state: high 32 bits = running seqs, low 32 bits = running tokens.
	resvState          atomic.Uint64
	waitingCount       atomic.Int64
	queuedTokensAtomic atomic.Int64
	customBudgets      bool
	fastCfg            atomic.Pointer[admissionFastConfig]

	// Atomic cumulative counters for lock-free Stats() and hot-path accounting.
	admittedTotal atomic.Int64
	queuedTotal   atomic.Int64
	shedTotal     atomic.Int64
	deniedTotal   atomic.Int64
	refusedTotal  atomic.Int64
	expiredTotal  atomic.Int64

	// Per-lane sharded slot rings for active running requests.
	lanes [numAdmissionLanes]admissionLaneRing

	// Lock-free bounded ring for admission decision receipts (admissionDecisionHistory).
	decisionRing [admissionDecisionHistory]atomic.Pointer[AdmissionDecisionReceipt]
	decisionSeq  atomic.Uint64
}

const (
	numAdmissionLanes    = 64
	admissionLaneRingCap = 64
)

type admissionFastConfig struct {
	maxNumSeqs  int
	tokenBudget int
	eligible    bool
}

type admissionLaneSlot struct {
	traceID  string
	req      SeqRequest
	occupied bool
}

type admissionLaneRing struct {
	mu       sync.Mutex
	slots    [admissionLaneRingCap]admissionLaneSlot
	head     int
	overflow map[string]SeqRequest
	_        [64]byte // cache-line padding to avoid false sharing across lanes
}

// reservationKey builds the (trace, prefix) identity the reservation readback is keyed on.
func reservationKey(traceID, prefix string) string {
	return traceID + "\x00" + prefix
}

type waitEntry struct {
	req           SeqRequest
	enqueuedRound int64
	ready         chan struct{}
	ctx           context.Context // Acquire caller; nil for context-free Offer entries
}

// NewAdmissionController builds a gate under the given policy.
func NewAdmissionController(p AdmissionPolicy) *AdmissionController {
	if p.TokenBudgetProvenance == "" {
		p.TokenBudgetProvenance = "default"
	}
	c := newAdmissionControllerWithBudgets(p, admissionBatchBudgets(p)...)
	c.mu.Lock()
	c.customBudgets = false
	c.refreshFastConfigLocked()
	c.mu.Unlock()
	return c
}

// Policy returns a snapshot of the configured admission policy.
func (c *AdmissionController) Policy() AdmissionPolicy {
	if c == nil {
		return AdmissionPolicy{}
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.policy
}

// TokenBudgetProvenance returns the provenance of the admission token budget ("default", "measured", or "explicit").
func (c *AdmissionController) TokenBudgetProvenance() string {
	if c == nil {
		return ""
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	prov := c.policy.TokenBudgetProvenance
	if prov == "" {
		return "default"
	}
	return prov
}

// SetTokenBudgetWithProvenance updates the token budget and records its provenance.
func (c *AdmissionController) SetTokenBudgetWithProvenance(budget int, provenance string) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.policy.TokenBudget = budget
	c.policy.TokenBudgetProvenance = provenance
	c.syncTokenBudgetLocked()
	c.refreshFastConfigLocked()
}

func (c *AdmissionController) syncTokenBudgetLocked() {
	budgets := make([]batchBudget, 0, len(c.budgets)+1)
	for _, b := range c.budgets {
		if b == nil {
			continue
		}
		check := b(batchBudgetSnapshot{}, SeqRequest{})
		if check.budget == "tokens" {
			continue
		}
		budgets = append(budgets, b)
	}
	if c.policy.TokenBudget > 0 {
		budgets = append(budgets, tokenBatchBudget(c.policy.TokenBudget))
	}
	c.budgets = budgets
}

// SetMaxWaiting dynamically updates the waiting queue admission limit.
func (c *AdmissionController) SetMaxWaiting(n int) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.policy.MaxWaiting = n
}

// MaxWaiting returns the current waiting queue admission limit.
func (c *AdmissionController) MaxWaiting() int {
	if c == nil {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.policy.MaxWaiting
}

func newAdmissionControllerWithBudgets(p AdmissionPolicy, budgets ...batchBudget) *AdmissionController {
	c := &AdmissionController{
		policy:        p,
		budgets:       append([]batchBudget(nil), budgets...),
		credits:       make(map[string]int64),
		customBudgets: true,
	}
	c.refreshFastConfigLocked()
	return c
}

func (c *AdmissionController) refreshFastConfigLocked() {
	eligible := !c.customBudgets &&
		c.clock == nil &&
		c.pool == nil &&
		c.tierPool == nil &&
		c.tenantWindow.Window <= 0
	c.fastCfg.Store(&admissionFastConfig{
		maxNumSeqs:  c.policy.MaxNumSeqs,
		tokenBudget: c.policy.TokenBudget,
		eligible:    eligible,
	})
}

func packResvState(seqs, tokens int) uint64 {
	if seqs < 0 {
		seqs = 0
	}
	if tokens < 0 {
		tokens = 0
	}
	return (uint64(uint32(seqs)) << 32) | uint64(uint32(tokens))
}

func unpackResvState(v uint64) (seqs, tokens int) {
	return int(uint32(v >> 32)), int(uint32(v))
}

func (c *AdmissionController) tryReserveCAS(tokens, maxNumSeqs, tokenBudget int) bool {
	if tokens < 0 || tokens >= (1<<31) {
		return false
	}
	for {
		cur := c.resvState.Load()
		seqs, toks := unpackResvState(cur)
		if maxNumSeqs > 0 && seqs+1 > maxNumSeqs {
			return false
		}
		if tokenBudget > 0 && toks+tokens > tokenBudget {
			return false
		}
		if seqs+1 >= (1<<31) || toks+tokens >= (1<<31) {
			return false
		}
		next := packResvState(seqs+1, toks+tokens)
		if c.resvState.CompareAndSwap(cur, next) {
			return true
		}
	}
}

func (c *AdmissionController) addResvCAS(deltaSeqs, deltaTokens int) {
	for {
		cur := c.resvState.Load()
		seqs, toks := unpackResvState(cur)
		next := packResvState(seqs+deltaSeqs, toks+deltaTokens)
		if c.resvState.CompareAndSwap(cur, next) {
			return
		}
	}
}

func (c *AdmissionController) tryAddTokensCAS(deltaTokens, tokenBudget int) (int, bool) {
	if deltaTokens <= 0 || deltaTokens >= (1<<31) {
		return 0, false
	}
	for {
		cur := c.resvState.Load()
		seqs, toks := unpackResvState(cur)
		if tokenBudget > 0 && toks+deltaTokens > tokenBudget {
			return toks, false
		}
		if toks+deltaTokens >= (1 << 31) {
			return toks, false
		}
		next := packResvState(seqs, toks+deltaTokens)
		if c.resvState.CompareAndSwap(cur, next) {
			return toks + deltaTokens, true
		}
	}
}

func (c *AdmissionController) releaseReserveCAS(deltaSeqs, deltaTokens int) {
	for {
		cur := c.resvState.Load()
		seqs, toks := unpackResvState(cur)
		next := packResvState(seqs-deltaSeqs, toks-deltaTokens)
		if c.resvState.CompareAndSwap(cur, next) {
			return
		}
	}
}

func (c *AdmissionController) runningCounts() (seqs, tokens int) {
	return unpackResvState(c.resvState.Load())
}

func (c *AdmissionController) syncWaitingAtomicLocked() {
	c.waitingCount.Store(int64(len(c.waiting)))
	c.queuedTokensAtomic.Store(int64(c.queuedTokens))
}

func laneIndex(traceID string) int {
	key := baseTraceID(traceID)
	if key == "" {
		key = traceID
	}
	var h uint32 = 2166136261
	for i := 0; i < len(key); i++ {
		h ^= uint32(key[i])
		h *= 16777619
	}
	return int(h & (numAdmissionLanes - 1))
}

func (c *AdmissionController) putRunning(req SeqRequest) {
	lane := &c.lanes[laneIndex(req.TraceID)]
	lane.mu.Lock()
	defer lane.mu.Unlock()
	// Update in-place if already present.
	for i := 0; i < admissionLaneRingCap; i++ {
		if lane.slots[i].occupied && lane.slots[i].traceID == req.TraceID {
			lane.slots[i].req = req
			return
		}
	}
	if lane.overflow != nil {
		if _, ok := lane.overflow[req.TraceID]; ok {
			lane.overflow[req.TraceID] = req
			return
		}
	}
	// Insert into first free ring slot starting at head.
	for off := 0; off < admissionLaneRingCap; off++ {
		idx := (lane.head + off) & (admissionLaneRingCap - 1)
		if !lane.slots[idx].occupied {
			lane.slots[idx] = admissionLaneSlot{traceID: req.TraceID, req: req, occupied: true}
			lane.head = (idx + 1) & (admissionLaneRingCap - 1)
			return
		}
	}
	if lane.overflow == nil {
		lane.overflow = make(map[string]SeqRequest)
	}
	lane.overflow[req.TraceID] = req
}

func (c *AdmissionController) hasRunning(traceID string) bool {
	_, ok := c.getRunning(traceID)
	return ok
}

func (c *AdmissionController) getRunning(traceID string) (SeqRequest, bool) {
	lane := &c.lanes[laneIndex(traceID)]
	lane.mu.Lock()
	defer lane.mu.Unlock()
	for i := 0; i < admissionLaneRingCap; i++ {
		if lane.slots[i].occupied && lane.slots[i].traceID == traceID {
			return lane.slots[i].req, true
		}
	}
	if lane.overflow != nil {
		req, ok := lane.overflow[traceID]
		return req, ok
	}
	return SeqRequest{}, false
}

func (c *AdmissionController) updateRunningByExactOrBase(traceID string, fn func(req *SeqRequest) error) (bool, error) {
	lane := &c.lanes[laneIndex(traceID)]
	lane.mu.Lock()
	defer lane.mu.Unlock()
	for i := 0; i < admissionLaneRingCap; i++ {
		if lane.slots[i].occupied && lane.slots[i].traceID == traceID {
			req := lane.slots[i].req
			err := fn(&req)
			if err == nil {
				lane.slots[i].req = req
			}
			return true, err
		}
	}
	if lane.overflow != nil {
		if req, ok := lane.overflow[traceID]; ok {
			err := fn(&req)
			if err == nil {
				lane.overflow[traceID] = req
			}
			return true, err
		}
	}
	for i := 0; i < admissionLaneRingCap; i++ {
		if lane.slots[i].occupied && baseTraceID(lane.slots[i].traceID) == traceID {
			req := lane.slots[i].req
			err := fn(&req)
			if err == nil {
				lane.slots[i].req = req
			}
			return true, err
		}
	}
	for tid, req := range lane.overflow {
		if baseTraceID(tid) == traceID {
			err := fn(&req)
			if err == nil {
				lane.overflow[tid] = req
			}
			return true, err
		}
	}
	return false, nil
}

func (c *AdmissionController) deleteRunning(traceID string) (SeqRequest, bool) {
	lane := &c.lanes[laneIndex(traceID)]
	lane.mu.Lock()
	defer lane.mu.Unlock()
	for i := 0; i < admissionLaneRingCap; i++ {
		if lane.slots[i].occupied && lane.slots[i].traceID == traceID {
			req := lane.slots[i].req
			lane.slots[i] = admissionLaneSlot{}
			return req, true
		}
	}
	if lane.overflow != nil {
		if req, ok := lane.overflow[traceID]; ok {
			delete(lane.overflow, traceID)
			return req, true
		}
	}
	return SeqRequest{}, false
}

func (c *AdmissionController) runningSnapshot() []SeqRequest {
	var out []SeqRequest
	for i := range c.lanes {
		lane := &c.lanes[i]
		lane.mu.Lock()
		for j := 0; j < admissionLaneRingCap; j++ {
			if lane.slots[j].occupied {
				out = append(out, lane.slots[j].req)
			}
		}
		for _, req := range lane.overflow {
			out = append(out, req)
		}
		lane.mu.Unlock()
	}
	return out
}

func (c *AdmissionController) forEachRunningDelete(fn func(traceID string, req SeqRequest) bool) {
	for i := range c.lanes {
		lane := &c.lanes[i]
		lane.mu.Lock()
		for j := 0; j < admissionLaneRingCap; j++ {
			if lane.slots[j].occupied && fn(lane.slots[j].traceID, lane.slots[j].req) {
				lane.slots[j] = admissionLaneSlot{}
			}
		}
		for tid, req := range lane.overflow {
			if fn(tid, req) {
				delete(lane.overflow, tid)
			}
		}
		lane.mu.Unlock()
	}
}

func (c *AdmissionController) recordDecision(req SeqRequest, verdict AdmissionVerdict, budget, reason string, at time.Time) {
	if c == nil {
		return
	}
	rec := AdmissionDecisionReceipt{
		TraceID:      req.TraceID,
		SessionID:    req.SessionID,
		Tokens:       req.Tokens,
		Priority:     req.Priority,
		Verdict:      verdict.String(),
		Admitted:     verdict == VerdictAdmitted,
		Budget:       budget,
		Reason:       reason,
		At:           at,
		Reservations: []AdmissionReservation{{Scope: "tokens", Tokens: req.Tokens}},
	}
	idx := (c.decisionSeq.Add(1) - 1) % admissionDecisionHistory
	c.decisionRing[idx].Store(&rec)
}

// recordDecisionLocked retains one admission decision receipt in the bounded lock-free ring.
func (c *AdmissionController) recordDecisionLocked(req SeqRequest, verdict AdmissionVerdict, budget, reason string) {
	if c == nil {
		return
	}
	c.recordDecision(req, verdict, budget, reason, c.nowLocked())
}

func (c *AdmissionController) decisionCount() int {
	if c == nil {
		return 0
	}
	n := c.decisionSeq.Load()
	if n > admissionDecisionHistory {
		return admissionDecisionHistory
	}
	return int(n)
}

func (c *AdmissionController) LastAdmissionDecision(traceID string) (AdmissionDecisionReceipt, bool) {
	if c == nil {
		return AdmissionDecisionReceipt{}, false
	}
	key := strings.TrimSpace(traceID)
	seq := c.decisionSeq.Load()
	if seq == 0 {
		return AdmissionDecisionReceipt{}, false
	}
	limit := seq
	if limit > admissionDecisionHistory {
		limit = admissionDecisionHistory
	}
	// First pass: exact TraceID match, newest-first.
	for off := uint64(0); off < limit; off++ {
		idx := (seq - 1 - off) % admissionDecisionHistory
		p := c.decisionRing[idx].Load()
		if p != nil && p.TraceID == key {
			rec := *p
			rec.Reservations = append([]AdmissionReservation(nil), rec.Reservations...)
			return rec, true
		}
	}
	// Second pass: suffixed receipt whose base matches the bare id, newest-first.
	if key != "" {
		base := baseTraceID(key)
		prefix := key + "#"
		for off := uint64(0); off < limit; off++ {
			idx := (seq - 1 - off) % admissionDecisionHistory
			p := c.decisionRing[idx].Load()
			if p == nil {
				continue
			}
			match := admissionSuffixMatch(p.TraceID, prefix)
			if !match && key != base && base != "" {
				match = baseTraceID(p.TraceID) == base
			}
			if match {
				rec := *p
				rec.Reservations = append([]AdmissionReservation(nil), rec.Reservations...)
				return rec, true
			}
		}
	}
	return AdmissionDecisionReceipt{}, false
}

func (c *AdmissionController) ReservationObservations() []ReservationObservation {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]ReservationObservation(nil), c.reservationObs...)
}

func (c *AdmissionController) recordReservationObservationLocked(o ReservationObservation) {
	if len(c.reservationObs) >= reservationObservationHistory {
		copy(c.reservationObs, c.reservationObs[1:])
		c.reservationObs = c.reservationObs[:len(c.reservationObs)-1]
	}
	c.reservationObs = append(c.reservationObs, o)
}

func (c *AdmissionController) scanReservationsLocked() {
	if c.scheduler == nil || c.table == nil {
		return
	}
	now := c.nowLocked()
	nowNs := now.UTC().UnixNano()
	got := c.scheduler.ReserveKnownComing(now)

	if c.reservationTracked == nil {
		c.reservationTracked = map[string]trackedReservation{}
	}

	present := make(map[string]struct{}, len(got))
	for _, r := range got {
		key := reservationKey(r.TraceID, r.Prefix)
		present[key] = struct{}{}

		prior, tracked := c.reservationTracked[key]
		if tracked {
			live := prior.expiresAtUnixNano > nowNs
			if live {
				c.reservationTracked[key] = trackedReservation{
					sourceRev:         r.SourceRev,
					generation:        prior.generation,
					expiresAtUnixNano: r.ExpiresAtUnixNano,
				}
				continue
			}
			c.recordReservationObservationLocked(ReservationObservation{
				TraceID:    r.TraceID,
				Prefix:     r.Prefix,
				Generation: prior.generation,
				Action:     "expired",
				Reason:     "advisory reservation reclaimed at expiry",
				At:         now,
			})
		}
		c.reservationGen++
		gen := c.reservationGen
		c.reservationTracked[key] = trackedReservation{
			sourceRev:         r.SourceRev,
			generation:        gen,
			expiresAtUnixNano: r.ExpiresAtUnixNano,
		}
		c.recordReservationObservationLocked(ReservationObservation{
			TraceID:    r.TraceID,
			Prefix:     r.Prefix,
			Generation: gen,
			Action:     "created",
			Reason:     "known-coming hint reserved advisory prefix",
			At:         now,
		})
	}

	for key, prior := range c.reservationTracked {
		if _, ok := present[key]; ok {
			continue
		}
		action, reason := "canceled", "known-coming hint withdrawn before arrival"
		if liveHintMatches(c.table, prior.traceID(key), prior.prefix(key)) {
			action, reason = "expired", "advisory reservation reclaimed at expiry"
		}
		c.recordReservationObservationLocked(ReservationObservation{
			TraceID:    prior.traceID(key),
			Prefix:     prior.prefix(key),
			Generation: prior.generation,
			Action:     action,
			Reason:     reason,
			At:         now,
		})
		delete(c.reservationTracked, key)
	}
}

func liveHintMatches(tbl *session.Table, trace, prefix string) bool {
	if tbl == nil {
		return false
	}
	st := tbl.Get(trace)
	return st.Intent.ArrivingInMillis > 0 && st.Intent.Prefix == prefix && !st.Intent.WillDiscard
}

// traceID returns the trace half of a reservation key built by reservationKey.
func (t trackedReservation) traceID(key string) string {
	if i := strings.IndexByte(key, 0); i >= 0 {
		return key[:i]
	}
	return key
}

// prefix returns the prefix half of a reservation key built by reservationKey.
func (t trackedReservation) prefix(key string) string {
	if i := strings.IndexByte(key, 0); i >= 0 {
		return key[i+1:]
	}
	return ""
}
