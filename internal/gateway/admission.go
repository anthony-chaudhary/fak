package gateway

// admission.go — the fak-NATIVE serving node's ADMISSION / PRIORITY / FAIRNESS gate
// (issue #35, under #36). This is the policy layer that sits ABOVE the native
// continuous-batching iteration loop (modelengine.NativeScheduler) — the waiting/running
// queues, the admission gate, request priority, the starvation guard, and the gateway
// backpressure surface — so a fak-native worker SHEDS GRACEFULLY under load instead of
// degrading unboundedly, and so the trust layer has a native admission gate to attach a
// per-tenant verdict to.
//
// WHY IT EXISTS — the gap it closes. modelengine.NativeScheduler.Admit appends EVERY
// offered request to the shared StepBatch loop the instant it arrives ("no admission
// control / fairness" — its own honest fence), and the gateway request path has only a
// body cap + socket timeouts ("no max-concurrency, no 429/backpressure"). So an
// overloaded native node cannot shed: it queues unboundedly behind the planner. This
// file is the missing gate — a pure, deterministic admission POLICY the native loop and
// the gateway consult, expressed in the repo's house form (a value type + a small set of
// total methods, stdlib-only, off the request path, no hidden clock or randomness) so it
// is unit-testable to an exact admission sequence, like batchsched.go.
//
// SHAPE (vLLM V1 / SGLang parity). Requests are OFFERED to the gate, which classifies
// each into the waiting queue (or sheds/denies it); Schedule then promotes waiting
// requests into the running set in EFFECTIVE-PRIORITY order while the token budget and
// the max-num-seqs cap have headroom. Splitting Offer (classify) from Schedule (promote)
// keeps priority+aging the single place admission ORDER is decided — the same posture
// session.Scheduler takes toward the drive-state Table.
//
//   - Admission budget: a request enters the running set only while the running set has
//     token-budget headroom (Σ running tokens + the request's footprint ≤ TokenBudget)
//     AND the running count is below max-num-seqs. Until paged KV lands the budget is the
//     token footprint alone (the issue's "admit on the token budget alone"); the KV-block
//     half attaches to the same Tokens axis once it is exact.
//   - Priority dequeue: the waiting queue is served lowest-Priority-value first (matching
//     the session snapshot's Priority-ascending convention), ties broken by older enqueue
//     round then TraceID — fully deterministic.
//   - Starvation guard (no-starvation guarantee): a waiting request's EFFECTIVE priority
//     improves by one for every AgingRounds rounds it is passed over, so it climbs
//     monotonically toward the head and is admitted within a BOUNDED number of rounds once
//     a slot frees — even under a continuous flood of higher-priority arrivals. With aging
//     off that flood starves it; TestAdmissionNoStarvation asserts both directions.
//   - Backpressure: when a request cannot be admitted now AND the waiting queue is already
//     at its bound, it is SHED (VerdictShed → HTTP 429), replacing the unbounded-queue
//     behavior. A per-tenant trust verdict can DENY admission outright (VerdictDenied).
//
// HONEST FENCE — what this is NOT (yet). This is the admission POLICY plus its L2
// serving-metrics fragment (running/waiting/admitted/rejected counts) and the live
// gateway lease wrapper: a host wires a controller onto the Server with
// SetAdmissionController, served requests acquire a lease before the planner runs,
// VerdictShed maps to HTTP 429, and renderMetrics folds WriteMetrics into the shared
// serving-metrics surface (writeAdmissionMetrics). With no controller attached the
// surface is inert (no fak_sched_* series) and the request path is byte-for-byte
// historical. It runs no model and moves no KV. The KV-block budget, preemption /
// KV swap-out, and the cross-replica router are explicit non-goals here (separate
// sibling seeds).

import (
	"context"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/enginestep"
	"github.com/anthony-chaudhary/fak/internal/kvbudget"
	"github.com/anthony-chaudhary/fak/internal/session"
	"github.com/anthony-chaudhary/fak/pkg/deadlineadmit"
)

// DefaultPreallocCeiling is the per-request ceiling on generation tokens preallocated
// at admission (anti-hog preallocation cap, #5268; field-borrow from TGI v3).
// A request with max_tokens above this ceiling preallocates up to this ceiling at
// admission, top-up re-admitting in chunks via Grow as it generates.
const DefaultPreallocCeiling = 2048

// AdmissionMode selects the primary waiting-queue ordering. The zero value keeps
// the existing priority/aging or separately configured weighted-fair policy.
type AdmissionMode uint8

const (
	AdmissionModePriority AdmissionMode = iota
	// AdmissionModeEDF serves the earliest effective deadline first. It takes
	// precedence over weighted-fair ordering; equal or absent deadlines retain
	// priority/aging and deterministic FIFO tie-breaking. Deadline-free requests
	// follow deadline-bearing work, so EDF does not promise them bounded waiting.
	AdmissionModeEDF
	// AdmissionModeSLO serves the waiter closest to violating its own SLO
	// first: each SLO-bearing waiter is ranked by its expected SLO-violation
	// margin (deadlineadmit.SloRank over waited time, predicted service time,
	// and SLO target), and the largest margin is promoted first. Waiters
	// without an SLO target are excluded from the ranking and served in
	// arrival order behind every ranked waiter (the aibrix SLOQueue's
	// no-SLO-info FIFO fallback). Equal margins fall back to arrival order
	// then TraceID. Adapted from vllm-project/aibrix
	// pkg/plugins/gateway/queue/slo_queue.go @ a89b94a574b2.
	AdmissionModeSLO
)

// AdmissionPolicy holds the admission knobs. Each cap is disabled by a non-positive value
// (so a test can isolate a single axis); DefaultAdmissionPolicy fills shipping defaults.
type AdmissionPolicy struct {
	// Mode is opt-in. Unrecognized values preserve the default ordering.
	Mode AdmissionMode
	// MaxNumSeqs caps the running set (vLLM's max-num-seqs): no request is admitted while
	// the running count is at this bound. ≤0 disables the seq cap.
	MaxNumSeqs int
	// TokenBudget caps the sum of the running set's token footprints (the num-batched-tokens
	// admission budget; until paged KV lands this is the whole budget). ≤0 disables it.
	TokenBudget int
	// PrefillTokenBudget caps the prompt tokens admitted in one Schedule round, independent
	// of TokenBudget (TGI's prefill_budget beside its token_budget). A waiter whose prompt
	// would push the round's admitted prompt tokens over it stays queued for a later round;
	// the round's first admission always proceeds so an oversized prompt cannot starve.
	// ≤0 disables it.
	PrefillTokenBudget int
	// TokenBudgetProvenance tracks the source of the token budget ("default", "measured", or "explicit").
	TokenBudgetProvenance string
	// MaxWaiting bounds the waiting queue. A request that cannot be admitted now is shed
	// (429) once the queue is at this bound — the backpressure limit. ≤0 = unbounded
	// (never sheds; the historical "queue forever" behavior).
	MaxWaiting int
	// MaxQueuedTokens caps the cumulative token volume across all currently waiting
	// requests in the queue (vLLM max_num_queued_tokens TTFT-QoS queue admission cap, #10727).
	// A request that would cause queued tokens to exceed this ceiling is shed (429)
	// before long-prompt floods destroy TTFT service levels for concurrent requests.
	// ≤0 disables this bound.
	MaxQueuedTokens int
	// AgingRounds is the starvation guard: a waiting request's effective priority improves
	// by one for every AgingRounds rounds it is passed over. ≤0 disables aging (raw
	// priority stands and a higher-priority flood can starve a low-priority waiter).
	AgingRounds int
	// PreallocCeiling caps the generation tokens preallocated at admission time
	// (anti-hog preallocation cap, #5268). Decouples the preallocated generation
	// budget from requested max_tokens. ≤0 defaults to DefaultPreallocCeiling.
	PreallocCeiling int
}

// DefaultAdmissionPolicy returns the shipping defaults: a 256-sequence running cap (the
// vLLM V1 default), an 8192-token batched-admission budget, a 1024-deep waiting bound
// before shedding, a 65536-token queued volume cap, aging every round so no waiter
// is ever starved, and a 2048-token generation preallocation ceiling (#5268).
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

// WarmupCapacityReporter is the optional interface a planner implements when it
// can report measured warmup capacity directly.
type WarmupCapacityReporter interface {
	WarmupCapacity() (kvbudget.WarmupCapacity, bool)
}

// AdmissionTrust is the per-tenant trust/SLA verdict hook (the L3 governance seam,
// #504-532). HOOK + SEAM ONLY: the verdict SOURCE is out of scope here; the admission
// decision merely CARRIES it so the governance layer can later gate (or reprioritize)
// admission. A denying verdict rejects admission outright — the one behavior wired now.
type AdmissionTrust struct {
	// Deny, when true, rejects the request regardless of headroom (VerdictDenied).
	Deny bool
	// Reason names the denial (a closed-vocabulary token the governance layer sets),
	// surfaced on the rejection so a client/operator learns why. Empty when Deny is false.
	Reason string
}

// SeqRequest is one request offered to the gate — a sequence the native continuous-
// batching loop would run. Priority is lower-is-higher (Priority-ascending, like the
// session snapshot). Tokens is the footprint charged against the token budget (prompt +
// planned decode; the KV-block estimate folds onto this axis once paged KV is exact).
type SeqRequest struct {
	TraceID   string
	SessionID string
	Priority  int
	Tokens    int
	Trust     AdmissionTrust
	CreatedAt time.Time
	DecodeTTL time.Duration
	// Deadline is an optional absolute admission-ordering target. The earlier of
	// Deadline and CreatedAt+DecodeTTL is used when both are present. It does not
	// replace context cancellation or change DecodeTTL expiration semantics.
	Deadline time.Time
	// PromptTokens is the prefill share of Tokens, charged against PrefillTokenBudget.
	// ≤0 charges all of Tokens.
	PromptTokens int
	// ContextTier optionally pins the request to a named KV tier ("master", "worker", "micro").
	// When empty and a TierPool is attached, it is auto-classified via TierPool.Classify(Tokens).
	ContextTier string
}

// DefaultTenantTokenBucket is the sliding-window bucket granularity a
// TenantTokenWindow normalizes to when it leaves Bucket unset.
const DefaultTenantTokenBucket = time.Minute

// TenantTokenWindow is the borrowed VTC per-tenant token-fairness tracker config
// (vllm-project/aibrix pkg/plugins/gateway/algorithms/vtc/token_tracker.go @
// a89b94a574b2, Apache-2.0, ADAPT): a sliding window over per-tenant weighted
// token charges, so a placement consumer can weight tenants by the tokens they
// owe. Window ≤ 0 disables the tracker; Bucket ≤ 0 normalizes to
// DefaultTenantTokenBucket; non-positive weights fall back to the vtc-basic
// defaults (input 1, output 2).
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

// admissionSuffixMatch reports whether cand is exactly prefix followed by the controller's
// own single numeric suffix (prefix is "<bare-id>#"). It rejects a candidate that merely
// shares a textual prefix but carries a further "#" segment — "foo" must not resolve the
// stored "foo#bar#1".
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
	// VerdictAdmitted: the request entered the running set immediately (headroom was free
	// and no one was ahead of it in the waiting queue).
	VerdictAdmitted AdmissionVerdict = iota
	// VerdictQueued: no headroom now, but the waiting queue had room — the request waits
	// and a later Schedule promotes it in priority order.
	VerdictQueued
	// VerdictShed: the request could not be admitted and the waiting queue is at its bound —
	// the node sheds rather than queue unboundedly (the gateway maps this to HTTP 429).
	VerdictShed
	// VerdictDenied: a per-tenant trust verdict rejected admission (the governance gate).
	VerdictDenied
	// VerdictExpired: the individual request's DecodeTTL expired while waiting or decoding,
	// shedding only this request without killing the scheduler or other requests.
	VerdictExpired
	// VerdictRefused: the request envelope is statically impossible (e.g. req.Tokens > capacity).
	VerdictRefused
)

// String renders a verdict as its lowercase token; an out-of-range value renders
// "unknown" rather than panicking, matching the package's other enums.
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

// HTTPStatus maps a verdict to the wire status a gateway returns the client: an overload
// shed is 429 (Too Many Requests, the backpressure signal), a trust denial is 403, and an
// admitted/queued request carries no refusal (0 — the request proceeds or waits).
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

// AdmissionStats is a snapshot of the gate's live gauges plus its cumulative counters —
// the running/waiting counts (and admitted/rejected) the L2 serving-metrics schema exports
// so a fleet router / autoscaler can read per-worker load.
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

// admissionDecisionHistory is the fixed bound on retained per-trace admission decisions —
// the durable record never grows unboundedly (#13120).
const admissionDecisionHistory = 64

// AdmissionReservation is one scope's estimated footprint held by an admitted request — the
// reservation view of a receipt. Tokens is the token axis the gate actually charges today;
// Bytes is a per-scope byte estimate only when the controller holds an exact basis for one.
// A zero Bytes means "no byte estimate available", never a fabricated fit.
type AdmissionReservation struct {
	// Scope names the capacity axis the reservation holds (e.g. "tokens", "fleet_tokens").
	Scope string
	// Tokens is the estimated token footprint reserved on this scope.
	Tokens int
	// Bytes is the estimated byte footprint when an exact basis exists; 0 otherwise.
	Bytes int64
}

// AdmissionDecisionReceipt is the durable, per-request record of ONE admission decision
// bound to its trace id (#13120). It is observability only: it changes no admission policy,
// KV budget, allocator, or backend behavior. Every field is a snapshot taken at the
// decision boundary under the controller lock.
type AdmissionDecisionReceipt struct {
	// TraceID is the request's identity AFTER the controller assigned its unique suffix, so
	// two concurrent requests for the same served session remain distinguishable.
	TraceID string
	// SessionID is the caller's session/trace grouping (base trace, suffix stripped).
	SessionID string
	// Tokens is the request's estimated/planned token footprint charged to the gate.
	Tokens int
	// Priority is the request's raw priority (lower is higher, Priority-ascending).
	Priority int
	// Verdict is the outcome token (AdmissionVerdict.String()).
	Verdict  string
	Admitted bool
	Budget   string
	Reason   string
	At       time.Time
	// Reservations is the estimated reservation by scope. Today the token axis is the only
	// exact one, so it carries at most the token scope; it is empty when the controller
	// holds no exact per-scope basis rather than guessing bytes.
	Reservations []AdmissionReservation
}

// reservationObservationHistory is the fixed bound on retained reservation lifecycle
// observations — the advisory readback never grows unboundedly (#13388), mirroring the
// admissionDecisionHistory ring above.
const reservationObservationHistory = 64

// ReservationObservation is the bounded readback of ONE reservation lifecycle event
// observed while driving the scheduler's advisory known-coming scan from the served
// admission path. It is observability only: it never grants capacity or authorizes
// memory access, and it never claims a verified cache hit.
type ReservationObservation struct {
	// TraceID is the hinted session's trace id, as the scheduler's table reports it.
	TraceID string
	// Prefix is the exact KV prefix identity the advisory reservation holds.
	Prefix string
	// Generation is a monotonic per-controller identity for this (trace, prefix),
	// incremented on every create so create→expire→re-create is distinguishable.
	Generation uint64
	// Action is the lifecycle token: "created" | "expired" | "canceled".
	Action string
	// Reason is a non-empty human-readable token for the transition.
	Reason string
	// At is the ONE captured scan time for the round; every observation minted in the
	// same round shares this identical value.
	At time.Time
}

// trackedReservation is the controller's retained prior-state record for one (trace,
// prefix) pair, so a later round can detect the created / expired / re-created
// transitions without re-minting a "created" for a hold that never lapsed. A hold's
// identity is its (trace, prefix); the generation is minted once per distinct hold and
// survives unrelated table writes.
type trackedReservation struct {
	// sourceRev is the table revision the live hold was minted from, retained as
	// readback provenance (the lifecycle decision itself keys on the expiry boundary).
	sourceRev  uint64
	generation uint64
	// expiresAtUnixNano is the tracked hold's expiry boundary: while it is in the
	// future the hold is live (an unchanged hint mints nothing), and once it passes
	// the same scan reports an "expired" reclaim before re-creating.
	expiresAtUnixNano int64
}

// AdmissionController is the admission/priority/fairness gate over the native loop. The
// zero value is not usable — build one with NewAdmissionController. It is safe for
// concurrent use (the gateway request path and the loop both touch it).
//
// Hot-path concurrency: steady-state Offer/Acquire/Complete/Stats use lock-free
// reservation CAS (resvState) and per-lane slot rings (lanes) so C2048 requests do not
// serialize on the global controller mutex when the waiting queue is empty.
type AdmissionController struct {
	mu           sync.Mutex
	policy       AdmissionPolicy
	budgets      []batchBudget // independent capacity axes folded for every admission
	waiting      []waitEntry   // waiting queue, re-sorted by effective priority each round
	queuedTokens int           // Σ waiting[*].req.Tokens, maintained incrementally (#10727)
	round        int64         // monotone admission-round counter (drives aging)
	seq          uint64        // internal per-request suffix for duplicate caller traces
	clock        func() time.Time
	table        *session.Table
	scheduler    *session.Scheduler
	pool         *session.Pool
	orderPolicy  session.Policy
	// sloEstimate predicts a waiting request's service time from its token
	// footprint for AdmissionModeSLO ranking. Nil (the default) means the gate
	// holds no rate basis: SLO mode then orders by deadline proximity alone
	// instead of fabricating an expectation. Guarded by mu like every other
	// controller field.
	sloEstimate func(tokens int) time.Duration
	credits     map[string]int64
	// tenantWindow is the normalized VTC per-tenant token-fairness window (zero
	// Window = disabled); tenantTokens maps tenant → window-bucket start → charged
	// weighted tokens. Both are guarded by mu like every other controller field;
	// neither affects admission capacity.
	tenantWindow TenantTokenWindow
	tenantTokens map[string]map[time.Time]int
	// reservationObs retains the most recent advisory reservation lifecycle events
	// (bounded ring of reservationObservationHistory entries, oldest-first), and
	// reservationTracked is the prior (trace, prefix) → {sourceRev, generation} state the
	// next scan compares against so an unchanged hint never re-mints a "created".
	// reservationGen is the monotonic per-controller generation counter. All are guarded
	// by mu like every other controller field; NONE of them affects admission capacity.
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

// waitEntry is one queued request plus the round it was enqueued, so aging can measure
// how long it has been passed over.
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

func (c *AdmissionController) getRunningByExactOrBase(traceID string) (string, SeqRequest, bool) {
	lane := &c.lanes[laneIndex(traceID)]
	lane.mu.Lock()
	defer lane.mu.Unlock()
	for i := 0; i < admissionLaneRingCap; i++ {
		if lane.slots[i].occupied && lane.slots[i].traceID == traceID {
			return traceID, lane.slots[i].req, true
		}
	}
	if lane.overflow != nil {
		if req, ok := lane.overflow[traceID]; ok {
			return traceID, req, true
		}
	}
	for i := 0; i < admissionLaneRingCap; i++ {
		if lane.slots[i].occupied && baseTraceID(lane.slots[i].traceID) == traceID {
			return lane.slots[i].traceID, lane.slots[i].req, true
		}
	}
	for tid, req := range lane.overflow {
		if baseTraceID(tid) == traceID {
			return tid, req, true
		}
	}
	return "", SeqRequest{}, false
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

// LastAdmissionDecision returns the most recent admission decision receipt retained for
// traceID, and whether one exists. It is the durable per-request read-back the serve path
// (or a diagnostic reader) consults; the returned slice is a copy so a caller cannot
// mutate controller state.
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

// ReservationObservations returns a copy of the retained advisory reservation lifecycle
// observations (oldest-first, bounded by reservationObservationHistory). It is the
// observability readback of the served path's drive of the scheduler's known-coming scan;
// a nil controller yields nil. The caller cannot mutate controller state.
func (c *AdmissionController) ReservationObservations() []ReservationObservation {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]ReservationObservation(nil), c.reservationObs...)
}

// recordReservationObservationLocked appends one lifecycle observation to the bounded ring,
// evicting the oldest once the ring is at its fixed bound. Caller holds c.mu.
func (c *AdmissionController) recordReservationObservationLocked(o ReservationObservation) {
	if len(c.reservationObs) >= reservationObservationHistory {
		copy(c.reservationObs, c.reservationObs[1:])
		c.reservationObs = c.reservationObs[:len(c.reservationObs)-1]
	}
	c.reservationObs = append(c.reservationObs, o)
}

// scanReservationsLocked drives the scheduler's advisory known-coming scan from the served
// admission round and records the bounded lifecycle readback. It captures the round's time
// EXACTLY ONCE — passing that same value to ReserveKnownComing and using it as every
// observation's At, so every event minted this round shares one identical timestamp:
//
//   - a (trace, prefix) the scan now holds for the first time, or under a source revision
//     that differs from the tracked one, mints ONE "created" observation for a fresh
//     generation. When a prior generation was tracked, it is retired first — as "expired"
//     when its hold was reclaimed at its expiry boundary (or superseded under a newer
//     revision), so a create→expire→re-create is distinguishable;
//   - an unchanged (trace, prefix) under the SAME source revision and a still-live expiry
//     mints nothing, so a repeated scan of a steady hint never duplicates a "created";
//   - a (trace, prefix) the controller tracked but the scan no longer reports is retired:
//     "expired" when the table still carries the same live hint (the hold was reclaimed at
//     its grace boundary), "canceled" when the hint vanished from the table (WillDiscard, a
//     cleared / changed intent, or a reclaimed prefix) before it ever arrived.
//
// A terminal hint (WillDiscard, empty Prefix, or non-positive ArrivingInMillis) never
// becomes a reservation, so it is never tracked and never observed.
//
// It is observability only: it never promotes a reservation (no PromoteReservation), never
// touches capacity, the running set, the token gauges, or the waiting queue, and with no
// bound table or scheduler it records nothing rather than fabricating a hold. Caller holds
// c.mu.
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
			// The hold's IDENTITY is (trace, prefix); a newer source revision for the SAME
			// prefix is an in-place refresh of a hold that never lapsed (e.g. an unrelated
			// TurnIntent field or a rank change bumped the table Rev). Refreshing the
			// tracked revision while minting NO event keeps a steady hint idempotent, so
			// the bounded readback records real lifecycle transitions rather than one
			// fabricated expire/create pair per table write.
			live := prior.expiresAtUnixNano > nowNs
			if live {
				c.reservationTracked[key] = trackedReservation{
					sourceRev:         r.SourceRev,
					generation:        prior.generation,
					expiresAtUnixNano: r.ExpiresAtUnixNano,
				}
				continue
			}
			// The prior hold lapsed at its expiry boundary and the still-live hint was
			// re-minted in the same scan: retire the old generation as "expired" before
			// minting the fresh one, so create→expire→re-create is distinguishable.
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

	// Retire tracked holds the scan no longer reports. A hint that still names the same
	// live prefix but is no longer held was RECLAIMED at its expiry boundary — a
	// self-timed end, so it is "expired". A hint that has vanished from the table
	// (WillDiscard, a cleared/changed intent, or a reclaimed prefix) was dropped before
	// it ever arrived — a cancel, not an expiry. Keeping the two tokens distinct is what
	// lets a reader tell "the grace window closed" from "the producer withdrew the hint".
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

// liveHintMatches reports whether the table still carries a live known-coming hint for
// (trace, prefix) — the same predicate reservationFromState applies, minus the clock-dependent
// arrival math (a still-present hint whose hold was reclaimed is an expiry, not a cancel).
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

// SetTable attaches or replaces the session table.
func (c *AdmissionController) SetTable(tbl *session.Table) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.table = tbl
}

// Table returns the configured session table.
func (c *AdmissionController) Table() *session.Table {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.table
}

// SetSequencer attaches or replaces the session scheduler.
func (c *AdmissionController) SetSequencer(sched *session.Scheduler) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.scheduler = sched
}

// Scheduler returns the configured session scheduler.
func (c *AdmissionController) Scheduler() *session.Scheduler {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.scheduler
}

// SetFleet attaches or replaces the fleet-wide token pool.
func (c *AdmissionController) SetFleet(pool *session.Pool) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.pool = pool
	c.syncFleetBudgetLocked()
	c.refreshFastConfigLocked()
}

// Pool returns the configured fleet-wide token pool.
func (c *AdmissionController) Pool() *session.Pool {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.pool
}

func (c *AdmissionController) syncFleetBudgetLocked() {
	budgets := make([]batchBudget, 0, len(c.budgets)+1)
	for _, b := range c.budgets {
		if b == nil {
			continue
		}
		check := b(batchBudgetSnapshot{}, SeqRequest{})
		if check.budget == "fleet_tokens" {
			continue
		}
		budgets = append(budgets, b)
	}
	if c.pool != nil {
		budgets = append(budgets, fleetBatchBudget(c.pool))
	}
	c.budgets = budgets
}

// SetOrder configures the admission queue scheduling policy.
func (c *AdmissionController) SetOrder(p session.Policy) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.orderPolicy = p
}

// Order returns the admission queue scheduling policy.
func (c *AdmissionController) Order() session.Policy {
	if c == nil {
		return session.StrictPriority
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.orderPolicy
}

// SetSLOEstimate attaches or replaces the service-time predictor that
// AdmissionModeSLO ranks waiters with: it maps a request's token footprint to
// its predicted service time. Pass nil to clear it; SLO mode then orders by
// deadline proximity alone (waited time against the target), never fabricating
// an expectation. Safe for concurrent use.
func (c *AdmissionController) SetSLOEstimate(est func(tokens int) time.Duration) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.sloEstimate = est
}

// AdmissionLease is the live request's hold on one admitted scheduler slot, plus (when a
// token-rate gate is wired, #2019) its reservation against the provider token window.
// Release is idempotent and schedules the next waiting request after freeing this
// request's budget.
type AdmissionLease struct {
	ctl      *AdmissionController
	traceID  string
	tokenRes *TokenReservation
	once     sync.Once
}

// Grow tops up the lease's token footprint by additionalTokens (issue #5268, TGI anti-hog
// borrow). When a long generation consumes its preallocated chunk and continues, Grow
// re-admits the next chunk against the live scheduler budget (and any token rate gate)
// instead of reserving the whole worst-case upfront. Partial failures roll back cleanly.
func (l *AdmissionLease) Grow(additionalTokens int) error {
	if l == nil || additionalTokens == 0 {
		return nil
	}
	if l.ctl != nil && l.traceID != "" {
		if err := l.ctl.Grow(l.traceID, additionalTokens); err != nil {
			return err
		}
	}
	if l.tokenRes != nil {
		if err := l.tokenRes.Grow(additionalTokens); err != nil {
			if l.ctl != nil && l.traceID != "" {
				l.ctl.refund(l.traceID, additionalTokens)
			}
			return err
		}
	}
	return nil
}

// Release frees the admitted request's token/sequence budget and promotes waiters. A
// token reservation never settled with real usage keeps its conservative estimate
// (TokenReservation.Release).
func (l *AdmissionLease) Release() {
	if l == nil {
		return
	}
	l.once.Do(func() {
		if l.ctl != nil && l.traceID != "" {
			l.ctl.completeAndSchedule(l.traceID)
		}
		l.tokenRes.Release()
	})
}

// SettleUsage feeds the provider's real, normalized usage back into the token-rate
// gate's window (#2019) and the admission controller (#5268) the moment a completion
// reports it, replacing the admission-time estimate. Safe on a nil lease or one with no
// token reservation; the scheduler slot itself is still freed by Release.
func (l *AdmissionLease) SettleUsage(u agent.Usage) {
	if l == nil {
		return
	}
	if l.ctl != nil && l.traceID != "" {
		total := u.TotalTokens
		if total <= 0 {
			total = u.PromptTokens + u.CompletionTokens
		}
		if total > 0 {
			l.ctl.Settle(l.traceID, total)
		}
	}
	l.tokenRes.Settle(tokenUsageFromAgent(u))
}

// AdmissionError is the typed served-path refusal returned when the live admission
// gate sheds overload or a trust verdict denies a request before the planner runs.
type AdmissionError struct {
	Verdict AdmissionVerdict
	Budget  string
	Reason  string
}

func (e *AdmissionError) Error() string {
	if e == nil {
		return "scheduler admission refused"
	}
	if e.Reason != "" {
		return "scheduler admission " + e.Verdict.String() + ": " + e.Reason
	}
	return "scheduler admission " + e.Verdict.String()
}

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

// SetTenantTokenWindow installs the borrowed VTC per-tenant token-fairness
// tracker (vllm-project/aibrix pkg/plugins/gateway/algorithms/vtc/
// token_tracker.go @ a89b94a574b2, Apache-2.0, ADAPT): when its Window is
// positive the gate charges each tenant's admission-time estimate into a
// sliding window of buckets; a zero/negative Window disables it and clears all
// tracked usage. Unset Bucket and non-positive weights normalize to the
// vtc-basic defaults (DefaultTenantTokenBucket, 1/2).
func (c *AdmissionController) SetTenantTokenWindow(w TenantTokenWindow) {
	c.mu.Lock()
	defer c.mu.Unlock()
	defer c.refreshFastConfigLocked()
	if w.Window <= 0 {
		c.tenantWindow = TenantTokenWindow{}
		c.tenantTokens = nil
		return
	}
	if w.Bucket <= 0 {
		w.Bucket = DefaultTenantTokenBucket
	}
	if w.InputWeight <= 0 {
		w.InputWeight = 1
	}
	if w.OutputWeight <= 0 {
		w.OutputWeight = 2
	}
	c.tenantWindow = w
}

// TenantTokenWindow returns the installed (normalized) tracker config; the zero
// value when the tracker is disabled.
func (c *AdmissionController) TenantTokenWindow() TenantTokenWindow {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.tenantWindow
}

// TenantTokens reports the tenant's live weighted-token total across its
// unexpired window buckets. It returns ok=false when the tracker is disabled or
// the tenant has no live charge — queued requests charge nothing until
// promoted, so a waiter never shows a total here.
func (c *AdmissionController) TenantTokens(tenant string) (int, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.tenantWindow.Window <= 0 {
		return 0, false
	}
	c.pruneTenantWindowsLocked(c.nowLocked())
	buckets := c.tenantTokens[tenant]
	total := 0
	for _, v := range buckets {
		total += v
	}
	return total, len(buckets) > 0
}

// TenantTokenExtrema reports the smallest and largest live per-tenant totals
// plus whether any tenant is tracked — the cross-tenant spread a placement
// consumer weights by owed tokens. It returns (0,0,false) when the tracker is
// disabled or no tenant carries a live charge.
func (c *AdmissionController) TenantTokenExtrema() (min, max int, active bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.tenantWindow.Window <= 0 {
		return 0, 0, false
	}
	c.pruneTenantWindowsLocked(c.nowLocked())
	for _, buckets := range c.tenantTokens {
		total := 0
		for _, v := range buckets {
			total += v
		}
		if !active {
			min, max, active = total, total, true
		} else if total < min || total > max {
			if total < min {
				min = total
			} else {
				max = total
			}
		}
	}
	return min, max, active
}

// chargeTenantTokensLocked records one request's admission-time estimate in its
// tenant's current window bucket: the prompt share at InputWeight plus the
// planned-decode share at OutputWeight, with a negative decode share clamped to
// zero instead of refunding the prompt. A disabled window tracks nothing.
// Caller holds c.mu.
func (c *AdmissionController) chargeTenantTokensLocked(req SeqRequest) {
	w := c.tenantWindow
	if w.Window <= 0 {
		return
	}
	prompt := req.promptTokens()
	decode := req.Tokens - prompt
	if decode < 0 {
		decode = 0
	}
	charge := prompt*w.InputWeight + decode*w.OutputWeight
	if charge <= 0 {
		return
	}
	tenant := req.SessionID
	if tenant == "" {
		tenant = baseTraceID(req.TraceID)
	}
	now := c.nowLocked()
	if c.tenantTokens == nil {
		c.tenantTokens = make(map[string]map[time.Time]int)
	}
	buckets := c.tenantTokens[tenant]
	if buckets == nil {
		buckets = make(map[time.Time]int)
		c.tenantTokens[tenant] = buckets
	}
	for b := range buckets {
		if now.Sub(b) >= w.Window {
			delete(buckets, b)
		}
	}
	buckets[now.Truncate(w.Bucket)] += charge
}

// pruneTenantWindowsLocked drops every bucket that has slid out of the window
// and removes tenants left with none. Caller holds c.mu.
func (c *AdmissionController) pruneTenantWindowsLocked(now time.Time) {
	w := c.tenantWindow
	if w.Window <= 0 || len(c.tenantTokens) == 0 {
		return
	}
	for tenant, buckets := range c.tenantTokens {
		for b := range buckets {
			if now.Sub(b) >= w.Window {
				delete(buckets, b)
			}
		}
		if len(buckets) == 0 {
			delete(c.tenantTokens, tenant)
		}
	}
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
		}
	}

	c.mu.Lock()
	defer c.mu.Unlock()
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
			c.recordReservationShedLocked(req, err)
			return VerdictShed
		}
		c.recordDecisionLocked(req, VerdictAdmitted, "", "")
		return VerdictAdmitted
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
		}
	}

	c.mu.Lock()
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
			c.recordReservationShedLocked(req, err)
			c.mu.Unlock()
			return nil, err
		}
		c.recordDecisionLocked(req, VerdictAdmitted, "", "")
		c.mu.Unlock()
		enginestep.Default.ObservePhase(enginestep.PhaseAdmissionWait, time.Since(waitStart))
		return &AdmissionLease{ctl: c, traceID: req.TraceID}, nil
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

	resolvedID, req, ok := c.getRunningByExactOrBase(traceID)
	if !ok {
		return fmt.Errorf("trace %q not running", traceID)
	}
	traceID = resolvedID

	if additionalTokens < 0 {
		tokens := -additionalTokens
		if tokens > req.Tokens {
			tokens = req.Tokens
		}
		req.Tokens -= tokens
		c.putRunning(req)
		c.releaseReserveCAS(0, tokens)
		if c.pool != nil {
			c.pool.Return(tokens)
		}
		c.scheduleLocked()
		return nil
	}

	_, curTokens := c.runningCounts()
	if c.policy.TokenBudget > 0 && curTokens+additionalTokens > c.policy.TokenBudget {
		c.shedTotal.Add(1)
		return &AdmissionError{
			Verdict: VerdictShed,
			Budget:  "tokens",
			Reason:  fmt.Sprintf("scheduler token budget exhausted (%d in use + %d requested > %d)", curTokens, additionalTokens, c.policy.TokenBudget),
		}
	}

	if c.pool != nil {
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
	}

	req.Tokens += additionalTokens
	c.putRunning(req)
	c.addResvCAS(0, additionalTokens)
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

	resolvedID, req, ok := c.getRunningByExactOrBase(traceID)
	if !ok {
		return
	}
	traceID = resolvedID

	if actualTokens < req.Tokens {
		diff := req.Tokens - actualTokens
		req.Tokens = actualTokens
		c.putRunning(req)
		c.releaseReserveCAS(0, diff)
		if c.pool != nil {
			c.pool.Return(diff)
		}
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

// schedMetricPrefix names the native serving scheduler's admission metric family — the L2
// serving-metrics schema's running/waiting/admitted/rejected counts (#35). It is kept
// distinct from fak_gateway_* (HTTP request path) and fak_kernel_* (tool-call adjudication)
// because admission is a third, distinct concern.
const schedMetricPrefix = "fak_sched_"

// WriteMetrics renders the gate's admission counts as Prometheus text into b — the shared
// L2 serving-metrics schema a fleet router / autoscaler reads to see per-worker load. It
// reuses the gateway's own metric writers so the format matches the rest of /metrics
// exactly. The host folds this into renderMetrics once the native scheduler is on the live
// serve path; until then it is the tested schema definition.
func (c *AdmissionController) WriteMetrics(b *strings.Builder) {
	st := c.Stats()
	writeHelpType(b, schedMetricPrefix+"running", "Sequences currently running (admitted) in the native serving scheduler.", "gauge")
	fmt.Fprintf(b, "%srunning %d\n", schedMetricPrefix, st.Running)
	writeHelpType(b, schedMetricPrefix+"waiting", "Sequences waiting for admission in the native serving scheduler.", "gauge")
	fmt.Fprintf(b, "%swaiting %d\n", schedMetricPrefix, st.Waiting)
	writeHelpType(b, schedMetricPrefix+"tokens_in_use", "Token admission budget currently held by the running set.", "gauge")
	fmt.Fprintf(b, "%stokens_in_use %d\n", schedMetricPrefix, st.TokensInUse)
	writeHelpType(b, schedMetricPrefix+"token_budget", "Configured token admission budget (0 = uncapped).", "gauge")
	prov := c.policy.TokenBudgetProvenance
	if prov == "" {
		prov = "default"
	}
	fmt.Fprintf(b, "%stoken_budget{provenance=\"%s\"} %d\n", schedMetricPrefix, prov, c.policy.TokenBudget)
	writeHelpType(b, schedMetricPrefix+"queued_tokens", "Token volume across sequences currently waiting for admission.", "gauge")
	fmt.Fprintf(b, "%squeued_tokens %d\n", schedMetricPrefix, st.QueuedTokens)
	writeHelpType(b, schedMetricPrefix+"max_num_seqs", "Configured max-num-seqs running-set cap (0 = uncapped).", "gauge")
	fmt.Fprintf(b, "%smax_num_seqs %d\n", schedMetricPrefix, c.policy.MaxNumSeqs)
	writeHelpType(b, schedMetricPrefix+"max_wait_rounds", "Oldest current waiter's age in admission rounds (starvation visibility).", "gauge")
	fmt.Fprintf(b, "%smax_wait_rounds %d\n", schedMetricPrefix, st.MaxWaitRounds)
	writeCounter(b, schedMetricPrefix+"admitted_total", "Requests promoted into the running set.", st.Admitted)
	writeCounter(b, schedMetricPrefix+"queued_total", "Requests placed on the waiting queue.", st.Queued)
	writeCounter(b, schedMetricPrefix+"shed_total", "Requests shed under overload (waiting queue at bound; HTTP 429).", st.Shed)
	writeCounter(b, schedMetricPrefix+"denied_total", "Requests rejected by a per-tenant trust verdict.", st.Denied)
	writeCounter(b, schedMetricPrefix+"refused_total", "Requests refused for impossible request envelopes (HTTP 400).", st.Refused)
}
