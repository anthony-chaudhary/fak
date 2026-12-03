package gateway

// rate_limit.go — per-principal leaky-bucket rate limiting (RPM + TPM + burst),
// honest HTTP 429 with Retry-After, and gateway admission wiring (fak#13158).

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"strconv"
	"strings"
	"sync"
	"time"
	"weak"
)

const (
	rateLimitMinuteNs uint64 = uint64(time.Minute)

	// DefaultPrincipalRateLimitSlots bounds distinct tracked principals so
	// caller-influenced identities cannot grow memory without bound.
	DefaultPrincipalRateLimitSlots = 1024
)

// ErrPrincipalRateLimited is satisfied by every per-principal leaky-bucket or
// fair-queue shed refusal.
var ErrPrincipalRateLimited = errors.New("gateway principal rate limit exceeded")

// PrincipalBudget configures per-minute leaky-bucket rates, burst allowances,
// and WFQ scheduling weight for one principal (or the default template).
// Zero or negative rate values disable that axis (0 = unlimited).
type PrincipalBudget struct {
	RequestsPerMinute int64
	RequestBurst      int64
	TokensPerMinute   int64
	TokenBurst        int64
	Weight            int
}

func (b PrincipalBudget) effectiveRequestBurst() int64 {
	if b.RequestsPerMinute <= 0 {
		return 0
	}
	if b.RequestBurst > 0 {
		return b.RequestBurst
	}
	perSec := (b.RequestsPerMinute + 59) / 60
	if perSec < 1 {
		return 1
	}
	return perSec
}

func (b PrincipalBudget) effectiveTokenBurst() int64 {
	if b.TokensPerMinute <= 0 {
		return 0
	}
	if b.TokenBurst > 0 {
		return b.TokenBurst
	}
	return b.TokensPerMinute
}

// PrincipalRateLimitConfig configures a PrincipalRateLimiter combining per-principal
// leaky-bucket RPM/TPM tracking with optional work-conserving WFQ queueing.
type PrincipalRateLimitConfig struct {
	Default        PrincipalBudget
	PerPrincipal   map[string]PrincipalBudget
	PrincipalSlots int
	FairQueue      FairQueueConfig
}

// RateLimitDecision reports the outcome of a leaky-bucket admission check.
type RateLimitDecision struct {
	Verdict           AdmissionVerdict
	Principal         string
	LimitedBy         string
	RetryAfter        time.Duration
	RetryAfterSeconds int
}

// PrincipalRateLimitError wraps a typed *AdmissionError (VerdictShed -> HTTP 429)
// together with a computable Retry-After delay surfaced as the HTTP Retry-After header.
type PrincipalRateLimitError struct {
	Admission         *AdmissionError
	Principal         string
	LimitedBy         string
	RetryAfter        time.Duration
	RetryAfterSeconds int
}

func (e *PrincipalRateLimitError) Error() string {
	if e == nil {
		return ErrPrincipalRateLimited.Error()
	}
	if e.Admission != nil {
		return e.Admission.Error()
	}
	return ErrPrincipalRateLimited.Error()
}

func (e *PrincipalRateLimitError) Unwrap() []error {
	if e == nil || e.Admission == nil {
		return []error{ErrPrincipalRateLimited}
	}
	return []error{e.Admission, ErrPrincipalRateLimited}
}

// RetryAfterHeader implements the gateway responseRetryAfter seam so writeUpstreamErr
// and surfaceUpstreamStatus write the exact Retry-After header on HTTP 429 responses.
func (e *PrincipalRateLimitError) RetryAfterHeader() string {
	if e == nil || e.RetryAfterSeconds <= 0 {
		return ""
	}
	return strconv.Itoa(e.RetryAfterSeconds)
}

// PrincipalRetryAfter extracts the exact RetryAfter duration and whole-second header value
// from a *PrincipalRateLimitError.
func PrincipalRetryAfter(err error) (time.Duration, int, bool) {
	var re *PrincipalRateLimitError
	if errors.As(err, &re) && re.RetryAfterSeconds > 0 {
		return re.RetryAfter, re.RetryAfterSeconds, true
	}
	return 0, 0, false
}

func newPrincipalRateLimitError(principal, limitedBy, detail string, wait time.Duration) *PrincipalRateLimitError {
	if wait <= 0 {
		wait = time.Second
	}
	sec := int((wait + time.Second - 1) / time.Second)
	if sec < 1 {
		sec = 1
	}
	subj := "unidentified caller"
	if principal == "__overflow__" {
		subj = "shared overflow principal"
	} else if principal != "" {
		subj = fmt.Sprintf("principal %q", principal)
	}
	reason := fmt.Sprintf("principal rate limit (%s) for %s: %s; retry after %ds", limitedBy, subj, detail, sec)
	return &PrincipalRateLimitError{
		Admission: &AdmissionError{
			Verdict: VerdictShed,
			Budget:  limitedBy,
			Reason:  reason,
		},
		Principal:         principal,
		LimitedBy:         limitedBy,
		RetryAfter:        wait,
		RetryAfterSeconds: sec,
	}
}

// u128 represents an unsigned 128-bit integer for overflow-free nanosecond-minute water levels.
type u128 struct {
	hi uint64
	lo uint64
}

func u128Mul64(a, b uint64) u128 {
	hi, lo := bits.Mul64(a, b)
	return u128{hi: hi, lo: lo}
}

func u128Add(a, b u128) u128 {
	lo, carry := bits.Add64(a.lo, b.lo, 0)
	hi, carry2 := bits.Add64(a.hi, b.hi, carry)
	if carry2 != 0 {
		return u128{hi: math.MaxUint64, lo: math.MaxUint64}
	}
	return u128{hi: hi, lo: lo}
}

func u128Sub(a, b u128) u128 {
	if u128Cmp(a, b) <= 0 {
		return u128{}
	}
	lo, borrow := bits.Sub64(a.lo, b.lo, 0)
	hi, _ := bits.Sub64(a.hi, b.hi, borrow)
	return u128{hi: hi, lo: lo}
}

func u128Cmp(a, b u128) int {
	if a.hi != b.hi {
		if a.hi < b.hi {
			return -1
		}
		return 1
	}
	if a.lo != b.lo {
		if a.lo < b.lo {
			return -1
		}
		return 1
	}
	return 0
}

func (v u128) isZero() bool { return v.hi == 0 && v.lo == 0 }

func u128DivCeil64(num u128, denom uint64) int64 {
	if denom == 0 || num.isZero() {
		return 0
	}
	if num.hi >= denom {
		return math.MaxInt64
	}
	q, rem := bits.Div64(num.hi, num.lo, denom)
	if rem > 0 {
		if q == math.MaxUint64 {
			return math.MaxInt64
		}
		q++
	}
	if q > math.MaxInt64 {
		return math.MaxInt64
	}
	return int64(q)
}

type principalBucketKey struct {
	class allotmentClass
	id    string
}

func (k principalBucketKey) label() string {
	switch k.class {
	case allotmentNamed:
		return k.id
	case allotmentOverflow:
		return "__overflow__"
	default:
		return ""
	}
}

type leakyPrincipalBucket struct {
	reqLevel u128
	tokLevel u128
	updated  time.Time
}

func drainLevel(level u128, ratePerMin int64, elapsed time.Duration) u128 {
	if level.isZero() || ratePerMin <= 0 || elapsed <= 0 {
		return level
	}
	drained := u128Mul64(uint64(elapsed), uint64(ratePerMin))
	return u128Sub(level, drained)
}

func checkAxis(drained u128, units, ratePerMin, burstUnits int64) (next u128, wait time.Duration, over bool) {
	if ratePerMin <= 0 || units <= 0 {
		return drained, 0, false
	}
	cost := u128Mul64(uint64(units), rateLimitMinuteNs)
	capLevel := u128Mul64(uint64(burstUnits), rateLimitMinuteNs)
	proposed := u128Add(drained, cost)
	if u128Cmp(proposed, capLevel) <= 0 {
		return proposed, 0, false
	}
	overflow := u128Sub(proposed, capLevel)
	if u128Cmp(cost, capLevel) > 0 && u128Cmp(overflow, cost) < 0 {
		overflow = cost
	}
	waitNs := u128DivCeil64(overflow, uint64(ratePerMin))
	if waitNs < 1 {
		waitNs = 1
	}
	return drained, time.Duration(waitNs), true
}

// PrincipalAdmissionRequest carries the caller identity, estimated token charge,
// and optional WFQ overrides for PrincipalRateLimiter.Acquire.
type PrincipalAdmissionRequest struct {
	Principal   string
	Tokens      int64
	Weight      int
	Preemptable bool
}

// PrincipalAdmissionLease holds an admitted request's leaky-bucket debit and WFQ slot.
type PrincipalAdmissionLease struct {
	limiter     *PrincipalRateLimiter
	principal   string
	tokens      int64
	fqLease     *FairQueueLease
	head        *TokenReservation
	cancelOnce  sync.Once
	releaseOnce sync.Once
}

// Preempted exposes the underlying WFQ preemption signal when FairQueue is active.
func (l *PrincipalAdmissionLease) Preempted() <-chan struct{} {
	if l == nil || l.fqLease == nil {
		return nil
	}
	return l.fqLease.Preempted()
}

// IsPreempted reports whether the underlying WFQ lease was preempted.
func (l *PrincipalAdmissionLease) IsPreempted() bool {
	if l == nil || l.fqLease == nil {
		return false
	}
	return l.fqLease.IsPreempted()
}

// Release frees the WFQ slot while keeping the consumed leaky-bucket rate charge.
func (l *PrincipalAdmissionLease) Release() {
	if l == nil {
		return
	}
	l.releaseOnce.Do(func() {
		if l.fqLease != nil {
			l.fqLease.Release()
		}
	})
}

// Cancel refunds the leaky-bucket rate charge AND releases the WFQ slot when a
// later admission stage rejects the request before execution.
func (l *PrincipalAdmissionLease) Cancel() {
	if l == nil {
		return
	}
	l.cancelOnce.Do(func() {
		if l.limiter != nil {
			l.limiter.Refund(l.principal, l.tokens)
		}
		l.Release()
	})
}

// PrincipalRateLimiter enforces per-principal leaky-bucket RPM and TPM budgets with
// burst allowances, computable 429 Retry-After delays, and work-conserving WFQ scheduling.
type PrincipalRateLimiter struct {
	mu           sync.Mutex
	cfg          PrincipalRateLimitConfig
	slots        int
	now          func() time.Time
	buckets      map[principalBucketKey]*leakyPrincipalBucket
	namedCount   int
	sheds        map[string]uint64
	admitted     uint64
	rejectedRPM  uint64
	rejectedTPM  uint64
	fairQueue    *FairQueueScheduler
	fairQueueOn  bool
	perPrincipal map[string]PrincipalBudget
}

// NewPrincipalRateLimiter constructs a PrincipalRateLimiter from cfg.
func NewPrincipalRateLimiter(cfg PrincipalRateLimitConfig) *PrincipalRateLimiter {
	slots := cfg.PrincipalSlots
	if slots <= 0 {
		slots = DefaultPrincipalRateLimitSlots
	}
	pp := make(map[string]PrincipalBudget, len(cfg.PerPrincipal))
	fqWeights := make(map[string]int, len(cfg.FairQueue.Weights)+len(cfg.PerPrincipal))
	for k, w := range cfg.FairQueue.Weights {
		if w > 0 {
			fqWeights[k] = w
		}
	}
	for k, b := range cfg.PerPrincipal {
		pp[k] = b
		if b.Weight > 0 {
			if _, exists := fqWeights[k]; !exists {
				fqWeights[k] = b.Weight
			}
		}
	}
	fqCfg := cfg.FairQueue
	fqCfg.Weights = fqWeights
	if fqCfg.DefaultWeight <= 0 && cfg.Default.Weight > 0 {
		fqCfg.DefaultWeight = cfg.Default.Weight
	}
	fqOn := fqCfg.MaxConcurrency > 0 || fqCfg.MaxInFlightTokens > 0
	return &PrincipalRateLimiter{
		cfg:          cfg,
		slots:        slots,
		now:          time.Now,
		buckets:      make(map[principalBucketKey]*leakyPrincipalBucket),
		sheds:        make(map[string]uint64),
		fairQueue:    NewFairQueueScheduler(fqCfg),
		fairQueueOn:  fqOn,
		perPrincipal: pp,
	}
}

// SetClock overrides both the leaky-bucket clock and the WFQ aging clock for deterministic tests.
func (l *PrincipalRateLimiter) SetClock(now func() time.Time) {
	if l == nil || now == nil {
		return
	}
	l.mu.Lock()
	l.now = now
	l.mu.Unlock()
	l.fairQueue.SetClock(now)
}

// FairQueue returns the underlying WFQ scheduler.
func (l *PrincipalRateLimiter) FairQueue() *FairQueueScheduler {
	if l == nil {
		return nil
	}
	return l.fairQueue
}

func (l *PrincipalRateLimiter) budgetForLocked(key principalBucketKey) PrincipalBudget {
	if key.class == allotmentNamed {
		if b, ok := l.perPrincipal[key.id]; ok {
			return b
		}
	}
	return l.cfg.Default
}

func (l *PrincipalRateLimiter) bucketForLocked(rawPrincipal string, now time.Time) (principalBucketKey, *leakyPrincipalBucket, PrincipalBudget) {
	id := strings.TrimSpace(rawPrincipal)
	var key principalBucketKey
	if id == "" {
		key = principalBucketKey{class: allotmentUnidentified}
	} else {
		key = principalBucketKey{class: allotmentNamed, id: id}
	}

	if b := l.buckets[key]; b != nil {
		return key, b, l.budgetForLocked(key)
	}

	if key.class == allotmentNamed && l.namedCount >= l.slots {
		l.sweepDrainedLocked(now)
		if l.namedCount >= l.slots {
			key = principalBucketKey{class: allotmentOverflow}
			if b := l.buckets[key]; b != nil {
				return key, b, l.budgetForLocked(key)
			}
		}
	}

	b := &leakyPrincipalBucket{updated: now}
	l.buckets[key] = b
	if key.class == allotmentNamed {
		l.namedCount++
	}
	return key, b, l.budgetForLocked(key)
}

func (l *PrincipalRateLimiter) sweepDrainedLocked(now time.Time) {
	for k, b := range l.buckets {
		if k.class != allotmentNamed {
			continue
		}
		budget := l.budgetForLocked(k)
		elapsed := now.Sub(b.updated)
		reqDrained := drainLevel(b.reqLevel, budget.RequestsPerMinute, elapsed)
		tokDrained := drainLevel(b.tokLevel, budget.TokensPerMinute, elapsed)
		if reqDrained.isZero() && tokDrained.isZero() {
			delete(l.buckets, k)
			l.namedCount--
		}
	}
}

// Allow evaluates the per-principal leaky-bucket RPM and TPM budgets atomically at the
// limiter's current clock without queueing. Over-budget requests leave both buckets
// untouched and return VerdictShed with an exact RetryAfter delay and whole-second header value.
func (l *PrincipalRateLimiter) Allow(principal string, tokens int64) (RateLimitDecision, error) {
	if l == nil {
		return RateLimitDecision{Verdict: VerdictAdmitted, Principal: principal}, nil
	}
	if tokens < 0 {
		tokens = 0
	}

	l.mu.Lock()
	defer l.mu.Unlock()

	now := l.now()
	key, bucket, budget := l.bucketForLocked(principal, now)
	label := key.label()

	if budget.RequestsPerMinute <= 0 && budget.TokensPerMinute <= 0 {
		l.admitted++
		return RateLimitDecision{Verdict: VerdictAdmitted, Principal: label}, nil
	}

	var elapsed time.Duration
	if now.After(bucket.updated) {
		elapsed = now.Sub(bucket.updated)
	}
	reqDrained := drainLevel(bucket.reqLevel, budget.RequestsPerMinute, elapsed)
	tokDrained := drainLevel(bucket.tokLevel, budget.TokensPerMinute, elapsed)

	reqNext, reqWait, reqOver := checkAxis(reqDrained, 1, budget.RequestsPerMinute, budget.effectiveRequestBurst())
	tokNext, tokWait, tokOver := checkAxis(tokDrained, tokens, budget.TokensPerMinute, budget.effectiveTokenBurst())

	if reqOver || tokOver {
		bucket.reqLevel = reqDrained
		bucket.tokLevel = tokDrained
		if now.After(bucket.updated) {
			bucket.updated = now
		}

		wait := reqWait
		if tokWait > wait {
			wait = tokWait
		}
		limitedBy := "rpm"
		detail := fmt.Sprintf("exceeded %d RPM budget (burst %d)", budget.RequestsPerMinute, budget.effectiveRequestBurst())
		switch {
		case reqOver && tokOver:
			limitedBy = "rpm+tpm"
			l.rejectedRPM++
			l.rejectedTPM++
			detail = fmt.Sprintf("exceeded %d RPM and %d TPM budgets", budget.RequestsPerMinute, budget.TokensPerMinute)
		case tokOver:
			limitedBy = "tpm"
			l.rejectedTPM++
			detail = fmt.Sprintf("exceeded %d TPM budget (burst %d)", budget.TokensPerMinute, budget.effectiveTokenBurst())
		default:
			l.rejectedRPM++
		}
		l.sheds[label]++
		re := newPrincipalRateLimitError(label, limitedBy, detail, wait)
		return RateLimitDecision{
			Verdict:           VerdictShed,
			Principal:         label,
			LimitedBy:         limitedBy,
			RetryAfter:        re.RetryAfter,
			RetryAfterSeconds: re.RetryAfterSeconds,
		}, re
	}

	bucket.reqLevel = reqNext
	bucket.tokLevel = tokNext
	if now.After(bucket.updated) {
		bucket.updated = now
	}
	l.admitted++
	return RateLimitDecision{Verdict: VerdictAdmitted, Principal: label}, nil
}

// Refund restores one request and tokens to principal's leaky bucket (clamped to >= 0)
// when a downstream admission stage rejects the request before model execution.
func (l *PrincipalRateLimiter) Refund(principal string, tokens int64) {
	if l == nil {
		return
	}
	if tokens < 0 {
		tokens = 0
	}
	l.mu.Lock()
	defer l.mu.Unlock()

	id := strings.TrimSpace(principal)
	var key principalBucketKey
	switch id {
	case "":
		key = principalBucketKey{class: allotmentUnidentified}
	case "__overflow__":
		key = principalBucketKey{class: allotmentOverflow}
	default:
		key = principalBucketKey{class: allotmentNamed, id: id}
	}
	bucket := l.buckets[key]
	if bucket == nil {
		return
	}
	budget := l.budgetForLocked(key)
	now := l.now()
	var elapsed time.Duration
	if now.After(bucket.updated) {
		elapsed = now.Sub(bucket.updated)
		bucket.updated = now
	}
	reqDrained := drainLevel(bucket.reqLevel, budget.RequestsPerMinute, elapsed)
	tokDrained := drainLevel(bucket.tokLevel, budget.TokensPerMinute, elapsed)
	if budget.RequestsPerMinute > 0 {
		reqDrained = u128Sub(reqDrained, u128Mul64(1, rateLimitMinuteNs))
	}
	if budget.TokensPerMinute > 0 && tokens > 0 {
		tokDrained = u128Sub(tokDrained, u128Mul64(uint64(tokens), rateLimitMinuteNs))
	}
	bucket.reqLevel = reqDrained
	bucket.tokLevel = tokDrained
}

// ShedCounts returns combined per-principal shed counts across leaky-bucket and fair-queue refusals.
func (l *PrincipalRateLimiter) ShedCounts() map[string]uint64 {
	if l == nil {
		return map[string]uint64{}
	}
	l.mu.Lock()
	out := make(map[string]uint64, len(l.sheds))
	for p, n := range l.sheds {
		if n > 0 {
			out[p] = n
		}
	}
	l.mu.Unlock()
	for p, n := range l.fairQueue.ShedCounts() {
		out[p] += n
	}
	return out
}

// Acquire enforces the per-principal leaky bucket first and then schedules admitted
// requests through the WFQ fair queue (when configured), refunding the leaky bucket
// if queueing fails or ctx cancels before promotion.
func (l *PrincipalRateLimiter) Acquire(ctx context.Context, req PrincipalAdmissionRequest) (*PrincipalAdmissionLease, error) {
	if l == nil {
		return nil, nil
	}
	if ctx != nil && ctx.Err() != nil {
		return nil, ctx.Err()
	}
	dec, err := l.Allow(req.Principal, req.Tokens)
	if err != nil {
		return nil, err
	}
	var fqLease *FairQueueLease
	if l.fairQueueOn {
		fqLease, err = l.fairQueue.Acquire(ctx, FairQueueRequest{
			Principal:   dec.Principal,
			Tokens:      req.Tokens,
			Weight:      req.Weight,
			Preemptable: req.Preemptable,
		})
		if err != nil {
			l.Refund(dec.Principal, req.Tokens)
			return nil, err
		}
	}
	lease := &PrincipalAdmissionLease{
		limiter:   l,
		principal: dec.Principal,
		tokens:    req.Tokens,
		fqLease:   fqLease,
	}
	lease.head = &TokenReservation{onDone: lease.Release}
	return lease, nil
}

var (
	serverPrincipalLimitersMu sync.RWMutex
	serverPrincipalLimiters   = make(map[weak.Pointer[Server]]*PrincipalRateLimiter)
)

// SetPrincipalRateLimiter attaches a per-principal leaky-bucket + WFQ rate limiter to the
// Server's served admission boundary (#13158). Passing nil detaches it and leaves the
// request path byte-for-byte historical.
func (s *Server) SetPrincipalRateLimiter(l *PrincipalRateLimiter) {
	if s == nil {
		return
	}
	key := weak.Make(s)
	serverPrincipalLimitersMu.Lock()
	for k := range serverPrincipalLimiters {
		if k.Value() == nil {
			delete(serverPrincipalLimiters, k)
		}
	}
	if l == nil {
		delete(serverPrincipalLimiters, key)
	} else {
		serverPrincipalLimiters[key] = l
	}
	serverPrincipalLimitersMu.Unlock()
}

func (s *Server) principalRateLimiterInstance() *PrincipalRateLimiter {
	if s == nil {
		return nil
	}
	serverPrincipalLimitersMu.RLock()
	l := serverPrincipalLimiters[weak.Make(s)]
	serverPrincipalLimitersMu.RUnlock()
	return l
}
