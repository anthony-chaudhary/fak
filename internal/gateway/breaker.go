package gateway

// breaker.go — deterministic four-state circuit breaker
// (CLOSED / HALF_OPEN / OPEN / QUARANTINED) with rejected-call contract (fak#13160).

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"
)

// BreakerState is the closed four-state circuit breaker vocabulary.
type BreakerState string

const (
	BreakerClosed      BreakerState = "CLOSED"
	BreakerHalfOpen    BreakerState = "HALF_OPEN"
	BreakerOpen        BreakerState = "OPEN"
	BreakerQuarantined BreakerState = "QUARANTINED"
)

// AllBreakerStates returns the exact closed vocabulary of circuit breaker states.
func AllBreakerStates() []BreakerState {
	return []BreakerState{
		BreakerClosed,
		BreakerHalfOpen,
		BreakerOpen,
		BreakerQuarantined,
	}
}

// Valid reports whether s is one of the four legal BreakerState values.
func (s BreakerState) Valid() bool {
	switch s {
	case BreakerClosed, BreakerHalfOpen, BreakerOpen, BreakerQuarantined:
		return true
	default:
		return false
	}
}

const (
	DefaultBreakerFailureThreshold  = 5
	DefaultBreakerOpenDuration      = 10 * time.Second
	DefaultBreakerHalfOpenSuccesses = 1
	DefaultBreakerHalfOpenMaxProbes = 1
	DefaultBreakerQuarantineTrips   = 3
)

// ErrBreakerRejected is matched via errors.Is for every rejected call when the
// breaker is OPEN, QUARANTINED, or at HALF_OPEN probe saturation.
var ErrBreakerRejected = errors.New("gateway circuit breaker rejected call")

// BreakerRejectedError describes a call rejected by the circuit breaker without
// invoking the downstream target.
type BreakerRejectedError struct {
	State      BreakerState
	RetryAfter time.Duration
	OpenTrips  int
	Reason     string
}

func (e *BreakerRejectedError) Error() string {
	if e == nil {
		return ErrBreakerRejected.Error()
	}
	if e.RetryAfter > 0 {
		return fmt.Sprintf("gateway circuit breaker %s (retry_after=%s, trips=%d): %s",
			e.State, e.RetryAfter, e.OpenTrips, e.Reason)
	}
	return fmt.Sprintf("gateway circuit breaker %s (trips=%d): %s",
		e.State, e.OpenTrips, e.Reason)
}

func (e *BreakerRejectedError) Unwrap() error {
	return ErrBreakerRejected
}

// BreakerConfig configures deterministic transitions across the four breaker states.
type BreakerConfig struct {
	// FailureThreshold is consecutive failures in CLOSED required to trip OPEN.
	FailureThreshold int
	// OpenDuration is how long the breaker stays OPEN before admitting HALF_OPEN probes.
	OpenDuration time.Duration
	// HalfOpenSuccessThreshold is consecutive probe successes in HALF_OPEN required to close.
	HalfOpenSuccessThreshold int
	// HalfOpenMaxInFlight bounds concurrent probes while HALF_OPEN.
	HalfOpenMaxInFlight int
	// QuarantineThreshold is consecutive unrecovered OPEN trips before entering
	// QUARANTINED. Once QUARANTINED, cooldown expiry alone never re-admits traffic.
	QuarantineThreshold int
	// IsFailure optionally classifies which errors count as breaker faults.
	// Defaults to counting any non-nil error except context.Canceled.
	IsFailure func(error) bool
	// Now overrides time.Now for deterministic tests.
	Now func() time.Time
}

// CircuitBreaker implements the four-state CLOSED / HALF_OPEN / OPEN / QUARANTINED
// state machine safe for concurrent callers.
type CircuitBreaker struct {
	mu sync.Mutex

	failureThreshold  int
	openDuration      time.Duration
	halfOpenSuccesses int
	halfOpenMaxProbes int
	quarantineTrips   int
	isFailure         func(error) bool
	nowFn             func() time.Time

	state               BreakerState
	consecutiveFailures int
	consecutiveSuccess  int
	halfOpenInFlight    int
	openTrips           int
	openedUntil         time.Time
	quarantineReason    string
	generation          uint64
}

// NewCircuitBreaker constructs a CircuitBreaker initialized in CLOSED state.
func NewCircuitBreaker(cfg BreakerConfig) *CircuitBreaker {
	failThresh := cfg.FailureThreshold
	if failThresh <= 0 {
		failThresh = DefaultBreakerFailureThreshold
	}
	openDur := cfg.OpenDuration
	if openDur <= 0 {
		openDur = DefaultBreakerOpenDuration
	}
	hoSucc := cfg.HalfOpenSuccessThreshold
	if hoSucc <= 0 {
		hoSucc = DefaultBreakerHalfOpenSuccesses
	}
	hoProbes := cfg.HalfOpenMaxInFlight
	if hoProbes <= 0 {
		hoProbes = DefaultBreakerHalfOpenMaxProbes
	}
	qTrips := cfg.QuarantineThreshold
	if qTrips <= 0 {
		qTrips = DefaultBreakerQuarantineTrips
	}
	isFail := cfg.IsFailure
	if isFail == nil {
		isFail = func(err error) bool {
			return err != nil && !errors.Is(err, context.Canceled)
		}
	}
	return &CircuitBreaker{
		failureThreshold:  failThresh,
		openDuration:      openDur,
		halfOpenSuccesses: hoSucc,
		halfOpenMaxProbes: hoProbes,
		quarantineTrips:   qTrips,
		isFailure:         isFail,
		nowFn:             cfg.Now,
		state:             BreakerClosed,
	}
}

func (b *CircuitBreaker) now() time.Time {
	if b.nowFn != nil {
		return b.nowFn()
	}
	return time.Now()
}

// SetNowFn overrides the clock source for deterministic testing.
func (b *CircuitBreaker) SetNowFn(fn func() time.Time) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.nowFn = fn
}

func (b *CircuitBreaker) advanceTimerLocked(now time.Time) {
	if b.state == BreakerOpen && !now.Before(b.openedUntil) {
		b.state = BreakerHalfOpen
		b.consecutiveSuccess = 0
		b.halfOpenInFlight = 0
		b.generation++
	}
}

// State returns the current breaker state, advancing OPEN -> HALF_OPEN if OpenDuration elapsed.
func (b *CircuitBreaker) State() BreakerState {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.advanceTimerLocked(b.now())
	return b.state
}

// OpenTrips returns the count of consecutive unrecovered transitions toward OPEN/QUARANTINED.
func (b *CircuitBreaker) OpenTrips() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.openTrips
}

// Quarantine explicitly transitions the breaker into QUARANTINED until Reset is called.
func (b *CircuitBreaker) Quarantine(reason string) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if reason == "" {
		reason = "explicit_quarantine"
	}
	b.state = BreakerQuarantined
	b.quarantineReason = reason
	b.halfOpenInFlight = 0
	b.consecutiveSuccess = 0
	b.generation++
}

// Reset clears QUARANTINED / OPEN state back to CLOSED with zeroed counters.
func (b *CircuitBreaker) Reset() {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.state = BreakerClosed
	b.consecutiveFailures = 0
	b.consecutiveSuccess = 0
	b.halfOpenInFlight = 0
	b.openTrips = 0
	b.openedUntil = time.Time{}
	b.quarantineReason = ""
	b.generation++
}

// Allow checks whether a call may proceed. When admitted, the caller must invoke
// the returned completion callback exactly once with the call's outcome error.
func (b *CircuitBreaker) Allow() (func(error), error) {
	b.mu.Lock()
	defer b.mu.Unlock()

	now := b.now()
	b.advanceTimerLocked(now)

	switch b.state {
	case BreakerQuarantined:
		reason := b.quarantineReason
		if reason == "" {
			reason = "quarantined"
		}
		return nil, &BreakerRejectedError{
			State:     BreakerQuarantined,
			OpenTrips: b.openTrips,
			Reason:    reason,
		}
	case BreakerOpen:
		rem := b.openedUntil.Sub(now)
		if rem < 0 {
			rem = 0
		}
		return nil, &BreakerRejectedError{
			State:      BreakerOpen,
			RetryAfter: rem,
			OpenTrips:  b.openTrips,
			Reason:     "breaker_open",
		}
	case BreakerHalfOpen:
		if b.halfOpenInFlight >= b.halfOpenMaxProbes {
			return nil, &BreakerRejectedError{
				State:     BreakerHalfOpen,
				OpenTrips: b.openTrips,
				Reason:    "half_open_probe_saturated",
			}
		}
		b.halfOpenInFlight++
		gen := b.generation
		var once sync.Once
		return func(err error) {
			once.Do(func() { b.recordOutcome(gen, true, err) })
		}, nil
	default: // BreakerClosed
		gen := b.generation
		var once sync.Once
		return func(err error) {
			once.Do(func() { b.recordOutcome(gen, false, err) })
		}, nil
	}
}

// Execute runs fn if admitted by the breaker, recording its outcome; otherwise
// returns *BreakerRejectedError without calling fn.
func (b *CircuitBreaker) Execute(ctx context.Context, fn func(context.Context) error) error {
	done, err := b.Allow()
	if err != nil {
		return err
	}
	callErr := fn(ctx)
	done(callErr)
	return callErr
}

func (b *CircuitBreaker) recordOutcome(gen uint64, halfOpenProbe bool, err error) {
	b.mu.Lock()
	defer b.mu.Unlock()

	if gen != b.generation {
		return
	}
	now := b.now()
	failed := b.isFailure(err)

	if halfOpenProbe {
		if b.halfOpenInFlight > 0 {
			b.halfOpenInFlight--
		}
		if failed {
			b.tripFromFailureLocked(now, "half_open_probe_failed")
			return
		}
		b.consecutiveSuccess++
		if b.consecutiveSuccess >= b.halfOpenSuccesses {
			b.state = BreakerClosed
			b.consecutiveFailures = 0
			b.consecutiveSuccess = 0
			b.halfOpenInFlight = 0
			b.openTrips = 0
			b.openedUntil = time.Time{}
			b.generation++
		}
		return
	}

	if b.state != BreakerClosed {
		return
	}
	if !failed {
		b.consecutiveFailures = 0
		return
	}
	b.consecutiveFailures++
	if b.consecutiveFailures >= b.failureThreshold {
		b.tripFromFailureLocked(now, "failure_threshold_exceeded")
	}
}

func (b *CircuitBreaker) tripFromFailureLocked(now time.Time, reason string) {
	b.openTrips++
	b.consecutiveFailures = 0
	b.consecutiveSuccess = 0
	b.halfOpenInFlight = 0
	b.generation++
	if b.quarantineTrips > 0 && b.openTrips >= b.quarantineTrips {
		b.state = BreakerQuarantined
		b.quarantineReason = reason
		b.openedUntil = time.Time{}
		return
	}
	b.state = BreakerOpen
	b.openedUntil = now.Add(b.openDuration)
}
