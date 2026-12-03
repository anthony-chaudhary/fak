package gateway

// backoff.go — transient-only bounded exponential backoff with typed fail-fast
// reasons for non-transient faults (fak#13160).

import (
	"context"
	"errors"
	"fmt"
	"math"
	"net/http"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

const (
	// DefaultBackoffBaseDelay is the initial retry delay when BaseDelay is unset.
	DefaultBackoffBaseDelay = 50 * time.Millisecond
	// DefaultBackoffMaxDelay caps exponential growth when MaxDelay is unset.
	DefaultBackoffMaxDelay = 5 * time.Second
	// DefaultBackoffMultiplier is the exponential growth factor when Multiplier <= 1.
	DefaultBackoffMultiplier = 2.0
	// DefaultBackoffMaxAttempts is the total attempt budget (initial + retries) when unset.
	DefaultBackoffMaxAttempts = 4
	// MaxBackoffAttempts is the hard upper bound on attempts so misconfiguration
	// cannot produce an unbounded retry storm.
	MaxBackoffAttempts = 32
)

// FaultClass is the closed fault classification vocabulary for gateway retry decisions.
type FaultClass string

const (
	FaultTransient FaultClass = "TRANSIENT"
	FaultPermanent FaultClass = "PERMANENT"
	FaultCanceled  FaultClass = "CANCELED"
)

// Valid reports whether c belongs to the closed FaultClass vocabulary.
func (c FaultClass) Valid() bool {
	switch c {
	case FaultTransient, FaultPermanent, FaultCanceled:
		return true
	default:
		return false
	}
}

// FaultReason is the closed typed reason vocabulary attached to classified faults.
type FaultReason string

const (
	FaultReasonTransientTransport FaultReason = "transient_transport"
	FaultReasonTransientStatus    FaultReason = "transient_status"
	FaultReasonTransientExplicit  FaultReason = "transient_explicit"
	FaultReasonContextCanceled    FaultReason = "context_canceled"
	FaultReasonClientRejected     FaultReason = "client_rejected"
	FaultReasonBreakerOpen        FaultReason = "breaker_open"
	FaultReasonPermanentError     FaultReason = "permanent_error"
)

// Valid reports whether r belongs to the closed FaultReason vocabulary.
func (r FaultReason) Valid() bool {
	switch r {
	case FaultReasonTransientTransport,
		FaultReasonTransientStatus,
		FaultReasonTransientExplicit,
		FaultReasonContextCanceled,
		FaultReasonClientRejected,
		FaultReasonBreakerOpen,
		FaultReasonPermanentError:
		return true
	default:
		return false
	}
}

// TransientFault is implemented by errors that self-declare whether they are transient.
type TransientFault interface {
	error
	IsTransient() bool
}

type taggedFaultError struct {
	cause     error
	transient bool
	reason    FaultReason
}

func (e *taggedFaultError) Error() string {
	if e == nil || e.cause == nil {
		return ""
	}
	return e.cause.Error()
}

func (e *taggedFaultError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.cause
}

func (e *taggedFaultError) IsTransient() bool {
	return e != nil && e.transient
}

// MarkTransient wraps err so ClassifyFault treats it as a transient fault.
func MarkTransient(err error) error {
	if err == nil {
		return nil
	}
	return &taggedFaultError{
		cause:     err,
		transient: true,
		reason:    FaultReasonTransientExplicit,
	}
}

// MarkPermanent wraps err with an explicit non-transient FaultReason.
func MarkPermanent(err error, reason FaultReason) error {
	if err == nil {
		return nil
	}
	if !reason.Valid() || reason == FaultReasonTransientTransport || reason == FaultReasonTransientStatus || reason == FaultReasonTransientExplicit {
		reason = FaultReasonPermanentError
	}
	return &taggedFaultError{
		cause:     err,
		transient: false,
		reason:    reason,
	}
}

// NonTransientFaultError is returned immediately when Backoff encounters a
// non-transient fault, failing fast with a typed Class and Reason.
type NonTransientFaultError struct {
	Class   FaultClass
	Reason  FaultReason
	Attempt int
	Cause   error
}

func (e *NonTransientFaultError) Error() string {
	if e == nil {
		return "gateway backoff: non-transient fault"
	}
	return fmt.Sprintf("gateway backoff: non-transient fault (%s/%s) on attempt %d: %v",
		e.Class, e.Reason, e.Attempt, e.Cause)
}

func (e *NonTransientFaultError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Cause
}

// BackoffExhaustedError is returned when all bounded retry attempts fail with transient faults.
type BackoffExhaustedError struct {
	Attempts int
	Reason   FaultReason
	Cause    error
}

func (e *BackoffExhaustedError) Error() string {
	if e == nil {
		return "gateway backoff: transient retries exhausted"
	}
	return fmt.Sprintf("gateway backoff: exhausted %d attempts (%s): %v",
		e.Attempts, e.Reason, e.Cause)
}

func (e *BackoffExhaustedError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Cause
}

// ClassifyFault maps err to a closed (FaultClass, FaultReason) pair.
// Only genuinely transient transport, shed/rate-limit, or retryable HTTP status
// errors are classified as FaultTransient; everything else fails fast.
func ClassifyFault(err error) (FaultClass, FaultReason) {
	if err == nil {
		return FaultPermanent, FaultReasonPermanentError
	}
	if errors.Is(err, context.Canceled) {
		return FaultCanceled, FaultReasonContextCanceled
	}
	var brkErr *BreakerRejectedError
	if errors.As(err, &brkErr) || errors.Is(err, ErrBreakerRejected) {
		return FaultPermanent, FaultReasonBreakerOpen
	}
	var tagged *taggedFaultError
	if errors.As(err, &tagged) {
		if tagged.transient {
			return FaultTransient, tagged.reason
		}
		if tagged.reason == FaultReasonContextCanceled {
			return FaultCanceled, tagged.reason
		}
		return FaultPermanent, tagged.reason
	}
	var tf TransientFault
	if errors.As(err, &tf) {
		if tf.IsTransient() {
			return FaultTransient, FaultReasonTransientExplicit
		}
		return FaultPermanent, FaultReasonPermanentError
	}
	var rlErr *PrincipalRateLimitError
	if errors.As(err, &rlErr) || errors.Is(err, ErrPrincipalRateLimited) {
		return FaultTransient, FaultReasonTransientStatus
	}
	var admErr *AdmissionError
	if errors.As(err, &admErr) {
		if admErr.Verdict == VerdictShed {
			return FaultTransient, FaultReasonTransientStatus
		}
		return FaultPermanent, FaultReasonClientRejected
	}
	var se *agent.UpstreamStatusError
	if errors.As(err, &se) {
		if isTransientHTTPStatus(se.Status) {
			return FaultTransient, FaultReasonTransientStatus
		}
		if se.Status >= 400 && se.Status < 500 {
			return FaultPermanent, FaultReasonClientRejected
		}
		return FaultPermanent, FaultReasonPermanentError
	}
	if errors.Is(err, context.DeadlineExceeded) || transientTransportError(err) {
		return FaultTransient, FaultReasonTransientTransport
	}
	return FaultPermanent, FaultReasonPermanentError
}

func isTransientHTTPStatus(code int) bool {
	switch code {
	case http.StatusRequestTimeout, // 408
		http.StatusTooManyRequests,     // 429
		http.StatusInternalServerError, // 500
		http.StatusBadGateway,          // 502
		http.StatusServiceUnavailable,  // 503
		http.StatusGatewayTimeout:      // 504
		return true
	default:
		return false
	}
}

// BackoffConfig configures bounded exponential retry over transient faults.
type BackoffConfig struct {
	BaseDelay   time.Duration
	MaxDelay    time.Duration
	Multiplier  float64
	MaxAttempts int
	// Jitter optionally perturbs the computed exponential delay; output is still
	// clamped to [0, MaxDelay].
	Jitter func(delay time.Duration, attempt int) time.Duration
	// Sleep optionally overrides timer waiting (used for deterministic tests).
	Sleep func(ctx context.Context, d time.Duration) error
}

// Backoff executes retryable operations with transient-only bounded exponential delay.
type Backoff struct {
	baseDelay   time.Duration
	maxDelay    time.Duration
	multiplier  float64
	maxAttempts int
	jitter      func(delay time.Duration, attempt int) time.Duration
	sleepFn     func(ctx context.Context, d time.Duration) error
}

// NewBackoff constructs a bounded Backoff policy from cfg.
func NewBackoff(cfg BackoffConfig) *Backoff {
	base := cfg.BaseDelay
	if base <= 0 {
		base = DefaultBackoffBaseDelay
	}
	maxD := cfg.MaxDelay
	if maxD <= 0 {
		maxD = DefaultBackoffMaxDelay
	}
	if maxD < base {
		base = maxD
	}
	mult := cfg.Multiplier
	if mult <= 1.0 || math.IsNaN(mult) || math.IsInf(mult, 0) {
		mult = DefaultBackoffMultiplier
	}
	attempts := cfg.MaxAttempts
	if attempts <= 0 {
		attempts = DefaultBackoffMaxAttempts
	}
	if attempts > MaxBackoffAttempts {
		attempts = MaxBackoffAttempts
	}
	return &Backoff{
		baseDelay:   base,
		maxDelay:    maxD,
		multiplier:  mult,
		maxAttempts: attempts,
		jitter:      cfg.Jitter,
		sleepFn:     cfg.Sleep,
	}
}

// MaxAttempts returns the configured bounded attempt limit.
func (b *Backoff) MaxAttempts() int {
	if b == nil {
		return DefaultBackoffMaxAttempts
	}
	return b.maxAttempts
}

// Delay returns the bounded exponential wait after failed 1-based attempt.
// Growth is overflow-safe and strictly capped at [0, MaxDelay].
func (b *Backoff) Delay(attempt int) time.Duration {
	if b == nil {
		b = NewBackoff(BackoffConfig{})
	}
	if attempt < 1 {
		attempt = 1
	}
	exp := math.Pow(b.multiplier, float64(attempt-1))
	raw := float64(b.baseDelay) * exp
	var d time.Duration
	if math.IsNaN(raw) || math.IsInf(raw, 0) || raw >= float64(b.maxDelay) {
		d = b.maxDelay
	} else if raw <= 0 {
		d = 0
	} else {
		d = time.Duration(raw)
		if d > b.maxDelay {
			d = b.maxDelay
		}
	}
	if b.jitter != nil {
		d = b.jitter(d, attempt)
		if d < 0 {
			d = 0
		}
		if d > b.maxDelay {
			d = b.maxDelay
		}
	}
	return d
}

// Do runs fn up to MaxAttempts, retrying transient faults with bounded exponential
// backoff and failing fast with *NonTransientFaultError on non-transient faults.
func (b *Backoff) Do(ctx context.Context, fn func(ctx context.Context, attempt int) error) (int, error) {
	if b == nil {
		b = NewBackoff(BackoffConfig{})
	}
	for attempt := 1; attempt <= b.maxAttempts; attempt++ {
		if err := ctx.Err(); err != nil {
			class, reason := ClassifyFault(err)
			return attempt - 1, &NonTransientFaultError{
				Class:   class,
				Reason:  reason,
				Attempt: attempt,
				Cause:   err,
			}
		}
		err := fn(ctx, attempt)
		if err == nil {
			return attempt, nil
		}
		class, reason := ClassifyFault(err)
		if class != FaultTransient {
			return attempt, &NonTransientFaultError{
				Class:   class,
				Reason:  reason,
				Attempt: attempt,
				Cause:   err,
			}
		}
		if attempt == b.maxAttempts {
			return attempt, &BackoffExhaustedError{
				Attempts: attempt,
				Reason:   reason,
				Cause:    err,
			}
		}
		wait := b.Delay(attempt)
		if sleepErr := b.sleep(ctx, wait); sleepErr != nil {
			cClass, cReason := ClassifyFault(sleepErr)
			return attempt, &NonTransientFaultError{
				Class:   cClass,
				Reason:  cReason,
				Attempt: attempt,
				Cause:   sleepErr,
			}
		}
	}
	return b.maxAttempts, &BackoffExhaustedError{Attempts: b.maxAttempts}
}

func (b *Backoff) sleep(ctx context.Context, d time.Duration) error {
	if b.sleepFn != nil {
		return b.sleepFn(ctx, d)
	}
	if d <= 0 {
		return ctx.Err()
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}
