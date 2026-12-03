package perfledger

import (
	"context"
	"errors"
	"runtime"
	"time"
)

// DeadlineBackend identifies the timer mechanism used to wait until an
// absolute monotonic deadline.
type DeadlineBackend string

const (
	BackendTimerFD        DeadlineBackend = "timerfd"
	BackendSleepThread    DeadlineBackend = "sleep_thread"
	BackendEventLoopTimer DeadlineBackend = "event_loop_timer"
)

var (
	// ErrNoDeadlineBackend is returned when every backend in the fallback
	// ladder is unavailable.
	ErrNoDeadlineBackend = errors.New("perfledger: no deadline timer backend available")
	// ErrInvalidDeadlineInterval is returned when a pacing interval is non-positive.
	ErrInvalidDeadlineInterval = errors.New("perfledger: pacing interval must be positive")
)

// DefaultDeadlineFallbackLadder is the ordered backend preference from highest
// resolution to universal fallback.
var DefaultDeadlineFallbackLadder = []DeadlineBackend{
	BackendTimerFD,
	BackendSleepThread,
	BackendEventLoopTimer,
}

// DeadlineBackendProber checks whether a backend is usable on the current host
// and provides a sleeper function for that backend.
type DeadlineBackendProber struct {
	Available func(DeadlineBackend) bool
	Sleep     func(ctx context.Context, backend DeadlineBackend, d time.Duration) error
}

// DeadlineWaitReceipt records the outcome of waiting for an absolute deadline.
type DeadlineWaitReceipt struct {
	Backend   DeadlineBackend
	Deadline  time.Time
	WokeAt    time.Time
	Oversleep time.Duration
	CatchUp   time.Duration
}

// DeadlineScheduler schedules waits against absolute deadlines using the first
// available backend in its fallback ladder.
type DeadlineScheduler struct {
	activeBackend DeadlineBackend
	tried         []DeadlineBackend
	now           func() time.Time
	sleep         func(ctx context.Context, backend DeadlineBackend, d time.Duration) error
}

// NewDeadlineScheduler probes the fallback ladder and selects the first
// available backend. If prober is nil, default host probes and standard timers
// are used.
func NewDeadlineScheduler(ladder []DeadlineBackend, now func() time.Time, prober *DeadlineBackendProber) (*DeadlineScheduler, error) {
	if len(ladder) == 0 {
		ladder = DefaultDeadlineFallbackLadder
	}
	if now == nil {
		now = time.Now
	}
	avail := defaultBackendAvailable
	sleepFn := defaultBackendSleep
	if prober != nil {
		if prober.Available != nil {
			avail = prober.Available
		}
		if prober.Sleep != nil {
			sleepFn = prober.Sleep
		}
	}

	tried := make([]DeadlineBackend, 0, len(ladder))
	for _, b := range ladder {
		tried = append(tried, b)
		if avail(b) {
			return &DeadlineScheduler{
				activeBackend: b,
				tried:         tried,
				now:           now,
				sleep:         sleepFn,
			}, nil
		}
	}
	return nil, ErrNoDeadlineBackend
}

// ActiveBackend returns the selected timer backend.
func (s *DeadlineScheduler) ActiveBackend() DeadlineBackend {
	return s.activeBackend
}

// TriedBackends returns the ordered list of backends probed during selection.
func (s *DeadlineScheduler) TriedBackends() []DeadlineBackend {
	out := make([]DeadlineBackend, len(s.tried))
	copy(out, s.tried)
	return out
}

// WaitUntil blocks until deadline (or ctx cancellation) and returns a receipt
// recording any oversleep or catch-up lag.
func (s *DeadlineScheduler) WaitUntil(ctx context.Context, deadline time.Time) (DeadlineWaitReceipt, error) {
	if err := ctx.Err(); err != nil {
		return DeadlineWaitReceipt{Backend: s.activeBackend, Deadline: deadline}, err
	}

	now := s.now()
	if !deadline.After(now) {
		return DeadlineWaitReceipt{
			Backend:  s.activeBackend,
			Deadline: deadline,
			WokeAt:   now,
			CatchUp:  now.Sub(deadline),
		}, nil
	}

	wait := deadline.Sub(now)
	if err := s.sleep(ctx, s.activeBackend, wait); err != nil {
		return DeadlineWaitReceipt{Backend: s.activeBackend, Deadline: deadline, WokeAt: s.now()}, err
	}

	woke := s.now()
	var oversleep time.Duration
	if woke.After(deadline) {
		oversleep = woke.Sub(deadline)
	}
	return DeadlineWaitReceipt{
		Backend:   s.activeBackend,
		Deadline:  deadline,
		WokeAt:    woke,
		Oversleep: oversleep,
	}, nil
}

// NextAbsoluteDeadline advances prevDeadline by interval while bounding catch-up
// drift: if now is past prevDeadline by more than maxCatchup (when maxCatchup > 0),
// the schedule re-anchors to now + interval instead of issuing a burst.
func NextAbsoluteDeadline(prevDeadline time.Time, interval time.Duration, now time.Time, maxCatchup time.Duration) (time.Time, bool, error) {
	if interval <= 0 {
		return time.Time{}, false, ErrInvalidDeadlineInterval
	}
	if prevDeadline.IsZero() {
		return now.Add(interval), false, nil
	}
	if maxCatchup > 0 && now.Sub(prevDeadline) > maxCatchup {
		return now.Add(interval), true, nil
	}
	return prevDeadline.Add(interval), false, nil
}

func defaultBackendAvailable(b DeadlineBackend) bool {
	switch b {
	case BackendTimerFD:
		// timerfd_create(CLOCK_MONOTONIC) is Linux-specific; pure-Go fallback
		// uses sleep_thread or event_loop_timer when timerfd is not wired.
		return false
	case BackendSleepThread:
		return runtime.GOOS != "js"
	case BackendEventLoopTimer:
		return true
	default:
		return false
	}
}

func defaultBackendSleep(ctx context.Context, _ DeadlineBackend, d time.Duration) error {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}
