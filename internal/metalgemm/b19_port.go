package metalgemm

import (
	"context"
	"errors"
	"fmt"
	"time"
)

// ErrTimedWindowActive is returned when a phase-close drain is invoked while
// the timed benchmark/execution window is still open.
var ErrTimedWindowActive = errors.New("metalgemm: phase-close drain must run outside timed window")

// ErrAllocatorResidual is returned when the allocator residual cache bytes
// remain above AllowedResidualBytes after the bounded drain completes.
type ErrAllocatorResidual struct {
	ResidualBytes        int64
	AllowedResidualBytes int64
	Attempts             int
	Elapsed              time.Duration
}

func (e ErrAllocatorResidual) Error() string {
	return fmt.Sprintf("metalgemm: allocator residual %d bytes exceeds allowed %d after %d drain attempts (%s)",
		e.ResidualBytes, e.AllowedResidualBytes, e.Attempts, e.Elapsed)
}

// AllocatorRetirer drains pending backend allocations/caches and reports the
// remaining resident cache bytes after the drain attempt.
type AllocatorRetirer interface {
	CacheBytesAfterDrain(ctx context.Context) (int64, error)
}

// PhaseDrainPolicy bounds the phase-close drain outside the timed window.
type PhaseDrainPolicy struct {
	MaxDrainWait         time.Duration
	PollInterval         time.Duration
	AllowedResidualBytes int64
	TimedWindowActive    bool
}

// DefaultPhaseDrainPolicy returns a strict zero-residual bounded drain policy
// for phase close outside the timed window.
func DefaultPhaseDrainPolicy() PhaseDrainPolicy {
	return PhaseDrainPolicy{
		MaxDrainWait:         250 * time.Millisecond,
		PollInterval:         5 * time.Millisecond,
		AllowedResidualBytes: 0,
		TimedWindowActive:    false,
	}
}

// PhaseDrainReceipt records the settled allocator residual and timing outside
// the timed window.
type PhaseDrainReceipt struct {
	Settled       bool
	ResidualBytes int64
	Attempts      int
	Elapsed       time.Duration
	OutsideWindow bool
}

// ClosePhaseWithDrain executes a bounded allocator drain outside the timed
// window and fails closed with ErrAllocatorResidual if residual bytes do not
// settle at or below policy.AllowedResidualBytes within policy.MaxDrainWait.
func ClosePhaseWithDrain(ctx context.Context, retirer AllocatorRetirer, policy PhaseDrainPolicy) (PhaseDrainReceipt, error) {
	var receipt PhaseDrainReceipt
	if policy.TimedWindowActive {
		return receipt, ErrTimedWindowActive
	}
	if retirer == nil {
		return receipt, errors.New("metalgemm: nil allocator retirer")
	}
	if policy.MaxDrainWait <= 0 {
		return receipt, fmt.Errorf("metalgemm: MaxDrainWait must be positive, got %s", policy.MaxDrainWait)
	}
	if policy.PollInterval <= 0 {
		policy.PollInterval = time.Millisecond
	}
	if policy.AllowedResidualBytes < 0 {
		return receipt, fmt.Errorf("metalgemm: AllowedResidualBytes must be non-negative, got %d", policy.AllowedResidualBytes)
	}

	start := time.Now()
	deadline := start.Add(policy.MaxDrainWait)
	var lastResidual int64
	attempts := 0

	for {
		attempts++
		residual, err := retirer.CacheBytesAfterDrain(ctx)
		if err != nil {
			return PhaseDrainReceipt{
				Settled:       false,
				ResidualBytes: lastResidual,
				Attempts:      attempts,
				Elapsed:       time.Since(start),
				OutsideWindow: true,
			}, fmt.Errorf("metalgemm: phase-close drain failed: %w", err)
		}
		lastResidual = residual
		if residual <= policy.AllowedResidualBytes {
			return PhaseDrainReceipt{
				Settled:       true,
				ResidualBytes: residual,
				Attempts:      attempts,
				Elapsed:       time.Since(start),
				OutsideWindow: true,
			}, nil
		}

		now := time.Now()
		if !now.Before(deadline) {
			elapsed := now.Sub(start)
			return PhaseDrainReceipt{
					Settled:       false,
					ResidualBytes: lastResidual,
					Attempts:      attempts,
					Elapsed:       elapsed,
					OutsideWindow: true,
				}, ErrAllocatorResidual{
					ResidualBytes:        lastResidual,
					AllowedResidualBytes: policy.AllowedResidualBytes,
					Attempts:             attempts,
					Elapsed:              elapsed,
				}
		}

		wait := policy.PollInterval
		if rem := deadline.Sub(now); wait > rem {
			wait = rem
		}
		timer := time.NewTimer(wait)
		select {
		case <-ctx.Done():
			timer.Stop()
			return PhaseDrainReceipt{
				Settled:       false,
				ResidualBytes: lastResidual,
				Attempts:      attempts,
				Elapsed:       time.Since(start),
				OutsideWindow: true,
			}, ctx.Err()
		case <-timer.C:
		}
	}
}
