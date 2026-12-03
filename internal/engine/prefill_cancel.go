package engine

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
)

// ErrPrefillCancelled is returned when a cooperative prefill cancellation check trips.
var ErrPrefillCancelled = errors.New("engine: prefill cancelled")

// PrefillCancelReason identifies why prefill was cancelled.
type PrefillCancelReason string

const (
	PrefillCancelNone             PrefillCancelReason = ""
	PrefillCancelExplicit         PrefillCancelReason = "explicit_cancel"
	PrefillCancelContextCancelled PrefillCancelReason = "context_canceled"
	PrefillCancelDeadlineExceeded PrefillCancelReason = "deadline_exceeded"
)

// PrefillCancelConfig configures cooperative prefill cancellation checks.
type PrefillCancelConfig struct {
	Enabled             bool
	CheckIntervalTokens int
}

// PrefillCancelReceipt summarizes the cooperative cancellation state at a checkpoint.
type PrefillCancelReceipt struct {
	Cancelled       bool
	Reason          PrefillCancelReason
	ProcessedTokens int
	TotalTokens     int
	ChecksPerformed int
}

// PrefillCancelledError wraps ErrPrefillCancelled with checkpoint metadata.
type PrefillCancelledError struct {
	Receipt PrefillCancelReceipt
}

func (e *PrefillCancelledError) Error() string {
	return fmt.Sprintf("%v (reason=%s processed=%d/%d)", ErrPrefillCancelled, e.Receipt.Reason, e.Receipt.ProcessedTokens, e.Receipt.TotalTokens)
}

func (e *PrefillCancelledError) Unwrap() error {
	return ErrPrefillCancelled
}

// PrefillCancelController coordinates cooperative cancellation checks during chunked prefill.
type PrefillCancelController struct {
	ctx      context.Context
	cfg      PrefillCancelConfig
	explicit atomic.Bool

	mu              sync.Mutex
	reason          PrefillCancelReason
	checksPerformed int
}

// NewPrefillCancelController creates a cooperative prefill cancellation controller.
func NewPrefillCancelController(ctx context.Context, cfg PrefillCancelConfig) (*PrefillCancelController, error) {
	if cfg.CheckIntervalTokens < 0 {
		return nil, fmt.Errorf("engine: prefill cancel check interval must be non-negative: %d", cfg.CheckIntervalTokens)
	}
	if cfg.CheckIntervalTokens == 0 {
		cfg.CheckIntervalTokens = 1
	}
	if ctx == nil {
		ctx = context.Background()
	}
	return &PrefillCancelController{
		ctx: ctx,
		cfg: cfg,
	}, nil
}

// Cancel requests cooperative cancellation at the next prefill checkpoint.
func (c *PrefillCancelController) Cancel() {
	if c == nil {
		return
	}
	c.explicit.Store(true)
}

// ShouldCheck reports whether a cancellation check is due at processedTokens.
func (c *PrefillCancelController) ShouldCheck(processedTokens int) bool {
	if c == nil || !c.cfg.Enabled {
		return false
	}
	if c.cfg.CheckIntervalTokens <= 1 {
		return true
	}
	return processedTokens%c.cfg.CheckIntervalTokens == 0
}

// Check evaluates cooperative cancellation at a prefill boundary.
func (c *PrefillCancelController) Check(processedTokens, totalTokens int) error {
	if c == nil || !c.cfg.Enabled {
		return nil
	}

	c.mu.Lock()
	c.checksPerformed++
	checks := c.checksPerformed
	reason := c.reason
	c.mu.Unlock()

	if reason == PrefillCancelNone {
		switch {
		case c.explicit.Load():
			reason = PrefillCancelExplicit
		case errors.Is(c.ctx.Err(), context.DeadlineExceeded):
			reason = PrefillCancelDeadlineExceeded
		case errors.Is(c.ctx.Err(), context.Canceled):
			reason = PrefillCancelContextCancelled
		}
		if reason != PrefillCancelNone {
			c.mu.Lock()
			if c.reason == PrefillCancelNone {
				c.reason = reason
			} else {
				reason = c.reason
			}
			c.mu.Unlock()
		}
	}

	if reason != PrefillCancelNone {
		return &PrefillCancelledError{
			Receipt: PrefillCancelReceipt{
				Cancelled:       true,
				Reason:          reason,
				ProcessedTokens: processedTokens,
				TotalTokens:     totalTokens,
				ChecksPerformed: checks,
			},
		}
	}

	return nil
}

// Receipt returns a snapshot of the controller's cancellation state.
func (c *PrefillCancelController) Receipt(processedTokens, totalTokens int) PrefillCancelReceipt {
	if c == nil {
		return PrefillCancelReceipt{ProcessedTokens: processedTokens, TotalTokens: totalTokens}
	}
	c.mu.Lock()
	reason := c.reason
	checks := c.checksPerformed
	c.mu.Unlock()

	return PrefillCancelReceipt{
		Cancelled:       reason != PrefillCancelNone,
		Reason:          reason,
		ProcessedTokens: processedTokens,
		TotalTokens:     totalTokens,
		ChecksPerformed: checks,
	}
}
