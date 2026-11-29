package gateway

import (
	"context"
	"errors"
	"time"
)

// RetryPolicy configures post-hook retry behavior.
type RetryPolicy struct {
	MaxAttempts int
	BaseDelay   time.Duration
}

// ErrRetryExhausted is returned when all post-hook retry attempts fail.
var ErrRetryExhausted = errors.New("gateway: post-hook retries exhausted")

// ExecuteWithPostHookRetry runs before-request hooks on each attempt (so hook
// transformations apply to retries) before invoking fn.
func ExecuteWithPostHookRetry(
	ctx context.Context,
	reg *HookRegistry,
	policy RetryPolicy,
	payload map[string]any,
	fn func(ctx context.Context, attempt int, transformed map[string]any) error,
) (int, error) {
	attempts := policy.MaxAttempts
	if attempts <= 0 {
		attempts = 1
	}
	var lastErr error
	for attempt := 1; attempt <= attempts; attempt++ {
		if err := ctx.Err(); err != nil {
			return attempt - 1, err
		}
		cur := payload
		if reg != nil {
			var err error
			cur, err = reg.ExecuteSequential(ctx, HookBeforeRequest, cur)
			if err != nil {
				return attempt, err
			}
		}
		if err := fn(ctx, attempt, cur); err == nil {
			return attempt, nil
		} else {
			lastErr = err
		}
		if attempt < attempts && policy.BaseDelay > 0 {
			timer := time.NewTimer(policy.BaseDelay)
			select {
			case <-ctx.Done():
				timer.Stop()
				return attempt, ctx.Err()
			case <-timer.C:
			}
		}
	}
	return attempts, errors.Join(ErrRetryExhausted, lastErr)
}
