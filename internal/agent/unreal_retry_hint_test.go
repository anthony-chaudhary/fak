package agent

import (
	"testing"
	"time"
)

func TestUnrealRetryHintAndBackoff(t *testing.T) {
	d, ok := ParseRateLimitMessageHint("rate_limit_exceeded", "Rate limit reached. Please try again in 11.054s.")
	if !ok || d != 11054*time.Millisecond {
		t.Fatalf("expected 11054ms, got %v (ok=%v)", d, ok)
	}

	d2, ok2 := ParseRateLimitMessageHint("rate_limit_exceeded", "try again in 28ms")
	if !ok2 || d2 != 28*time.Millisecond {
		t.Fatalf("expected 28ms, got %v (ok=%v)", d2, ok2)
	}

	if _, ok := ParseRateLimitMessageHint("insufficient_quota", "try again in 5s"); ok {
		t.Fatalf("expected non-rate_limit_exceeded code to be ignored")
	}

	// Server hint must never be shortened by jitter.
	delay := ComputeUnrealRetryDelay(500*time.Millisecond, 2*time.Second, 5*time.Second, 0.5)
	if delay != 5*time.Second {
		t.Fatalf("expected 5s server hint preserved, got %v", delay)
	}

	// Without server hint, jitter only shortens computed backoff.
	jittered := ComputeUnrealRetryDelay(1*time.Second, 0, 0, 0.5)
	if jittered != 500*time.Millisecond {
		t.Fatalf("expected 500ms jittered backoff, got %v", jittered)
	}
}
