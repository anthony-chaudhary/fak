package gateway

import (
	"context"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/session"
)

func TestBug11AdmissionCompleteAndExpireReturnFleetPoolTokens(t *testing.T) {
	t.Run("complete_returns_fleet_tokens", func(t *testing.T) {
		c := NewAdmissionController(AdmissionPolicy{
			MaxNumSeqs:  4,
			TokenBudget: 200,
			MaxWaiting:  4,
		})
		pool := session.NewPool(100)
		c.SetFleet(pool)

		ctx := context.Background()
		lease1, err := c.Acquire(ctx, SeqRequest{TraceID: "req-1", Tokens: 60})
		if err != nil {
			t.Fatalf("first Acquire failed: %v", err)
		}
		lease1.Release()
		if got := pool.Remaining(); got != 100 {
			t.Fatalf("pool.Remaining() after Release = %d, want 100", got)
		}

		lease2, err := c.Acquire(ctx, SeqRequest{TraceID: "req-2", Tokens: 60})
		if err != nil {
			t.Fatalf("second Acquire failed: %v", err)
		}
		lease2.Release()
	})

	t.Run("expire_requests_returns_fleet_tokens", func(t *testing.T) {
		t0 := time.Date(2026, 12, 4, 12, 0, 0, 0, time.UTC)
		c := NewAdmissionController(AdmissionPolicy{
			MaxNumSeqs:  4,
			TokenBudget: 200,
			MaxWaiting:  4,
		})
		pool := session.NewPool(100)
		c.SetFleet(pool)
		c.SetClock(func() time.Time { return t0 })

		v := c.Offer(SeqRequest{
			TraceID:   "exp-1",
			Tokens:    60,
			DecodeTTL: 10 * time.Millisecond,
			CreatedAt: t0,
		})
		if v != VerdictAdmitted {
			t.Fatalf("Offer verdict = %v, want %v", v, VerdictAdmitted)
		}

		expired := c.ExpireRequests(t0.Add(20 * time.Millisecond))
		if len(expired) != 1 || expired[0] != "exp-1" {
			t.Fatalf("ExpireRequests = %v, want [exp-1]", expired)
		}
		if got := pool.Remaining(); got != 100 {
			t.Fatalf("pool.Remaining() after ExpireRequests = %d, want 100", got)
		}

		lease, err := c.Acquire(context.Background(), SeqRequest{TraceID: "exp-2", Tokens: 60})
		if err != nil {
			t.Fatalf("Acquire after ExpireRequests failed: %v", err)
		}
		lease.Release()
	})
}
