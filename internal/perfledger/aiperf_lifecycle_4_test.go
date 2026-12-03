package perfledger

import (
	"context"
	"errors"
	"testing"
	"time"
)

func TestDeadlineScheduler_FallbackLadder(t *testing.T) {
	// timerfd unavailable -> sleep_thread selected.
	sched, err := NewDeadlineScheduler(DefaultDeadlineFallbackLadder, time.Now, &DeadlineBackendProber{
		Available: func(b DeadlineBackend) bool {
			return b != BackendTimerFD
		},
		Sleep: func(context.Context, DeadlineBackend, time.Duration) error { return nil },
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if sched.ActiveBackend() != BackendSleepThread {
		t.Fatalf("want %s, got %s", BackendSleepThread, sched.ActiveBackend())
	}
	if len(sched.TriedBackends()) != 2 {
		t.Fatalf("want 2 tried backends, got %v", sched.TriedBackends())
	}

	// Only event_loop_timer available -> falls all the way down ladder.
	sched2, err := NewDeadlineScheduler(DefaultDeadlineFallbackLadder, time.Now, &DeadlineBackendProber{
		Available: func(b DeadlineBackend) bool {
			return b == BackendEventLoopTimer
		},
		Sleep: func(context.Context, DeadlineBackend, time.Duration) error { return nil },
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if sched2.ActiveBackend() != BackendEventLoopTimer {
		t.Fatalf("want %s, got %s", BackendEventLoopTimer, sched2.ActiveBackend())
	}

	// None available -> ErrNoDeadlineBackend.
	if _, err := NewDeadlineScheduler(DefaultDeadlineFallbackLadder, time.Now, &DeadlineBackendProber{
		Available: func(DeadlineBackend) bool { return false },
	}); !errors.Is(err, ErrNoDeadlineBackend) {
		t.Fatalf("want ErrNoDeadlineBackend, got %v", err)
	}
}

func TestDeadlineScheduler_WaitUntilAndCatchup(t *testing.T) {
	base := time.Unix(1700000000, 0)
	cur := base
	var slept time.Duration

	sched, err := NewDeadlineScheduler(DefaultDeadlineFallbackLadder, func() time.Time { return cur }, &DeadlineBackendProber{
		Available: func(b DeadlineBackend) bool { return b == BackendTimerFD },
		Sleep: func(_ context.Context, _ DeadlineBackend, d time.Duration) error {
			slept = d
			cur = cur.Add(d + 200*time.Microsecond)
			return nil
		},
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if sched.ActiveBackend() != BackendTimerFD {
		t.Fatalf("want %s, got %s", BackendTimerFD, sched.ActiveBackend())
	}

	deadline := base.Add(10 * time.Millisecond)
	rec, err := sched.WaitUntil(context.Background(), deadline)
	if err != nil {
		t.Fatalf("WaitUntil failed: %v", err)
	}
	if slept != 10*time.Millisecond {
		t.Fatalf("want slept 10ms, got %v", slept)
	}
	if rec.Oversleep != 200*time.Microsecond {
		t.Fatalf("want oversleep 200us, got %v", rec.Oversleep)
	}

	// Past deadline returns immediately with CatchUp recorded.
	slept = 0
	past := cur.Add(-3 * time.Millisecond)
	recPast, err := sched.WaitUntil(context.Background(), past)
	if err != nil {
		t.Fatalf("WaitUntil past failed: %v", err)
	}
	if slept != 0 || recPast.CatchUp != 3*time.Millisecond {
		t.Fatalf("unexpected past receipt: slept=%v, rec=%+v", slept, recPast)
	}

	// NextAbsoluteDeadline preserves cumulative schedule within catchup window
	// and re-anchors once lag exceeds maxCatchup.
	next, reanchored, err := NextAbsoluteDeadline(base, 5*time.Millisecond, base.Add(2*time.Millisecond), 10*time.Millisecond)
	if err != nil || reanchored || !next.Equal(base.Add(5*time.Millisecond)) {
		t.Fatalf("unexpected cumulative deadline: next=%v reanchored=%v err=%v", next, reanchored, err)
	}

	nowLate := base.Add(25 * time.Millisecond)
	next2, reanchored2, err := NextAbsoluteDeadline(base, 5*time.Millisecond, nowLate, 10*time.Millisecond)
	if err != nil || !reanchored2 || !next2.Equal(nowLate.Add(5*time.Millisecond)) {
		t.Fatalf("unexpected reanchored deadline: next=%v reanchored=%v err=%v", next2, reanchored2, err)
	}
}
