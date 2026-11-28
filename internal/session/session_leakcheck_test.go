package session

import (
	"context"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/leakcheck"
)

type sessionFakeTB struct {
	failed bool
	msgs   []string
}

func (f *sessionFakeTB) Helper() {}
func (f *sessionFakeTB) Errorf(format string, args ...any) {
	f.failed = true
	f.msgs = append(f.msgs, fmt.Sprintf(format, args...))
}
func (f *sessionFakeTB) Fatalf(format string, args ...any) {
	f.failed = true
	f.msgs = append(f.msgs, fmt.Sprintf(format, args...))
}

// fak-test:runtime fast est=15ms lane=default
func TestLeakCheck_TableAndSideMapsBoundedSize(t *testing.T) {
	const limit = 16
	const steps = 400

	tbl := NewTableWithLimit(limit)
	tbl.WatchRelayShadow(0.5, func(RelayShadowEvent) {})

	sched := NewScheduler(WeightedFair)
	sched.Attach(tbl, AttachOptions{})
	baseNow := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)

	// 1. Table state, LRU index, and side maps (relayArmed, terminateSignals, inputLeases)
	// plus attached Scheduler (credits, reservations, intents, epochs) stay bounded by limit.
	leakcheck.BoundedSize(t, steps, limit, func(i int) {
		trace := fmt.Sprintf("trace-%04d", i)
		now := baseNow.Add(time.Duration(i) * time.Millisecond)

		tbl.SetBudget(trace, Budget{
			TurnsLeft:         10,
			TokensLeft:        1000,
			ContextTokensLeft: 100,
			ContextTokensCap:  100,
		})
		tbl.SetPriority(trace, i%5)
		tbl.SetTurnIntent(trace, TurnIntent{
			Prefix:           fmt.Sprintf("pfx-%04d", i),
			ArrivingInMillis: 500,
		})
		tbl.DebitUsage(trace, Usage{OutputTokens: 10, ContextTokens: 80})
		_ = tbl.TerminateSignal(trace)
		_, _ = tbl.AcquireInputLease(trace, "holder-1", time.Minute)

		_, _ = sched.Pick()
		_ = sched.ReserveKnownComing(now)
	}, func() int {
		tbl.mu.RLock()
		nState := len(tbl.state)
		nIdx := len(tbl.index)
		nLRU := tbl.lru.Len()
		nRelay := len(tbl.relayArmed)
		nTerm := len(tbl.terminateSignals)
		nLease := len(tbl.inputLeases)
		tbl.mu.RUnlock()

		sched.mu.Lock()
		nCredits := len(sched.credits)
		nRes := len(sched.reservations)
		nIntents := len(sched.intents)
		nEpochs := len(sched.epochs)
		sched.mu.Unlock()

		maxN := nState
		for _, v := range []int{nIdx, nLRU, nRelay, nTerm, nLease, nCredits, nRes, nIntents, nEpochs} {
			if v > maxN {
				maxN = v
			}
		}
		return maxN
	})

	if got := tbl.Len(); got != limit {
		t.Fatalf("final Table.Len() = %d, want %d", got, limit)
	}

	// 2. CostRing is bounded by CostRingSize across arbitrary turn debits on a single trace.
	const singleTrace = "trace-costring"
	tbl.SetBudget(singleTrace, Budget{TurnsLeft: Unbounded, TokensLeft: Unbounded})
	leakcheck.BoundedSize(t, 200, CostRingSize, func(i int) {
		tbl.DebitUsage(singleTrace, Usage{OutputTokens: i + 1, ContextTokens: (i + 1) * 10})
	}, func() int {
		return tbl.Get(singleTrace).Cost.Count
	})

	// Positive control: an unbounded session map without trimLocked fires BoundedSize.
	unbounded := make(map[string]State)
	f := &sessionFakeTB{}
	leakcheck.BoundedSize(f, steps, limit, func(i int) {
		trace := fmt.Sprintf("unbounded-%04d", i)
		unbounded[trace] = DefaultState(trace)
	}, func() int { return len(unbounded) })
	if !f.failed {
		t.Fatal("positive control: BoundedSize must fail when session map grows without LRU trimming")
	}
}

// fak-test:runtime fast est=25ms lane=default
func TestLeakCheck_WaitResumeAndTerminateStable(t *testing.T) {
	tbl := NewTableWithLimit(32)

	leakcheck.Stable(t, leakcheck.StableOpts{
		Iters:  30,
		Warmup: 2,
		Slack:  4,
		Settle: 500 * time.Millisecond,
	}, func(i int) {
		trace := fmt.Sprintf("wait-trace-%04d", i)
		tbl.Transition(trace, Paused, "hold")

		ctx, cancel := context.WithCancel(context.Background())
		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			_ = tbl.WaitResume(ctx, trace)
		}()

		// Half the iterations wake via Transition(Running); half wake via context cancellation.
		if i%2 == 0 {
			time.Sleep(1 * time.Millisecond)
			tbl.Transition(trace, Running, "")
			cancel()
		} else {
			cancel()
		}
		wg.Wait()

		// Ensure cancelled waiter channels do not linger in resumeWaiters.
		tbl.Transition(trace, Running, "")
		tbl.mu.RLock()
		waiters := len(tbl.resumeWaiters[trace])
		tbl.mu.RUnlock()
		if waiters != 0 {
			t.Fatalf("iter %d: leaked %d resumeWaiters for %s", i, waiters, trace)
		}
	})

	// Positive control: an un-signalled / un-cancelled waiter goroutine fires Stable.
	release := make(chan struct{})
	defer close(release)
	f := &sessionFakeTB{}
	leakcheck.Stable(f, leakcheck.StableOpts{
		Iters:  12,
		Warmup: 1,
		Slack:  2,
		Settle: 100 * time.Millisecond,
	}, func(i int) {
		go func() { <-release }()
	})
	if !f.failed {
		t.Fatal("positive control: Stable must fail when WaitResume goroutines leak")
	}
}

// fak-test:runtime fast est=20ms lane=default
func TestLeakCheck_SessionDecideAllocScaling(t *testing.T) {
	// Per-turn Decide + DebitUsage on a live trace must be O(1) in allocation regardless
	// of how many other sessions are resident in the Table.
	setup := func(size int) func() {
		tbl := NewTableWithLimit(size + 32)
		for i := 0; i < size; i++ {
			tr := fmt.Sprintf("peer-%05d", i)
			tbl.SetBudget(tr, Budget{TurnsLeft: Unbounded, TokensLeft: Unbounded})
		}
		active := "active-session"
		tbl.SetBudget(active, Budget{TurnsLeft: Unbounded, TokensLeft: Unbounded})
		return func() {
			v := tbl.Decide(active)
			if !v.Proceed {
				t.Fatal("expected active session to proceed")
			}
			tbl.DebitUsage(active, Usage{OutputTokens: 16, ContextTokens: 128})
		}
	}

	ratio := leakcheck.AllocScaling(t, leakcheck.ScalingOpts{
		Small:    16,
		Large:    2048,
		Iters:    64,
		Warmup:   32,
		MaxRatio: 2.0,
	}, setup)
	if ratio > 2.0 {
		t.Fatalf("Table.Decide/DebitUsage allocation scaled with table occupancy: ratio=%.2f", ratio)
	}

	// Positive control: an operation that snapshots all resident sessions per turn fires AllocScaling.
	f := &sessionFakeTB{}
	leakcheck.AllocScaling(f, leakcheck.ScalingOpts{
		Small:    16,
		Large:    2048,
		Iters:    32,
		Warmup:   16,
		MaxRatio: 2.0,
	}, func(size int) func() {
		return func() {
			snap := make([]State, size)
			snap[0] = State{TraceID: "x"}
			_ = snap
		}
	})
	if !f.failed {
		t.Fatal("positive control: AllocScaling must fail when per-turn work allocates O(table-size)")
	}
}
