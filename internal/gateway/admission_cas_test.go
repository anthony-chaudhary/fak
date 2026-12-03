package gateway

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
)

// TestAdmissionC2048ConcurrentFastPath exercises 2048 concurrent Acquire/Release
// round-trips across distinct lanes on the lock-free CAS + per-lane slot ring path.
func TestAdmissionC2048ConcurrentFastPath(t *testing.T) {
	c := NewAdmissionController(AdmissionPolicy{
		MaxNumSeqs:  4096,
		TokenBudget: 1 << 20,
		MaxWaiting:  4096,
		AgingRounds: 1,
	})

	const workers = 2048
	var wg sync.WaitGroup
	var errCount atomic.Int64
	wg.Add(workers)
	for i := 0; i < workers; i++ {
		go func(id int) {
			defer wg.Done()
			lease, err := c.Acquire(context.Background(), SeqRequest{
				TraceID: fmt.Sprintf("c2048-lane-%d", id),
				Tokens:  32,
			})
			if err != nil {
				errCount.Add(1)
				return
			}
			_ = c.Stats()
			lease.Release()
		}(i)
	}
	wg.Wait()

	if errCount.Load() != 0 {
		t.Fatalf("unexpected Acquire errors: %d", errCount.Load())
	}
	st := c.Stats()
	if st.Running != 0 || st.TokensInUse != 0 || st.Waiting != 0 {
		t.Fatalf("post-drain stats = %+v, want Running=0 TokensInUse=0 Waiting=0", st)
	}
	if st.Admitted != workers {
		t.Fatalf("Admitted = %d, want %d", st.Admitted, workers)
	}
}

// TestAdmissionCASRespectsCapsUnderContention verifies that lock-free CAS reservation
// never exceeds MaxNumSeqs or TokenBudget under heavy concurrent contention.
func TestAdmissionCASRespectsCapsUnderContention(t *testing.T) {
	const maxSeqs = 16
	const tokenBudget = 160
	c := NewAdmissionController(AdmissionPolicy{
		MaxNumSeqs:  maxSeqs,
		TokenBudget: tokenBudget,
		MaxWaiting:  1024,
		AgingRounds: 1,
	})

	const workers = 256
	var wg sync.WaitGroup
	var peakRunning atomic.Int64
	var peakTokens atomic.Int64
	wg.Add(workers)
	for i := 0; i < workers; i++ {
		go func(id int) {
			defer wg.Done()
			lease, err := c.Acquire(context.Background(), SeqRequest{
				TraceID: fmt.Sprintf("cap-lane-%d", id),
				Tokens:  10,
			})
			if err != nil {
				return
			}
			st := c.Stats()
			for {
				cur := peakRunning.Load()
				if int64(st.Running) <= cur || peakRunning.CompareAndSwap(cur, int64(st.Running)) {
					break
				}
			}
			for {
				cur := peakTokens.Load()
				if int64(st.TokensInUse) <= cur || peakTokens.CompareAndSwap(cur, int64(st.TokensInUse)) {
					break
				}
			}
			lease.Release()
		}(i)
	}
	wg.Wait()

	if peakRunning.Load() > maxSeqs {
		t.Fatalf("peak Running = %d > MaxNumSeqs %d", peakRunning.Load(), maxSeqs)
	}
	if peakTokens.Load() > tokenBudget {
		t.Fatalf("peak TokensInUse = %d > TokenBudget %d", peakTokens.Load(), tokenBudget)
	}
	st := c.Stats()
	if st.Running != 0 || st.TokensInUse != 0 {
		t.Fatalf("post-drain stats = %+v, want Running=0 TokensInUse=0", st)
	}
}

// BenchmarkAdmissionC2048 measures parallel Acquire+Release throughput on the lock-free
// reservation CAS + per-lane slot ring fast path.
func BenchmarkAdmissionC2048(b *testing.B) {
	c := NewAdmissionController(AdmissionPolicy{
		MaxNumSeqs:  8192,
		TokenBudget: 1 << 24,
		MaxWaiting:  8192,
		AgingRounds: 1,
	})
	b.SetParallelism(64)
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		i := 0
		for pb.Next() {
			i++
			lease, err := c.Acquire(context.Background(), SeqRequest{
				TraceID: fmt.Sprintf("bench-%d", i&1023),
				Tokens:  16,
			})
			if err != nil {
				b.Fatalf("Acquire failed: %v", err)
			}
			lease.Release()
		}
	})
}
