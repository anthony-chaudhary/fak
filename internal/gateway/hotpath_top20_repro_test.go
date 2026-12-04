package gateway

import (
	"context"
	"fmt"
	"sync"
	"testing"
	"time"
)

func TestBug12FastPathCASReleaseStrandsWaiter(t *testing.T) {
	for iter := 0; iter < 10000; iter++ {
		c := NewAdmissionController(AdmissionPolicy{
			MaxNumSeqs:  1,
			TokenBudget: 100,
			MaxWaiting:  16,
			AgingRounds: 1,
		})
		ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
		var wg sync.WaitGroup
		wg.Add(2)
		var acqErr error
		go func() {
			defer wg.Done()
			id := fmt.Sprintf("offer-%d", iter)
			v := c.Offer(SeqRequest{TraceID: id, Tokens: 10})
			if v == VerdictAdmitted {
				c.completeAndSchedule(id)
			}
		}()
		go func() {
			defer wg.Done()
			lease, err := c.Acquire(ctx, SeqRequest{TraceID: fmt.Sprintf("acq-%d", iter), Tokens: 10})
			if err != nil {
				acqErr = err
				return
			}
			lease.Release()
		}()
		wg.Wait()
		cancel()
		if acqErr != nil {
			st := c.Stats()
			t.Fatalf("iter %d: Acquire failed (%v) with stats=%+v", iter, acqErr, st)
		}
	}
}

func TestBug13CompleteGrowSettleRace(t *testing.T) {
	c := NewAdmissionController(AdmissionPolicy{
		MaxNumSeqs:  64,
		TokenBudget: 4096,
		MaxWaiting:  64,
		AgingRounds: 1,
	})
	for iter := 0; iter < 500; iter++ {
		traceID := fmt.Sprintf("bug13-%d", iter)
		lease, err := c.Acquire(context.Background(), SeqRequest{TraceID: traceID, Tokens: 16})
		if err != nil {
			t.Fatalf("iter %d: Acquire failed: %v", iter, err)
		}
		var wg sync.WaitGroup
		wg.Add(3)
		go func() {
			defer wg.Done()
			lease.Release()
		}()
		go func() {
			defer wg.Done()
			_ = lease.Grow(16)
		}()
		go func() {
			defer wg.Done()
			c.Settle(lease.traceID, 8)
		}()
		wg.Wait()
		st := c.Stats()
		if st.Running != 0 || st.TokensInUse != 0 {
			t.Fatalf("iter %d: leaked state after Release+Grow+Settle: %+v", iter, st)
		}
	}
}
