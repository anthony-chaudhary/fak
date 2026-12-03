package metalgemm

import (
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
)

func TestB31BenchExclusiveRefusesInsteadOfQueueing(t *testing.T) {
	gate := NewBenchExclusiveGate(BenchExclusiveConfig{Enabled: true})

	release1, err := gate.TryAttach("bench-worker-1")
	if err != nil {
		t.Fatalf("first TryAttach failed: %v", err)
	}
	if !gate.IsAttached() || gate.ActiveOwner() != "bench-worker-1" {
		t.Fatalf("unexpected attached state: attached=%v owner=%q", gate.IsAttached(), gate.ActiveOwner())
	}

	// Second attach must be refused immediately without blocking.
	if _, err := gate.TryAttach("bench-worker-2"); !errors.Is(err, ErrBenchExclusiveBusy) {
		t.Fatalf("expected ErrBenchExclusiveBusy, got %v", err)
	}
	if gate.RefusalCount() != 1 {
		t.Fatalf("expected RefusalCount=1, got %d", gate.RefusalCount())
	}

	// Idempotent double-release must leave state clean for next owner.
	release1()
	release1()
	if gate.IsAttached() || gate.ActiveOwner() != "" {
		t.Fatalf("expected idle gate after release, got attached=%v owner=%q", gate.IsAttached(), gate.ActiveOwner())
	}

	release2, err := gate.TryAttach("bench-worker-2")
	if err != nil {
		t.Fatalf("TryAttach after release failed: %v", err)
	}
	// Calling stale release1 again must not drop bench-worker-2's lease.
	release1()
	if !gate.IsAttached() || gate.ActiveOwner() != "bench-worker-2" {
		t.Fatalf("stale release corrupted active owner: attached=%v owner=%q", gate.IsAttached(), gate.ActiveOwner())
	}
	release2()
}

func TestB31BenchExclusiveConcurrentContentionAndDisabledMode(t *testing.T) {
	gate := NewBenchExclusiveGate(BenchExclusiveConfig{Enabled: true})

	const workers = 16
	var active atomic.Int32
	var succeeded atomic.Int32
	var refused atomic.Int32

	var wg sync.WaitGroup
	start := make(chan struct{})
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			<-start
			rel, err := gate.TryAttach(fmt.Sprintf("w-%d", id))
			if err != nil {
				if errors.Is(err, ErrBenchExclusiveBusy) {
					refused.Add(1)
					return
				}
				t.Errorf("unexpected error: %v", err)
				return
			}
			if cur := active.Add(1); cur != 1 {
				t.Errorf("exclusivity violated: active=%d", cur)
			}
			succeeded.Add(1)
			active.Add(-1)
			rel()
		}(i)
	}
	close(start)
	wg.Wait()

	if succeeded.Load() < 1 || succeeded.Load()+refused.Load() != workers {
		t.Fatalf("unexpected outcomes: succeeded=%d refused=%d", succeeded.Load(), refused.Load())
	}
	if gate.IsAttached() {
		t.Fatal("gate should be idle after all workers finish")
	}

	// Disabled mode allows concurrent attachments without refusal.
	disabled := NewBenchExclusiveGate(BenchExclusiveConfig{Enabled: false})
	r1, err1 := disabled.TryAttach("a")
	r2, err2 := disabled.TryAttach("b")
	if err1 != nil || err2 != nil {
		t.Fatalf("disabled mode should allow concurrent attach: err1=%v err2=%v", err1, err2)
	}
	r1()
	r2()
}
