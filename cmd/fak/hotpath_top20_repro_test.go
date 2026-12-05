package main

import (
	"context"
	"sync"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/ggufload"
)

func TestInkling2PrefixHitWatchObserveRace(t *testing.T) {
	var watch inkling2PrefixHitWatch
	const workers = 8
	var wg sync.WaitGroup
	wg.Add(workers)
	start := make(chan struct{})
	for i := 0; i < workers; i++ {
		go func() {
			defer wg.Done()
			<-start
			for j := 0; j < 20; j++ {
				_ = watch.observe(4096, 0, true)
			}
		}()
	}
	close(start)
	wg.Wait()
	if got := watch.observe(4096, 4096, true); got != "" {
		t.Fatalf("expected no warning on warm hit, got %q", got)
	}
}

func TestInkling2DropCachedSlotsPreservesLedger(t *testing.T) {
	scalar := newInkling2LoopEngineFrom(func() (ggufload.Inkling2LoopSession, error) {
		return &inkling2ServeSpecFakeSession{
			depth:   4,
			nextTok: func(pos, tok int) int { return 100 + pos + tok },
		}, nil
	})
	defer scalar.Close()
	scalar.prefixReuse = inkling2PrefixReuseOn
	scalar.slots = 1

	if _, err := scalar.Generate(context.Background(), []int{1, 2, 3, 4}, 1, nil, func(int) bool { return true }); err != nil {
		t.Fatalf("first Generate: %v", err)
	}
	ledgerBefore := scalar.prefixState().ledger

	if err := scalar.dropCachedSlots(); err != nil {
		t.Fatalf("dropCachedSlots: %v", err)
	}

	if _, err := scalar.Generate(context.Background(), []int{1, 2, 3, 4}, 1, nil, func(int) bool { return true }); err != nil {
		t.Fatalf("second Generate: %v", err)
	}
	ledgerAfter := scalar.prefixState().ledger

	if ledgerBefore != ledgerAfter {
		t.Fatalf("ledger changed across dropCachedSlots: before=%p after=%p", ledgerBefore, ledgerAfter)
	}
}
