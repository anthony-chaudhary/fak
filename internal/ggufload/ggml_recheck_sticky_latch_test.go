package ggufload

import (
	"errors"
	"testing"
)

func TestGGMLRecheckStickyErrorLatch(t *testing.T) {
	var latch StickyErrorLatch
	boom := errors.New("command buffer aborted")

	calls := 0
	if err := latch.Run(func() error {
		calls++
		return nil
	}); err != nil {
		t.Fatalf("unexpected error on healthy run: %v", err)
	}
	if calls != 1 {
		t.Fatalf("calls = %d, want 1", calls)
	}

	if err := latch.Run(func() error {
		calls++
		return boom
	}); !errors.Is(err, boom) {
		t.Fatalf("got err=%v, want %v", err, boom)
	}

	if err := latch.Run(func() error {
		calls++
		return nil
	}); !errors.Is(err, ErrStickyBackendPoisoned) || !errors.Is(err, boom) {
		t.Fatalf("expected poisoned error wrapping %v, got %v", boom, err)
	}
	if calls != 2 {
		t.Fatalf("poisoned latch invoked callback: calls=%d, want 2", calls)
	}

	latch.Reset()
	if err := latch.Run(func() error {
		calls++
		return nil
	}); err != nil {
		t.Fatalf("unexpected error after Reset: %v", err)
	}
	if calls != 3 {
		t.Fatalf("calls after Reset = %d, want 3", calls)
	}
}
