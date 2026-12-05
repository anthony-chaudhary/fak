package compute

import (
	"testing"
	"time"
)

func TestHotPathNext100Bug122_WatchSignalNilSignal(t *testing.T) {
	t.Run("NilSignalReturnsNil", func(t *testing.T) {
		w := NewLinkHealthWatchdog(WatchdogConfig{}, nil)
		if sw := w.WatchSignal(nil, 1, time.Millisecond, nil, nil); sw != nil {
			t.Fatalf("WatchSignal(nil) = %+v, want nil", sw)
		}
		stalled := false
		if sw := w.WatchSignal(nil, 1, time.Millisecond, nil, func() {
			stalled = true
		}); sw != nil {
			t.Fatalf("WatchSignal(nil) with callback = %+v, want nil", sw)
		}
		if got := w.CheckWatches(); got != 0 {
			t.Fatalf("CheckWatches() = %d, want 0", got)
		}
		if stalled {
			t.Fatalf("onStall invoked for nil signal")
		}
	})

	t.Run("ValidSignalRegistersAndClearsOnCompletion", func(t *testing.T) {
		w := NewLinkHealthWatchdog(WatchdogConfig{}, nil)
		sig := NewHSAMemorySignal("sig-valid", 0, 0x1000)
		sw := w.WatchSignal(sig, 1, time.Second, nil, nil)
		if sw == nil {
			t.Fatal("WatchSignal(non-nil) returned nil, want non-nil")
		}
		if sw.SignalID != sig.SignalID || sw.Signal != sig || sw.TargetValue != 1 {
			t.Fatalf("unexpected SignalWatch fields: %+v", sw)
		}
		sig.StoreRelease(1)
		if got := w.CheckWatches(); got != 0 {
			t.Fatalf("CheckWatches() after completion = %d, want 0", got)
		}
	})
}
