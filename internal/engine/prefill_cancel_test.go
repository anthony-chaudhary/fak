package engine

import (
	"context"
	"errors"
	"testing"
	"time"
)

func TestPrefillCancelController_DisabledIsNoOp(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	ctrl, err := NewPrefillCancelController(ctx, PrefillCancelConfig{Enabled: false})
	if err != nil {
		t.Fatalf("NewPrefillCancelController failed: %v", err)
	}
	ctrl.Cancel()
	if ctrl.ShouldCheck(64) {
		t.Fatalf("expected ShouldCheck=false when disabled")
	}
	if err := ctrl.Check(64, 256); err != nil {
		t.Fatalf("expected nil error when disabled, got %v", err)
	}
	rec := ctrl.Receipt(256, 256)
	if rec.Cancelled || rec.ChecksPerformed != 0 {
		t.Fatalf("unexpected receipt when disabled: %+v", rec)
	}
}

func TestPrefillCancelController_ExplicitAndContextCancellation(t *testing.T) {
	t.Run("explicit_cancel", func(t *testing.T) {
		ctrl, err := NewPrefillCancelController(context.Background(), PrefillCancelConfig{
			Enabled:             true,
			CheckIntervalTokens: 64,
		})
		if err != nil {
			t.Fatalf("NewPrefillCancelController failed: %v", err)
		}
		if ctrl.ShouldCheck(32) {
			t.Fatalf("expected ShouldCheck(32)=false for interval 64")
		}
		if !ctrl.ShouldCheck(64) {
			t.Fatalf("expected ShouldCheck(64)=true for interval 64")
		}
		if err := ctrl.Check(64, 256); err != nil {
			t.Fatalf("unexpected cancel before Cancel(): %v", err)
		}

		ctrl.Cancel()
		err = ctrl.Check(128, 256)
		if !errors.Is(err, ErrPrefillCancelled) {
			t.Fatalf("expected ErrPrefillCancelled, got %v", err)
		}
		var cancelErr *PrefillCancelledError
		if !errors.As(err, &cancelErr) {
			t.Fatalf("expected *PrefillCancelledError, got %T", err)
		}
		if cancelErr.Receipt.Reason != PrefillCancelExplicit || cancelErr.Receipt.ProcessedTokens != 128 {
			t.Fatalf("unexpected cancel receipt: %+v", cancelErr.Receipt)
		}
	})

	t.Run("context_cancelled", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		ctrl, err := NewPrefillCancelController(ctx, PrefillCancelConfig{Enabled: true})
		if err != nil {
			t.Fatalf("NewPrefillCancelController failed: %v", err)
		}
		cancel()

		err = ctrl.Check(16, 128)
		if !errors.Is(err, ErrPrefillCancelled) {
			t.Fatalf("expected ErrPrefillCancelled, got %v", err)
		}
		rec := ctrl.Receipt(16, 128)
		if !rec.Cancelled || rec.Reason != PrefillCancelContextCancelled {
			t.Fatalf("unexpected receipt: %+v", rec)
		}
	})

	t.Run("deadline_exceeded", func(t *testing.T) {
		ctx, cancel := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
		defer cancel()
		ctrl, err := NewPrefillCancelController(ctx, PrefillCancelConfig{Enabled: true})
		if err != nil {
			t.Fatalf("NewPrefillCancelController failed: %v", err)
		}

		err = ctrl.Check(8, 128)
		if !errors.Is(err, ErrPrefillCancelled) {
			t.Fatalf("expected ErrPrefillCancelled, got %v", err)
		}
		rec := ctrl.Receipt(8, 128)
		if !rec.Cancelled || rec.Reason != PrefillCancelDeadlineExceeded {
			t.Fatalf("unexpected receipt: %+v", rec)
		}
	})
}

func TestPrefillCancelController_RejectsNegativeInterval(t *testing.T) {
	if _, err := NewPrefillCancelController(context.Background(), PrefillCancelConfig{
		Enabled:             true,
		CheckIntervalTokens: -1,
	}); err == nil {
		t.Fatalf("expected error for negative CheckIntervalTokens")
	}
}
