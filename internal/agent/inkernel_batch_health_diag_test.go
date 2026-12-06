package agent

import (
	"io"
	"os"
	"strings"
	"testing"
	"time"
)

func captureBatchHealthStderr(t *testing.T, enabled bool, fn func()) string {
	t.Helper()
	prevDiag := batchHealthDiagEnabled
	prevStderr := os.Stderr
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatalf("os.Pipe: %v", err)
	}
	batchHealthDiagEnabled = enabled
	os.Stderr = w
	defer func() {
		batchHealthDiagEnabled = prevDiag
		os.Stderr = prevStderr
		_ = r.Close()
	}()

	fn()

	if err := w.Close(); err != nil {
		t.Fatalf("close pipe writer: %v", err)
	}
	out, err := io.ReadAll(r)
	if err != nil {
		t.Fatalf("read pipe: %v", err)
	}
	return string(out)
}

func TestBatchHealthFloorTransitionDiagnostics(t *testing.T) {
	t.Run("calibration_seed_on_unchanged_final_sample_then_update", func(t *testing.T) {
		p, h := batchHealthWithFloor(t, 0)
		out := captureBatchHealthStderr(t, true, func() {
			h.observeSerial(20*time.Millisecond, 1)
			h.observeSerial(50*time.Millisecond, 1)
			for i := 2; i < batchStepSeedSamples; i++ {
				h.observeSerial(30*time.Millisecond, 1)
			}
			h.observeBatched(80*time.Millisecond, 2)
		})
		if p.batchSeedSamples.Load() != batchStepSeedSamples {
			t.Fatalf("batchSeedSamples = %d, want %d", p.batchSeedSamples.Load(), batchStepSeedSamples)
		}
		assertFloor(t, p, 40*time.Millisecond)
		if strings.Count(out, "floor_seed_ns=50000000") != 1 {
			t.Fatalf("expected exactly one floor_seed_ns=50000000, got:\n%s", out)
		}
		if strings.Count(out, "floor_update_ns=40000000 old_ns=50000000 source=batched lanes=2") != 1 {
			t.Fatalf("expected exactly one floor_update_ns=40000000, got:\n%s", out)
		}
	})

	t.Run("preset_floor_lowering_emits_update_not_seed", func(t *testing.T) {
		p, h := batchHealthWithFloor(t, 50*time.Millisecond)
		out := captureBatchHealthStderr(t, true, func() {
			h.observeSerial(35*time.Millisecond, 1)
		})
		if p.batchSeedSamples.Load() != 0 {
			t.Fatalf("batchSeedSamples = %d, want 0", p.batchSeedSamples.Load())
		}
		assertFloor(t, p, 35*time.Millisecond)
		if strings.Contains(out, "floor_seed_ns=") {
			t.Fatalf("unexpected floor_seed_ns on preset floor:\n%s", out)
		}
		if strings.Count(out, "floor_update_ns=35000000 old_ns=50000000 source=serial lanes=1") != 1 {
			t.Fatalf("expected floor_update_ns=35000000, got:\n%s", out)
		}
	})

	t.Run("disabled_diagnostics_emits_nothing", func(t *testing.T) {
		p, h := batchHealthWithFloor(t, 0)
		out := captureBatchHealthStderr(t, false, func() {
			h.observeSerial(20*time.Millisecond, 1)
			h.observeSerial(50*time.Millisecond, 1)
			for i := 2; i < batchStepSeedSamples; i++ {
				h.observeSerial(30*time.Millisecond, 1)
			}
			h.observeSerial(25*time.Millisecond, 1)
		})
		assertFloor(t, p, 25*time.Millisecond)
		if out != "" {
			t.Fatalf("expected empty stderr when disabled, got:\n%s", out)
		}
	})
}
