package agent

import (
	"context"
	"errors"
	"reflect"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/model"
)

// Busy never falls back to the blocking serial Session.Step: once the owner is
// held, waits stay ctx-aware, so a cancelled lane returns without a serial step.
// fak-test:runtime fast est=20ms lane=default
func TestInKernelV41BusyWaitStaysCancellable(t *testing.T) {
	lanes, _ := v41DriverLanes(2, 2)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	calls, waits, serial := 0, 0, 0
	ops := inKernelV41DecodeOps{
		batch: func(input []model.V41BatchLane) (model.V41BatchResult, error) {
			calls++
			return v41DriverRefusal(input), model.ErrV41BatchBusy
		},
		serial: func(*model.Session, int) ([]float32, error) {
			serial++
			return []float32{0, 0, 10}, nil
		},
		wait: func(ctx context.Context) error {
			waits++
			if waits == 3 {
				cancel()
			}
			return ctx.Err()
		},
	}
	done := make(chan error, 1)
	go func() {
		_, err := inKernelDecodeV41LanesWithOps(ctx, lanes, ops)
		done <- err
	}()
	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("busy wait err=%v want context.Canceled", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("busy wait ignored cancellation")
	}
	if serial != 0 || waits != 3 || calls != 3 {
		t.Fatalf("calls/waits/serial=%d/%d/%d want 3/3/0", calls, waits, serial)
	}
}

// fak-test:runtime fast est=20ms lane=default
func TestInKernelV41BusyRetriesThenBatchSucceeds(t *testing.T) {
	lanes, _ := v41DriverLanes(2, 2)
	calls, waits, serial := 0, 0, 0
	ops := inKernelV41DecodeOps{
		batch: func(input []model.V41BatchLane) (model.V41BatchResult, error) {
			calls++
			if calls <= 5 {
				return v41DriverRefusal(input), model.ErrV41BatchBusy
			}
			out := model.V41BatchResult{Selected: true, Lanes: make([]model.V41BatchLaneResult, len(input))}
			for i, lane := range input {
				out.Lanes[i] = model.V41BatchLaneResult{ID: lane.ID, Committed: true, Logits: []float32{0, 0, 10}}
			}
			return out, nil
		},
		serial: func(*model.Session, int) ([]float32, error) {
			serial++
			return []float32{0, 0, 10}, nil
		},
		wait: func(context.Context) error { waits++; return nil },
	}
	done := make(chan error, 1)
	go func() {
		_, err := inKernelDecodeV41LanesWithOps(context.Background(), lanes, ops)
		done <- err
	}()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("busy retry failed: %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("busy retry did not terminate")
	}
	if serial != 0 || waits != 5 {
		t.Fatalf("waits/serial=%d/%d want 5/0", waits, serial)
	}
	for i, lane := range lanes {
		if lane.err != nil {
			t.Fatalf("lane %d: err=%v", i, lane.err)
		}
	}
}

// fak-test:runtime fast est=5ms lane=default
func TestV41CoalesceGapFromEnvDefaultsToZeroAndCaps(t *testing.T) {
	cases := map[string]time.Duration{
		"":    0,
		"0":   0,
		"-3":  0,
		"abc": 0,
		"2":   2 * time.Millisecond,
		"100": v41CoalesceGapCap,
	}
	for raw, want := range cases {
		t.Setenv("FAK_V41_COALESCE_GAP_MS", raw)
		if got := v41CoalesceGapFromEnv(); got != want {
			t.Fatalf("FAK_V41_COALESCE_GAP_MS=%q gap=%v want %v", raw, got, want)
		}
	}
}

// A cohort of one takes the serial driver: the model is never consulted for
// StepV41Batch (a nil model would panic if it were), and output equals serial.
// fak-test:runtime fast est=20ms lane=default
func TestInKernelV41SingleLaneMatchesSerialWithoutBatch(t *testing.T) {
	m := model.NewSynthetic(tinyCfg())
	prompt := synthIDs(m.Cfg.VocabSize, 3, 31)
	lane, sink := newDecodeLaneOver(m, prompt, 3, 42)
	ref, want := newDecodeLaneOver(m, prompt, 3, 42)
	lane.forwarded = make([]int, 0)
	t.Cleanup(lane.s.Close)
	t.Cleanup(ref.s.Close)
	inKernelDecodeSerial(context.Background(), ref)
	if _, err := inKernelDecodeV41SingleLane(context.Background(), []*decodeLane{lane}, nil); err != nil {
		t.Fatalf("single-lane driver failed: %v", err)
	}
	if lane.err != nil || !reflect.DeepEqual(sink.toks, want.toks) {
		t.Fatalf("c=1 output drifted from serial: got %v want %v err=%v", sink.toks, want.toks, lane.err)
	}
}
