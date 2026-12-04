package modelengine

import (
	"context"
	"errors"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model"
)

type pdWeightCloseFunc func() error

func (f pdWeightCloseFunc) Close() error { return f() }

// fak-test:runtime fast est=50ms lane=default
func TestHotPathPDCancelAtPrefillRetirement(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	m := model.NewSynthetic(SyntheticConfig())
	m.SetWeightCloser(pdWeightCloseFunc(func() error {
		cancel()
		return nil
	}))
	c := NewNativePDClusterWithResidency(m, 1, nil, WithNativePDSessionHook(func(*model.Session) {
		var active *model.WeightSessionsActiveError
		if err := m.CloseWeights(); !errors.As(err, &active) || active.Count != 1 {
			t.Fatalf("weight retirement did not wait for the prefill session: %v", err)
		}
	}))
	defer c.Close()
	frame, logits, err := c.PrefillForWire(ctx, pdWireTestRequest([]int{3, 7, 11}))
	if !errors.Is(err, context.Canceled) || frame != nil || logits != nil || c.PrefillWorker().Stats().PrefillRequests != 0 {
		t.Fatalf("cancelled handoff returned %d frame bytes, %d logits, err=%v, stats=%+v", len(frame), len(logits), err, c.PrefillWorker().Stats())
	}
}

// fak-test:runtime fast est=200ms lane=default
func TestHotPathPDPrefillCancellation(t *testing.T) {
	for _, route := range []string{"wire", "local"} {
		for _, when := range []string{"before_admission", "after_allocation"} {
			t.Run(route+"/"+when, func(t *testing.T) {
				ctx, cancel := context.WithCancel(context.Background())
				defer cancel()
				m := model.NewSynthetic(SyntheticConfig())
				allocated := 0
				c := NewNativePDClusterWithResidency(m, 1, nil, WithNativePDSessionHook(func(*model.Session) {
					allocated++
					cancel()
				}))
				defer c.Close()
				if when == "before_admission" {
					cancel()
				}
				req := pdWireTestRequest([]int{3, 7, 11})
				var err error
				if route == "wire" {
					var frame []byte
					var logits []float32
					frame, logits, err = c.PrefillForWire(ctx, req)
					if frame != nil || logits != nil {
						t.Error("published cancelled prefill")
					}
				} else {
					var admission NativePDAdmission
					admission, err = c.Admit(ctx, req)
					if admission.Request != nil {
						t.Error("published cancelled request")
					}
				}
				if !errors.Is(err, context.Canceled) {
					t.Errorf("error = %v, want context.Canceled", err)
				}
				want := 1
				if when == "before_admission" {
					want = 0
				}
				if allocated != want || c.PrefillWorker().Stats().PrefillRequests != 0 {
					t.Errorf("sessions=%d prefill=%+v, want %d sessions and no transfer", allocated, c.PrefillWorker().Stats(), want)
				}
				if err := m.CloseWeights(); err != nil {
					t.Errorf("session retained after cancellation: %v", err)
				}
			})
		}
	}
}
