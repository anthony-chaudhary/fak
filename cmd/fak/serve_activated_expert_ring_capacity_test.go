package main

import (
	"errors"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// fak#13743: a KNOWN device capacity report whose free bytes are exhausted (total>0, free==0)
// must stay known through the fit budget. Positive device demand is then refused as a typed
// FitTooBig with zero availability and no ring is admitted. Only an unknown report, or an explicit
// unknown override, may fail open.

// fak-test:runtime fast est=10ms lane=default
func TestServeHaloGPUActivatedExpertsRingPreservesCapacityKnowledge(t *testing.T) {
	const total = int64(1 << 20)
	deviceDemand := compute.MemoryPlan{{
		Class:  compute.MemoryWeights,
		Bytes:  1 << 16,
		Detail: "capacity-knowledge-probe",
		Scope:  compute.MemoryScopeDevice,
	}}

	t.Run("known_zero_refuses_positive_demand", func(t *testing.T) {
		be := serveCapBackend{total: total, free: 0, known: true}
		fit := serveDeviceFitBudget(be)
		if got := fit.avail(); got != 0 {
			t.Fatalf("known-exhausted avail=%d, want 0 (not FreeUnknown)", got)
		}
		_, err := refuseDevicePlanAgainstFit(be, deviceDemand, fit)
		var fe *compute.FitError
		if !errors.As(err, &fe) || fe.Verdict != compute.FitTooBig || fe.Avail != 0 {
			t.Fatalf("known-exhausted device refusal = %v, want typed FitTooBig with avail 0", err)
		}
		ws := serveStreamedSynthWeightSource(t)
		ring, ok, err := serveActivatedExpertRingPlacement(ws, be, true, serveRingFullPlanTooBig(), 0, fit)
		if ok || ring.RingBytes != 0 || ring.Plan != nil {
			t.Fatalf("known-exhausted device admitted a ring: ok=%v ring=%d plan=%v err=%v", ok, ring.RingBytes, ring.Plan, err)
		}
		if err == nil {
			t.Fatalf("known-exhausted device placement returned no refusal")
		}
	})

	t.Run("small_positive_free_refuses", func(t *testing.T) {
		be := serveCapBackend{total: total, free: 4096, known: true}
		fit := serveDeviceFitBudget(be)
		_, err := refuseDevicePlanAgainstFit(be, deviceDemand, fit)
		var fe *compute.FitError
		if !errors.As(err, &fe) || fe.Verdict != compute.FitTooBig {
			t.Fatalf("small positive free refusal = %v, want typed FitTooBig", err)
		}
	})

	t.Run("total_fallback_when_free_unprobeable", func(t *testing.T) {
		be := serveCapBackend{total: total, free: compute.FreeUnknown, known: true}
		fit := serveDeviceFitBudget(be)
		if got := fit.avail(); got <= 0 {
			t.Fatalf("free-unprobeable avail=%d, want the total ceiling", got)
		}
		if _, err := refuseDevicePlanAgainstFit(be, deviceDemand, fit); err != nil {
			t.Fatalf("free-unprobeable total fallback refused a fitting demand: %v", err)
		}
	})

	t.Run("unknown_capacity_fails_open", func(t *testing.T) {
		be := serveCapBackend{total: total, free: 0, known: false}
		fit := serveDeviceFitBudget(be)
		if got := fit.avail(); got != compute.FreeUnknown {
			t.Fatalf("unknown-capacity avail=%d, want FreeUnknown", got)
		}
		if _, err := refuseDevicePlanAgainstFit(be, deviceDemand, fit); err != nil {
			t.Fatalf("unknown capacity refused (must fail open): %v", err)
		}
	})

	t.Run("explicit_unknown_override_fails_open", func(t *testing.T) {
		be := serveCapBackend{total: total, free: 0, known: true}
		override := serveFitBudget{}
		if got := override.avail(); got != compute.FreeUnknown {
			t.Fatalf("explicit unknown override avail=%d, want FreeUnknown", got)
		}
		if _, err := refuseDevicePlanAgainstFit(be, deviceDemand, override); err != nil {
			t.Fatalf("explicit unknown override refused (must fail open): %v", err)
		}
	})
}
