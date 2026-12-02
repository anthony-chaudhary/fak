package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41ProjectorFake implements the two optional head capabilities. Its embedded
// nil Backend makes every other method unreachable, so a test that reaches one
// fails loudly instead of silently passing.
type v41ProjectorFake struct {
	compute.Backend
	available bool
	calls     int
}

func (b *v41ProjectorFake) V41SharedHeadAvailable(dt compute.Dtype, out, in, rows int) bool {
	return b.available
}

func (b *v41ProjectorFake) V41SharedHeadMatMul(w, X compute.Tensor, P int) compute.Tensor {
	b.calls++
	return compute.Tensor{}
}

// v41AvailabilityOnlyFake models a backend with the probe but no row projector
// (the Vulkan shape): it must keep the ordinary BatchedMatMul route.
type v41AvailabilityOnlyFake struct {
	compute.Backend
}

func (v41AvailabilityOnlyFake) V41SharedHeadAvailable(compute.Dtype, int, int, int) bool {
	return true
}

// fak-test:runtime fast est=10ms lane=default
func TestV41SharedHeadProjectorGate(t *testing.T) {
	const out, in = 129280, 5120
	t.Run("probe true selects the row projector", func(t *testing.T) {
		b := &v41ProjectorFake{available: true}
		if p := v41SharedHeadProjectorFor(b, compute.Q6_K, out, in, 3); p == nil {
			t.Fatal("expected projector when probe admits the shape")
		}
	})
	t.Run("probe false keeps the ordinary route", func(t *testing.T) {
		b := &v41ProjectorFake{available: false}
		if p := v41SharedHeadProjectorFor(b, compute.Q6_K, out, in, 3); p != nil {
			t.Fatal("projector selected although the probe declined")
		}
	})
	t.Run("probe without a projector keeps the ordinary route", func(t *testing.T) {
		if p := v41SharedHeadProjectorFor(v41AvailabilityOnlyFake{}, compute.Q6_K, out, in, 3); p != nil {
			t.Fatal("projector selected without a V41SharedHeadMatMul implementation")
		}
	})
	t.Run("projector without a probe keeps the ordinary route", func(t *testing.T) {
		var b struct{ compute.Backend }
		if p := v41SharedHeadProjectorFor(&b, compute.Q6_K, out, in, 2); p != nil {
			t.Fatal("projector selected for a backend with no probe or projector")
		}
	})
}
