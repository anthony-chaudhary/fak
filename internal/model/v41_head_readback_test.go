package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func TestV41HeadReadbackCountsHostFallback(t *testing.T) {
	m := v41ReducedModel(t)
	if !m.Cfg.IsDeepSeekV41() {
		t.Fatal("fixture is not a V4.1 model")
	}
	be := deviceCapsBackend{compute.Pick("cpu-ref")}
	if !be.Caps().DeviceMemory {
		t.Fatal("deviceCapsBackend did not force DeviceMemory")
	}

	_ = hostFallbackCount(t, hostFallbackV41HeadReadback)

	devStep := &Session{M: m, Backend: be, halW: map[string]compute.Tensor{}}
	before := hostFallbackCount(t, hostFallbackV41HeadReadback)
	devLogits := devStep.Step(1)
	if devLogits == nil {
		t.Fatal("device V4.1 Step returned nil logits")
	}
	if got := hostFallbackCount(t, hostFallbackV41HeadReadback) - before; got != 1 {
		t.Fatalf("device V4.1 Step v41_head_readback +%d, want +1", got)
	}

	devGreedy := &Session{M: m, Backend: be, halW: map[string]compute.Tensor{}}
	before = hostFallbackCount(t, hostFallbackV41HeadReadback)
	next, greedyLogits := devGreedy.StepGreedy(1)
	if next != 0 {
		t.Fatalf("device V4.1 StepGreedy next=%d, want 0 with host logits", next)
	}
	if greedyLogits == nil {
		t.Fatal("device V4.1 StepGreedy returned nil logits")
	}
	if got := hostFallbackCount(t, hostFallbackV41HeadReadback) - before; got != 1 {
		t.Fatalf("device V4.1 StepGreedy v41_head_readback +%d, want +1", got)
	}

	hostStep := &Session{M: m}
	before = hostFallbackCount(t, hostFallbackV41HeadReadback)
	hostLogits := hostStep.Step(1)
	if hostLogits == nil {
		t.Fatal("host V4.1 Step returned nil logits")
	}
	if got := hostFallbackCount(t, hostFallbackV41HeadReadback) - before; got != 0 {
		t.Fatalf("host V4.1 Step v41_head_readback +%d, want +0 (DeviceMemory guard dropped?)", got)
	}

	assertSameF32(t, "v41 device vs host Step logits", devLogits, hostLogits)
}
