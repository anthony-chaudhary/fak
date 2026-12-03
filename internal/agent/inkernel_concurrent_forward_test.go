package agent

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type concurrentStreamTestBackend struct {
	compute.Backend
	concurrentCaps bool
}

func (b *concurrentStreamTestBackend) Caps() compute.Caps {
	caps := b.Backend.Caps()
	caps.ConcurrentStreams = b.concurrentCaps
	return caps
}

func (b *concurrentStreamTestBackend) NewStream() (compute.Backend, func(), error) {
	return b.Backend, func() {}, nil
}

// TestInKernelDevMuPinsOneSlotWithoutConcurrentStreamsBit pins that devMu
// stays single-slot (device-mutex, max_concurrent_forward == 1) even when
// FAK_CUDA_SESSIONS > 1 if the backend does not set Caps().ConcurrentStreams (#13986).
// fak-test:runtime fast est=1s lane=default
func TestInKernelDevMuPinsOneSlotWithoutConcurrentStreamsBit(t *testing.T) {
	base, ok := compute.Lookup("cpu-ref")
	if !ok {
		t.Fatal("cpu-ref backend not registered")
	}
	t.Setenv("FAK_CUDA_SESSIONS", "2")
	be := &overlapBackend{Backend: base}
	prof := runInKernelConcurrencyProfile(t, be)
	if got := be.overlaps.Load(); got != 0 {
		t.Fatalf("device ops overlapped %d times without Caps().ConcurrentStreams", got)
	}
	assertInKernelDeviceMutexProfile(t, prof)
}

// TestInKernelConcurrentStreamProviderAdmitsNSlots verifies that a backend
// setting Caps().ConcurrentStreams and implementing ConcurrentStreamProvider
// admits FAK_CUDA_SESSIONS concurrent forwards and records single-queue-no-batch (#13986).
// fak-test:runtime fast est=1s lane=default
func TestInKernelConcurrentStreamProviderAdmitsNSlots(t *testing.T) {
	base, ok := compute.Lookup("cpu-ref")
	if !ok {
		t.Fatal("cpu-ref backend not registered")
	}
	t.Setenv("FAK_CUDA_SESSIONS", "2")
	be := &concurrentStreamTestBackend{Backend: base, concurrentCaps: true}
	prof := runInKernelConcurrencyProfile(t, be)
	if prof.Mechanism != MechanismSingleQueueNoBatch {
		t.Fatalf("mechanism = %q, want %q", prof.Mechanism, MechanismSingleQueueNoBatch)
	}
	if prof.MaxConcurrent != 2 {
		t.Fatalf("max_concurrent_forward = %d, want 2", prof.MaxConcurrent)
	}
}
