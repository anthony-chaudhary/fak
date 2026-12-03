//go:build cuda && cgo

package agent

import (
	"os"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// fak-test:runtime slow est=10s lane=default
func TestInKernelCUDAConcurrentForward(t *testing.T) {
	be, ok := compute.Lookup("cuda")
	if !ok || be == nil || be.Name() != "cuda" {
		if os.Getenv("FAK_CONCURRENCY_PROFILE_OUT") != "" {
			t.Fatal("CUDA concurrency receipt requested, but exact cuda backend is not registered")
		}
		t.Skip("exact cuda backend not registered; set FAK_CONCURRENCY_PROFILE_OUT to require a CUDA receipt")
	}
	if !be.Caps().DeviceMemory || be.Tier() == "" || be.Class() != compute.Approx {
		t.Fatalf("cuda backend lacks device identity: device_memory=%t tier=%q class=%s", be.Caps().DeviceMemory, be.Tier(), be.Class())
	}

	for _, tc := range []struct {
		name              string
		sessions          string
		wantMechanism     ConcurrencyMechanism
		wantMaxConcurrent int
	}{
		{
			name:              "unset",
			sessions:          "",
			wantMechanism:     MechanismDeviceMutex,
			wantMaxConcurrent: 1,
		},
		{
			name:              "one",
			sessions:          "1",
			wantMechanism:     MechanismDeviceMutex,
			wantMaxConcurrent: 1,
		},
		{
			name:              "two",
			sessions:          "2",
			wantMechanism:     MechanismSingleQueueNoBatch,
			wantMaxConcurrent: 2,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("FAK_CUDA_SESSIONS", tc.sessions)
			prof := runInKernelConcurrencyProfile(t, be)
			if tc.wantMechanism == MechanismDeviceMutex {
				assertInKernelDeviceMutexProfile(t, prof)
				assertInKernelConcurrencyProfileSaved(t, prof)
				if tc.sessions == "" {
					if out := os.Getenv("FAK_CONCURRENCY_PROFILE_OUT"); out != "" {
						if err := prof.Save(out); err != nil {
							t.Fatalf("save CUDA concurrency profile: %v", err)
						}
					}
				}
			} else {
				if prof.Mechanism != tc.wantMechanism {
					t.Fatalf("mechanism = %q, want %q (witness: %s)", prof.Mechanism, tc.wantMechanism, prof.Witness)
				}
				if prof.MaxConcurrent != tc.wantMaxConcurrent {
					t.Fatalf("max_concurrent_forward = %d, want %d", prof.MaxConcurrent, tc.wantMaxConcurrent)
				}
			}
			t.Logf("CUDA (%s): backend=%s tier=%s mechanism=%s max_concurrent_forward=%d", tc.name, prof.Backend, prof.BackendTier, prof.Mechanism, prof.MaxConcurrent)
		})
	}
}
