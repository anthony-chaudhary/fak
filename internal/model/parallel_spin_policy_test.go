package model

import (
	"sync"
	"testing"
)

// resetParkIdleOnDevice restores the process-wide park default so tests stay order-independent.
func resetParkIdleOnDevice(t *testing.T) {
	t.Helper()
	parParkIdleOnDevice.Store(false)
	t.Cleanup(func() { parParkIdleOnDevice.Store(false) })
}

func TestParkIdleWorkersExplicitEnvWins(t *testing.T) {
	resetParkIdleOnDevice(t)
	for _, v := range []string{"0", "1048576", "garbage"} {
		t.Run(v, func(t *testing.T) {
			t.Setenv(parSpinEnvName, v)
			if ParkIdleWorkersForDevice("cuda") {
				t.Fatalf("FAK_PAR_SPIN=%q explicit: device park default must not apply", v)
			}
			if parParkIdleOnDevice.Load() {
				t.Fatalf("FAK_PAR_SPIN=%q explicit: park flag must stay false", v)
			}
		})
	}
}

func TestParkIdleWorkersCPUDefaultUnchanged(t *testing.T) {
	resetParkIdleOnDevice(t)
	t.Setenv(parSpinEnvName, "")
	budget := parSpinBudget
	for _, backend := range []string{"cpu", "", "metal", "vulkan", "Cuda"} {
		if ParkIdleWorkersForDevice(backend) {
			t.Fatalf("backend %q: device park default must not apply", backend)
		}
	}
	if parParkIdleOnDevice.Load() {
		t.Fatal("non-cuda backends must leave the park flag false")
	}
	if parSpinBudget != budget {
		t.Fatalf("parSpinBudget changed on CPU path: %d -> %d", budget, parSpinBudget)
	}
}

func TestParkIdleWorkersCUDAAppliesWhenEnvUnset(t *testing.T) {
	resetParkIdleOnDevice(t)
	t.Setenv(parSpinEnvName, "")
	if !ParkIdleWorkersForDevice("cuda") {
		t.Fatal("cuda with FAK_PAR_SPIN unset must apply the park default")
	}
	if !parParkIdleOnDevice.Load() {
		t.Fatal("park flag not set after cuda default applied")
	}
}

// TestParkIdleWorkersRaceFreeWithPool toggles the park default while pool workers spin and
// dispatch. Run under -race: any non-atomic access to the flag is reported.
func TestParkIdleWorkersRaceFreeWithPool(t *testing.T) {
	resetParkIdleOnDevice(t)
	t.Setenv(parSpinEnvName, "")
	const width = 4
	var wg sync.WaitGroup
	stop := make(chan struct{})
	wg.Add(1)
	go func() {
		defer wg.Done()
		for {
			select {
			case <-stop:
				return
			default:
			}
			ParkIdleWorkersForDevice("cuda")
			parParkIdleOnDevice.Store(false)
		}
	}()
	for i := 0; i < 50; i++ {
		parFor(64, width, func(lo, hi int) {})
	}
	close(stop)
	wg.Wait()
}
