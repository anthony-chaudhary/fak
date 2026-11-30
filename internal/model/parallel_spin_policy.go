package model

import (
	"os"
	"sync/atomic"
)

// parSpinEnvName is the knob that always wins over the backend-aware default.
const parSpinEnvName = "FAK_PAR_SPIN"

// parParkIdleOnDevice is set by ParkIdleWorkersForDevice when a discrete device backend
// owns the decode thread. Idle pool workers then park on their first idle iteration instead of
// spinning parSpinBudget times. A device decode goroutine spends most of a token inside long cgo
// calls, so 47 CPU-bound spinners only contend with it for Ps. It is atomic because workers
// read it on every idle spin while the serve startup path may write it concurrently.
var parParkIdleOnDevice atomic.Bool

// ParkIdleWorkersForDevice makes idle matmul pool workers park immediately on device backends.
// It applies only when backend is "cuda" and FAK_PAR_SPIN is unset or empty; an explicit
// FAK_PAR_SPIN always keeps its value. CPU and every other backend keep the parSpinBudget
// default, which the M3 Pro CPU decode sweep tuned. It returns whether the park default was
// applied. The write is race-free: running workers observe it on their next idle spin.
func ParkIdleWorkersForDevice(backend string) bool {
	if backend != "cuda" {
		return false
	}
	if os.Getenv(parSpinEnvName) != "" {
		return false
	}
	parParkIdleOnDevice.Store(true)
	return true
}
