package model

import (
	"os"
	"sync/atomic"
)

// parSpinEnvName is the knob that always wins over the backend-aware default.
const parSpinEnvName = "FAK_PAR_SPIN"

var parParkIdleOnDevice atomic.Bool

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
