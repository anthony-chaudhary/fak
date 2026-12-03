package model

import (
	"fmt"
	"os"
	"strconv"
	"strings"
	"sync"
)

const (
	// EnvHalogenAdmissionReserve configures the number of slots reserved for interactive requests.
	EnvHalogenAdmissionReserve = "HALOGEN_ADMISSION_RESERVE"

	// HeaderHalogenPriority is the HTTP header carrying request priority.
	HeaderHalogenPriority = "X-Halogen-Priority"
)

// AdmissionPriority classifies whether a request can use reserved interactive slots.
type AdmissionPriority int

const (
	PriorityBatch AdmissionPriority = iota
	PriorityInteractive
)

// ParseHalogenPriority maps an X-Halogen-Priority header value to AdmissionPriority.
func ParseHalogenPriority(raw string) AdmissionPriority {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "interactive", "high", "realtime":
		return PriorityInteractive
	default:
		return PriorityBatch
	}
}

// ParseAdmissionReserve reads HALOGEN_ADMISSION_RESERVE via lookupEnv.
func ParseAdmissionReserve(lookupEnv func(string) (string, bool)) (int, error) {
	if lookupEnv == nil {
		return 0, nil
	}
	raw, ok := lookupEnv(EnvHalogenAdmissionReserve)
	if !ok || strings.TrimSpace(raw) == "" {
		return 0, nil
	}
	v, err := strconv.Atoi(strings.TrimSpace(raw))
	if err != nil || v < 0 {
		return 0, fmt.Errorf("invalid %s=%q", EnvHalogenAdmissionReserve, raw)
	}
	return v, nil
}

// AdmissionReserveFromEnv reads HALOGEN_ADMISSION_RESERVE from process environment variables.
func AdmissionReserveFromEnv() (int, error) {
	return ParseAdmissionReserve(os.LookupEnv)
}

// AdmissionStats captures a snapshot of gate capacity and slot availability.
type AdmissionStats struct {
	TotalSlots              int
	ReservedInteractive     int
	InFlight                int
	AvailableForInteractive int
	AvailableForBatch       int
}

// AdmissionGate enforces interactive-first slot reservation.
type AdmissionGate struct {
	mu                  sync.Mutex
	totalSlots          int
	reservedInteractive int
	inFlight            int
}

// NewAdmissionGate constructs a gate with totalSlots capacity and reservedInteractive slots
// held back from non-interactive requests.
func NewAdmissionGate(totalSlots, reservedInteractive int) *AdmissionGate {
	if totalSlots < 0 {
		totalSlots = 0
	}
	if reservedInteractive < 0 {
		reservedInteractive = 0
	}
	if reservedInteractive > totalSlots {
		reservedInteractive = totalSlots
	}
	return &AdmissionGate{
		totalSlots:          totalSlots,
		reservedInteractive: reservedInteractive,
	}
}

// TryAcquire attempts to reserve one execution slot for the given priority.
func (g *AdmissionGate) TryAcquire(priority AdmissionPriority) bool {
	g.mu.Lock()
	defer g.mu.Unlock()

	if g.inFlight >= g.totalSlots {
		return false
	}
	if priority != PriorityInteractive {
		remainingAfter := g.totalSlots - (g.inFlight + 1)
		if remainingAfter < g.reservedInteractive {
			return false
		}
	}
	g.inFlight++
	return true
}

// Release frees one execution slot.
func (g *AdmissionGate) Release() {
	g.mu.Lock()
	defer g.mu.Unlock()

	if g.inFlight > 0 {
		g.inFlight--
	}
}

// Stats returns a point-in-time snapshot of slot usage and availability.
func (g *AdmissionGate) Stats() AdmissionStats {
	g.mu.Lock()
	defer g.mu.Unlock()

	free := g.totalSlots - g.inFlight
	if free < 0 {
		free = 0
	}
	batchFree := free - g.reservedInteractive
	if batchFree < 0 {
		batchFree = 0
	}
	return AdmissionStats{
		TotalSlots:              g.totalSlots,
		ReservedInteractive:     g.reservedInteractive,
		InFlight:                g.inFlight,
		AvailableForInteractive: free,
		AvailableForBatch:       batchFree,
	}
}
