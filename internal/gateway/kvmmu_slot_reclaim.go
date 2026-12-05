package gateway

import (
	"os"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/lifecycle"
)

type SlotFreed struct {
	TraceID string `json:"trace_id"`
	Cause   string `json:"cause"`
	Rev     uint64 `json:"rev,omitempty"`
}

type KVResidencyReclaimer interface {
	ReclaimResidency(trace string) (freedPositions int)
}

func (s *Server) SetKVResidencyReclaimer(r KVResidencyReclaimer) {
	if s == nil {
		return
	}
	s.kvReclaimMu.Lock()
	s.kvReclaimer = r
	s.kvReclaimMu.Unlock()
}

func (s *Server) ReclaimKVOnSlotFreed(ev SlotFreed) (freed int, fired bool) {
	if s == nil {
		return 0, false
	}
	if !inkernelKVMMUEnabled() {
		return 0, false
	}
	// Only drain/stop free KV; a HOLD (paused/budget-exhausted) keeps the warm residency.
	if !terminalSlotCause(ev.Cause) {
		return 0, false
	}
	s.kvReclaimMu.RLock()
	r := s.kvReclaimer
	s.kvReclaimMu.RUnlock()
	if r == nil {
		return 0, false
	}
	freed = r.ReclaimResidency(ev.TraceID)
	s.logf("gateway: KV residency reclaimed on slot-freed trace=%s cause=%s rev=%d freed=%dpos",
		ev.TraceID, ev.Cause, ev.Rev, freed)
	return freed, true
}

func terminalSlotCause(cause string) bool {
	return cause == lifecycle.TokenDraining || cause == lifecycle.TokenStopped
}

func inkernelKVMMUEnabled() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("FAK_INKERNEL_KVMMU"))) {
	case "on", "1", "true", "yes":
		return true
	}
	return false
}
