package model

import (
	"strings"
	"testing"
)

func TestEPDecodeCoordinatedTracksTheInstalledCoordinator(t *testing.T) {
	var nilModel *Model
	if nilModel.EPDecodeCoordinated() {
		t.Fatalf("nil model reports a coordinated decode — the accessor must be nil-safe, or every planner built before a model loads would drop prefix reuse")
	}

	m := NewSynthetic(llamaArchConfig())
	if m.EPDecodeCoordinated() {
		t.Fatalf("a freshly built model reports a coordinated decode; every ordinary serve installs no coordinator and must keep prefix reuse")
	}

	m.SetEPDecodeCoordinator(&EPDecodeCoordinator{})
	if !m.EPDecodeCoordinated() {
		t.Fatalf("model with a coordinator installed reports EPDecodeCoordinated()=false — the decode driver would then resume a coordinated session from a restored prefix and desync every follower (#5553)")
	}

	m.SetEPDecodeCoordinator(nil)
	if m.EPDecodeCoordinated() {
		t.Fatalf("clearing the coordinator left EPDecodeCoordinated()=true; the flag must track the field, not latch")
	}
}

func TestEPFollowerRefusesAReusedPrefixAnnouncement(t *testing.T) {
	m := NewSynthetic(llamaArchConfig())
	mirror := m.NewSession() // a fresh follower mirror: nothing prefilled, so epSeqLen()==0

	err := epCheckMirror(&DistComm{rank: 1}, mirror, epOpPrefill, 7)
	if err == nil {
		t.Fatalf("follower accepted a PREFILL at pos 7 against a mirror at pos 0 — a reused prefix would then reduce hidden states computed from different contexts, which is the one failure this protocol must never take silently (#5553)")
	}
	if !strings.Contains(err.Error(), "mirror desync") {
		t.Fatalf("refusal = %q, want the mirror-desync refusal so an operator can tell this apart from a transport error", err)
	}

	mirror.Prefill([]int{1, 2, 3, 4, 5, 6, 7})
	if err := epCheckMirror(&DistComm{rank: 1}, mirror, epOpStep, 7); err != nil {
		t.Fatalf("follower refused an IN-SYNC announcement at pos 7: %v", err)
	}
}
