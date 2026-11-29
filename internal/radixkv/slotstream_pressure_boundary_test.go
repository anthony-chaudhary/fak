package radixkv

import "testing"

func TestSlotstreamPressureBoundaryGate(t *testing.T) {
	var gate PressureBoundaryGate
	if !gate.TryBeginGeneration() {
		t.Fatal("expected initial TryBeginGeneration to succeed")
	}
	// Concurrent second generation is rejected immediately without blocking.
	if gate.TryBeginGeneration() {
		t.Fatal("expected concurrent TryBeginGeneration to fail")
	}
	// Posting a pressure ticket never blocks on active generation.
	if inFlight := gate.PostPressureTicket(PressureWarning); !inFlight {
		t.Fatal("expected inFlight=true while generating")
	}
	// Pass boundary observes and consumes the ticket.
	lvl, yield := gate.CheckBoundary()
	if !yield || lvl != PressureWarning {
		t.Fatalf("CheckBoundary=(%v, %v), want (PressureWarning, true)", lvl, yield)
	}
	gate.EndGeneration()
	if !gate.TryBeginGeneration() {
		t.Fatal("expected TryBeginGeneration to succeed after ticket consumed and generation ended")
	}
	gate.EndGeneration()
}
