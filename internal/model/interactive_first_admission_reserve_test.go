package model

import "testing"

func TestParseAdmissionPriority(t *testing.T) {
	cases := []struct {
		in   string
		want AdmissionPriority
	}{
		{"interactive", PriorityInteractive},
		{" Interactive ", PriorityInteractive},
		{"high", PriorityInteractive},
		{"realtime", PriorityInteractive},
		{"batch", PriorityBatch},
		{"low", PriorityBatch},
		{"", PriorityBatch},
	}
	for _, tc := range cases {
		if got := ParseAdmissionPriority(tc.in); got != tc.want {
			t.Fatalf("ParseAdmissionPriority(%q) = %v, want %v", tc.in, got, tc.want)
		}
	}
}

func TestParseAdmissionReserve(t *testing.T) {
	if got, err := ParseAdmissionReserve(func(string) (string, bool) { return "", false }); err != nil || got != 0 {
		t.Fatalf("unset got (%d, %v), want (0, nil)", got, err)
	}
	if got, err := ParseAdmissionReserve(func(string) (string, bool) { return "3", true }); err != nil || got != 3 {
		t.Fatalf("valid got (%d, %v), want (3, nil)", got, err)
	}
	if _, err := ParseAdmissionReserve(func(string) (string, bool) { return "-2", true }); err == nil {
		t.Fatal("expected error for negative reserve")
	}
}

func TestAdmissionGateInteractiveFirst(t *testing.T) {
	gate := NewAdmissionGate(4, 2)

	// Batch can take up to 2 slots (leaving 2 reserved for interactive).
	if !gate.TryAcquire(PriorityBatch) {
		t.Fatal("batch 1 should succeed")
	}
	if !gate.TryAcquire(PriorityBatch) {
		t.Fatal("batch 2 should succeed")
	}
	if gate.TryAcquire(PriorityBatch) {
		t.Fatal("batch 3 should be rejected to preserve interactive reserve")
	}

	stats := gate.Stats()
	if stats.AvailableForBatch != 0 || stats.AvailableForInteractive != 2 {
		t.Fatalf("unexpected stats: %+v", stats)
	}

	// Interactive can still take the remaining 2 slots.
	if !gate.TryAcquire(PriorityInteractive) {
		t.Fatal("interactive 1 should succeed")
	}
	if !gate.TryAcquire(PriorityInteractive) {
		t.Fatal("interactive 2 should succeed")
	}
	if gate.TryAcquire(PriorityInteractive) {
		t.Fatal("interactive 3 should fail when all slots full")
	}

	gate.Release()
	if !gate.TryAcquire(PriorityInteractive) {
		t.Fatal("interactive should succeed after release")
	}
	if gate.TryAcquire(PriorityBatch) {
		t.Fatal("batch should remain blocked when only reserved capacity is free")
	}
}
