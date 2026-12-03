package model

import "testing"

func TestSecondEOTStopTracker(t *testing.T) {
	const eotA = 151645
	const eotB = 151643
	tr := NewSecondEOTStopTracker(eotA, eotB)

	if got := tr.Observe(42); got != EOTActionContinue {
		t.Fatalf("non-EOT token got %v, want EOTActionContinue", got)
	}
	if got := tr.Observe(eotA); got != EOTActionFirstEOTAllowed {
		t.Fatalf("first EOT got %v, want EOTActionFirstEOTAllowed", got)
	}
	if tr.Stopped() {
		t.Fatalf("Stopped() = true after first EOT, want false")
	}
	if got := tr.Observe(99); got != EOTActionContinue {
		t.Fatalf("token after first EOT got %v, want EOTActionContinue", got)
	}
	if got := tr.Observe(eotB); got != EOTActionHardStop {
		t.Fatalf("second EOT got %v, want EOTActionHardStop", got)
	}
	if !tr.Stopped() || tr.SeenCount() != 2 {
		t.Fatalf("after second EOT: stopped=%v seen=%d, want true, 2", tr.Stopped(), tr.SeenCount())
	}
	if got := tr.Observe(100); got != EOTActionHardStop {
		t.Fatalf("token after hard stop got %v, want EOTActionHardStop", got)
	}

	tr.Reset()
	if tr.Stopped() || tr.SeenCount() != 0 {
		t.Fatalf("Reset() did not clear state")
	}
	if got := tr.Observe(eotA); got != EOTActionFirstEOTAllowed {
		t.Fatalf("after Reset() first EOT got %v, want EOTActionFirstEOTAllowed", got)
	}
}
