package metalgemm

import "testing"

func TestB20NegativeResultActiveWithinRegimeAndKernel(t *testing.T) {
	reg := NewNegativeResultRegistry()
	err := reg.Record(NegativeResultRecord{
		ID:           "depth-closed-at-9-qmv-wide",
		Subject:      "spec-depth-12",
		KernelDigest: "kernel-qmv-wide-v1",
		Precondition: RegimePrecondition{
			Backend: "metal",
			Dtype:   "q2",
			MinM:    1,
			MaxM:    12,
		},
		Reason: "depth > 9 regresses inside qmv_wide (M<=12)",
	})
	if err != nil {
		t.Fatalf("Record failed: %v", err)
	}

	eval, err := reg.Evaluate("spec-depth-12", RegimePrecondition{
		Backend: "metal",
		Dtype:   "q2",
		MinM:    10,
		MaxM:    10,
	}, "kernel-qmv-wide-v1")
	if err != nil {
		t.Fatalf("Evaluate failed: %v", err)
	}
	if eval.Status != NegativeResultActive {
		t.Fatalf("got status %q, want %q", eval.Status, NegativeResultActive)
	}
	if eval.Record == nil || eval.Record.Expired {
		t.Fatalf("expected active non-expired record, got %+v", eval.Record)
	}
}

func TestB20NegativeResultOutOfRegimeDoesNotBlock(t *testing.T) {
	reg := NewNegativeResultRegistry()
	if err := reg.Record(NegativeResultRecord{
		ID:           "depth-closed-at-9-qmv-wide",
		Subject:      "spec-depth-13",
		KernelDigest: "kernel-qmv-wide-v1",
		Precondition: RegimePrecondition{
			Backend: "metal",
			Dtype:   "q2",
			MinM:    1,
			MaxM:    12,
		},
		Reason: "qmv_wide only covers M<=12",
	}); err != nil {
		t.Fatalf("Record failed: %v", err)
	}

	// M=13..16 is outside M<=12 precondition even on the same kernel digest.
	eval, err := reg.Evaluate("spec-depth-13", RegimePrecondition{
		Backend: "metal",
		Dtype:   "q2",
		MinM:    13,
		MaxM:    16,
	}, "kernel-qmv-wide-v1")
	if err != nil {
		t.Fatalf("Evaluate failed: %v", err)
	}
	if eval.Status != NegativeResultOutOfRegime {
		t.Fatalf("got status %q, want %q", eval.Status, NegativeResultOutOfRegime)
	}
}

func TestB20NegativeResultAutoExpiresOnKernelChange(t *testing.T) {
	reg := NewNegativeResultRegistry()
	if err := reg.Record(NegativeResultRecord{
		ID:           "depth-closed-at-9",
		Subject:      "spec-depth-15",
		KernelDigest: "kernel-qmv-wide-v1",
		Precondition: RegimePrecondition{
			Backend: "metal",
			Dtype:   "q2",
			MinM:    1,
			MaxM:    16,
		},
		Reason: "regressed before split-K NAX verify kernel",
	}); err != nil {
		t.Fatalf("Record failed: %v", err)
	}

	eval, err := reg.Evaluate("spec-depth-15", RegimePrecondition{
		Backend: "metal",
		Dtype:   "q2",
		MinM:    16,
		MaxM:    16,
	}, "kernel-splitk-nax-v2")
	if err != nil {
		t.Fatalf("Evaluate failed: %v", err)
	}
	if eval.Status != NegativeResultExpiredKernelChanged {
		t.Fatalf("got status %q, want %q", eval.Status, NegativeResultExpiredKernelChanged)
	}
	if eval.Record == nil || !eval.Record.Expired {
		t.Fatalf("expected auto-expired record, got %+v", eval.Record)
	}

	// Subsequent ExpireOnKernelChange should find 0 newly expired records for this digest.
	n, err := reg.ExpireOnKernelChange("kernel-splitk-nax-v2")
	if err != nil {
		t.Fatalf("ExpireOnKernelChange failed: %v", err)
	}
	if n != 0 {
		t.Fatalf("got %d newly expired records, want 0", n)
	}
}

func TestB20NegativeResultRejectsInvalidInputs(t *testing.T) {
	reg := NewNegativeResultRegistry()
	if err := reg.Record(NegativeResultRecord{Subject: "x", KernelDigest: "k"}); err == nil {
		t.Fatal("expected error for empty ID")
	}
	if err := reg.Record(NegativeResultRecord{
		ID:           "bad-bounds",
		Subject:      "x",
		KernelDigest: "k",
		Precondition: RegimePrecondition{MinM: 16, MaxM: 8},
	}); err == nil {
		t.Fatal("expected error for MinM > MaxM")
	}
	if _, err := reg.Evaluate("", RegimePrecondition{}, "k"); err == nil {
		t.Fatal("expected error for empty subject")
	}
}
