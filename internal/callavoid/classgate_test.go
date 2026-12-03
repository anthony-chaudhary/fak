package callavoid

import (
	"reflect"
	"testing"
)

func TestClassGateAdmissionsAndRedirectFanout(t *testing.T) {
	stable := GateClass(ClassMemoInput{
		Class:        "Read",
		Accesses:     10,
		ValidateCost: 0.02,
		MutationRate: 0.02,
		CaptureCost:  0.02,
	})
	if !stable.Admit {
		t.Fatalf("expected Read to be admitted: %+v", stable)
	}

	volatile := GateClass(ClassMemoInput{
		Class:        "Bash",
		Accesses:     50,
		ValidateCost: 0.02,
		MutationRate: 0.99,
		CaptureCost:  0.02,
	})
	if volatile.Admit {
		t.Fatalf("expected Bash to be declined: %+v", volatile)
	}

	admitted := AdmittedClasses([]ClassMemoInput{
		{Class: "Read", Accesses: 10, ValidateCost: 0.02, MutationRate: 0.02, CaptureCost: 0.02},
		{Class: "Bash", Accesses: 50, ValidateCost: 0.02, MutationRate: 0.99, CaptureCost: 0.02},
	})
	if !reflect.DeepEqual(admitted, []string{"Read"}) {
		t.Fatalf("AdmittedClasses=%v, want [Read]", admitted)
	}

	within := GateRedirectFanout("Read", DefaultMaxRedirectFanout, 0)
	if within.Block || within.SavedRoundTrips != 0 || within.MaxFanout != DefaultMaxRedirectFanout {
		t.Fatalf("at boundary should allow: %+v", within)
	}

	over := GateRedirectFanout("Read", DefaultMaxRedirectFanout+1, 0)
	if !over.Block || over.SavedRoundTrips < 1 || over.MaxFanout != DefaultMaxRedirectFanout {
		t.Fatalf("beyond DefaultMaxRedirectFanout should block and save >=1 round-trip: %+v", over)
	}
}

func TestClassGatePreExecutionLimiterBlocksBeyondLimit(t *testing.T) {
	gate := NewClassRedirectLimiter(0)
	for i := 1; i <= DefaultMaxRedirectFanout; i++ {
		d := gate.CheckAndRecord("Read", `{"file_path":"a.go"}`)
		if d.Block {
			t.Fatalf("call %d/%d blocked prematurely: %+v", i, DefaultMaxRedirectFanout, d)
		}
	}
	blocked := gate.CheckAndRecord("Read", `{"file_path":"a.go"}`)
	if !blocked.Block || blocked.SavedRoundTrips < 1 {
		t.Fatalf("call %d should block futile fan-out and save >=1 round-trip: %+v", DefaultMaxRedirectFanout+1, blocked)
	}
	// Distinct key remains unblocked.
	other := gate.CheckAndRecord("Read", `{"file_path":"b.go"}`)
	if other.Block {
		t.Fatalf("distinct key should not be blocked: %+v", other)
	}
}
