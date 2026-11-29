package radixkv

import (
	"errors"
	"testing"
)

func TestSlotstreamWave3GDNRollback(t *testing.T) {
	tape := NewGDNStateTape(3)
	tape.RecordStep([]float32{1, 2, 3})
	tape.RecordStep([]float32{4, 5, 6})
	tape.RecordStep([]float32{7, 8, 9})

	// Accept first 2 steps, reject 3rd.
	restored, err := tape.RollbackToAccepted(2)
	if err != nil {
		t.Fatalf("RollbackToAccepted(2) err=%v", err)
	}
	if len(restored) != 3 || restored[0] != 4 || restored[1] != 5 || restored[2] != 6 {
		t.Fatalf("restored=%v, want [4 5 6]", restored)
	}
	if _, err := tape.RollbackToAccepted(3); !errors.Is(err, ErrGDNVerifyStepNotRecorded) {
		t.Fatalf("expected truncated step 3 to fail with ErrGDNVerifyStepNotRecorded, got %v", err)
	}
}
