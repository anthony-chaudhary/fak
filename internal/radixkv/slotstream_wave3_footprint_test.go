package radixkv

import (
	"errors"
	"testing"
)

func TestSlotstreamWave3FootprintTruth(t *testing.T) {
	if _, _, err := ValidateFootprintSample(ProcessFootprintSample{FieldCount: 10}); !errors.Is(err, ErrFootprintInvalidCount) {
		t.Fatalf("expected ErrFootprintInvalidCount, got %v", err)
	}
	cur, peak, err := ValidateFootprintSample(ProcessFootprintSample{
		FieldCount:         MinFootprintFieldCount,
		PhysFootprintBytes: 24 << 30,
		LedgerPeakBytes:    25 << 30,
		ResidentSizeBytes:  8 << 30, // RSS under-reports freed GPU buffers
	})
	if err != nil || cur != 24<<30 || peak != 25<<30 {
		t.Fatalf("got (%d, %d, %v), want (24GiB, 25GiB, nil)", cur, peak, err)
	}
}
