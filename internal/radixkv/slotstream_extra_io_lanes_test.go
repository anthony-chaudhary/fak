package radixkv

import "testing"

func TestSlotstreamExtraDualQDIOLanes(t *testing.T) {
	lanes := NewDualQDIOLanes(0, 0)

	// Saturate QD12 sweep lane.
	for i := 0; i < DefaultSweepLaneQD; i++ {
		if !lanes.TryAcquire(IOLaneSweep) {
			t.Fatalf("sweep acquire %d failed", i)
		}
	}
	if lanes.TryAcquire(IOLaneSweep) {
		t.Fatal("expected 13th sweep acquire to be rejected at QD12")
	}

	// QD32 pool lane remains completely available while sweep is saturated.
	for i := 0; i < DefaultPoolLaneQD; i++ {
		if !lanes.TryAcquire(IOLanePool) {
			t.Fatalf("pool acquire %d failed while sweep saturated", i)
		}
	}
	if lanes.TryAcquire(IOLanePool) {
		t.Fatal("expected 33rd pool acquire to be rejected at QD32")
	}

	p, s := lanes.Active()
	if p != DefaultPoolLaneQD || s != DefaultSweepLaneQD {
		t.Fatalf("Active=(%d, %d), want (%d, %d)", p, s, DefaultPoolLaneQD, DefaultSweepLaneQD)
	}
	lanes.Release(IOLaneSweep)
	if !lanes.TryAcquire(IOLaneSweep) {
		t.Fatal("expected sweep acquire to succeed after release")
	}
}
