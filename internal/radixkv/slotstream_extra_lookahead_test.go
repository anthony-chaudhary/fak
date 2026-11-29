package radixkv

import "testing"

func TestSlotstreamExtraDecodeLookahead(t *testing.T) {
	cfg := DefaultDecodeLookaheadConfig()
	scores := []ExpertScore{
		{ExpertID: 1, Score: 0.05},  // below 0.062 threshold
		{ExpertID: 2, Score: 0.25},  // top
		{ExpertID: 3, Score: 0.12},  // 2nd
		{ExpertID: 4, Score: 0.062}, // exact threshold
	}
	got := SelectLookaheadExperts(cfg, scores, 30) // 2 slots left before MaxInFlight=32
	if len(got) != 2 || got[0] != 2 || got[1] != 3 {
		t.Fatalf("SelectLookaheadExperts=%v, want [2 3]", got)
	}

	if s := EffectiveBarrierStride(cfg, 4); s != 4 {
		t.Fatalf("stride with margin=4: %d, want 4", s)
	}
	if s := EffectiveBarrierStride(cfg, 1); s != 1 {
		t.Fatalf("stride with low pin margin=1: %d, want 1", s)
	}
}
