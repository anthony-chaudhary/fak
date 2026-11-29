package radixkv

import "testing"

func TestSlotstreamExtraPrefillReadPolicy(t *testing.T) {
	// 8195 tokens at 256 rows/pass -> 2 read groups: [0,8192) (32 passes) + [8192,8195) (1 pass).
	groups := PlanPrefillReadGroups(8195, 256, false)
	if len(groups) != 2 {
		t.Fatalf("standard groups=%d, want 2: %+v", len(groups), groups)
	}
	if groups[0].StartToken != 0 || groups[0].EndToken != 8192 || groups[0].PassCount != 32 {
		t.Fatalf("group[0]=%+v, want [0,8192) 32 passes", groups[0])
	}
	if groups[1].StartToken != 8192 || groups[1].EndToken != 8195 || groups[1].PassCount != 1 {
		t.Fatalf("group[1]=%+v, want [8192,8195) 1 pass", groups[1])
	}

	// Fused-attention profile uses 16384-token read scope -> 1 group for 8195 tokens.
	fused := PlanPrefillReadGroups(8195, 256, true)
	if len(fused) != 1 || fused[0].EndToken != 8195 || fused[0].PassCount != 33 {
		t.Fatalf("fused groups=%+v, want 1 group of 33 passes", fused)
	}
}
