package ggufload

import "testing"

func TestGGMLRecheckComputeFusionLiveness(t *testing.T) {
	groups := []FusedGroup{
		{
			ExternalInputs: []int{1, 2},
			InternalNodes:  []int{3, 4},
			OutputNode:     10,
		},
		{
			ExternalInputs: []int{2, 5},
			InternalNodes:  []int{6},
			OutputNode:     14,
		},
	}

	keepAlive, internalAsOut := ComputeFusionLiveness(groups)
	if keepAlive[1] != 10 {
		t.Fatalf("input 1 keepAlive=%d, want 10", keepAlive[1])
	}
	if keepAlive[2] != 14 {
		t.Fatalf("input 2 keepAlive=%d, want 14 (max across fused groups)", keepAlive[2])
	}
	if keepAlive[5] != 14 {
		t.Fatalf("input 5 keepAlive=%d, want 14", keepAlive[5])
	}
	for _, id := range []int{3, 4, 6} {
		if !internalAsOut[id] {
			t.Fatalf("internal node %d not marked as output", id)
		}
	}
	if internalAsOut[1] || internalAsOut[10] {
		t.Fatal("external input or final output unexpectedly marked internal")
	}
}
