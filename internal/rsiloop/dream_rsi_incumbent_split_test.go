package rsiloop

import "testing"

func TestDreamRSIIncumbentAndWorldSplit(t *testing.T) {
	worlds := []ReplayResult{{BestScore: 1}, {BestScore: 2}, {BestScore: 3}, {BestScore: 4}}
	split := SplitWorldsDeterministic(worlds, 0.25)
	if len(split.Train) != 3 || len(split.Held) != 1 {
		t.Fatalf("unexpected split sizes: train=%d held=%d", len(split.Train), len(split.Held))
	}
	pool := EnsureIncumbentInPool("inc", []string{"c1", "inc", "c2"})
	if len(pool) != 3 || pool[0] != "inc" {
		t.Fatalf("expected incumbent first without duplicate, got %v", pool)
	}
}
