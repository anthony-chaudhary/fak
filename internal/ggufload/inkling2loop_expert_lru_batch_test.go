package ggufload

import (
	"reflect"
	"testing"
)

// fak-test:runtime fast est=2ms
func TestInkling2ExpertLRUBatchDedupRoutedExpertIDs(t *testing.T) {
	// Empty and negative-only slices return nil.
	if got := dedupRoutedExpertIDs(nil); got != nil {
		t.Fatalf("expected nil for nil input, got %v", got)
	}
	if got := dedupRoutedExpertIDs([]int32{-1, -2}); got != nil {
		t.Fatalf("expected nil for negative-only input, got %v", got)
	}

	// T>1 batch with duplicates across tokens and padding (-1) preserves first-seen order.
	in := []int32{5, 2, -1, 5, 7, 2, 0, 7, 3}
	want := []int32{5, 2, 7, 0, 3}
	got := dedupRoutedExpertIDs(in)
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("dedupRoutedExpertIDs(%v) = %v, want %v", in, got, want)
	}
}

// fak-test:runtime fast est=2ms
func TestInkling2ExpertLRUBatchSlotsCapacityGuard(t *testing.T) {
	// Duplicates across T>1 tokens should pass when unique count <= slotsPerLayer.
	ids := []int32{0, 1, 2, 0, 1, 2, 3, 3} // 4 unique experts
	unique, err := checkBatchSlotCapacity(4, ids)
	if err != nil {
		t.Fatalf("unexpected error for slotsPerLayer=4, unique=4: %v", err)
	}
	if len(unique) != 4 {
		t.Fatalf("expected 4 unique experts, got %d (%v)", len(unique), unique)
	}

	// Fewer slots than unique experts must fail.
	if _, err := checkBatchSlotCapacity(3, ids); err == nil {
		t.Fatalf("expected error when slotsPerLayer=3 < unique=4")
	}

	// accessBatch must enforce the same guard and must not evict an active expert in the batch.
	lru := newInk2ExpertLRU(8, 3) // slots 0,1,2 hold experts 0,1,2 (2 is MRU, 0 is LRU)
	if _, err := lru.accessBatch([]int32{0, 1, 2, 3}); err == nil {
		t.Fatalf("accessBatch must reject 4 unique experts when expertLimit=3")
	}

	// Batch {0, 5, 0, 2}: 0 is currently at LRU back, 5 is a miss, 2 is cached.
	// Phase 1 must touch 0 and 2 before evicting 1 for 5.
	refills, err := lru.accessBatch([]int32{0, 5, 0, 2})
	if err != nil {
		t.Fatalf("accessBatch failed: %v", err)
	}
	if len(refills) != 1 || refills[0].expertID != 5 || refills[0].evicted != 1 || refills[0].slot != 1 {
		t.Fatalf("expected expert 5 to evict 1 (slot 1) without evicting active 0, got %+v", refills)
	}
	if lru.expertIdx[0] < 0 || lru.expertIdx[2] < 0 || lru.expertIdx[5] < 0 {
		t.Fatalf("active batch experts must all be resident after accessBatch: expertIdx=%v", lru.expertIdx)
	}
}

// fak-test:runtime fast est=2ms
func TestInkling2ExpertLRUBatchTwoStreamPrefetchPlanner(t *testing.T) {
	l0 := newInk2ExpertLRU(8, 3) // slots 0,1,2 hold 0,1,2
	l1 := newInk2ExpertLRU(8, 3) // slots 0,1,2 hold 0,1,2 (0 is LRU back)
	planner := newInk2TwoStreamPlanner([]*ink2ExpertLRU{l0, l1})

	// Layer 0 -> plans prefetch for Layer 1 on stream 1.
	// Batch for Layer 1 requests {0, 6, 0, 7, 6}: 0 is cached, 6 and 7 are missing.
	// Victims must exclude active expert 0, so victims are 1 and 2.
	plan, err := planner.planNext(0, []int32{0, 6, 0, 7, 6})
	if err != nil {
		t.Fatalf("planNext(0) unexpected error: %v", err)
	}
	if plan == nil {
		t.Fatalf("expected non-nil prefetch plan for layer 1")
	}
	if plan.Layer != 1 || plan.Stream != 1 {
		t.Fatalf("unexpected layer/stream: %+v", plan)
	}
	if !reflect.DeepEqual(plan.UniqueIDs, []int32{0, 6, 7}) {
		t.Fatalf("UniqueIDs = %v, want [0 6 7]", plan.UniqueIDs)
	}
	if !reflect.DeepEqual(plan.CachedIDs, []int32{0}) {
		t.Fatalf("CachedIDs = %v, want [0]", plan.CachedIDs)
	}
	if !reflect.DeepEqual(plan.MissingIDs, []int32{6, 7}) {
		t.Fatalf("MissingIDs = %v, want [6 7]", plan.MissingIDs)
	}
	if len(plan.Refills) != 2 {
		t.Fatalf("expected 2 planned refills, got %+v", plan.Refills)
	}
	if plan.Refills[0].expertID != 6 || plan.Refills[0].evicted != 1 || plan.Refills[0].slot != 1 {
		t.Fatalf("unexpected refill[0]: %+v", plan.Refills[0])
	}
	if plan.Refills[1].expertID != 7 || plan.Refills[1].evicted != 2 || plan.Refills[1].slot != 2 {
		t.Fatalf("unexpected refill[1]: %+v", plan.Refills[1])
	}
	// Planner must be non-mutating: l1 still has 0,1,2 cached.
	if l1.expertIdx[6] != -1 || l1.expertIdx[7] != -1 || l1.expertIdx[1] != 1 || l1.expertIdx[2] != 2 {
		t.Fatalf("planNext must not mutate l1 LRU state: expertIdx=%v", l1.expertIdx)
	}

	// Guard must also reject L+1 batches exceeding slotsPerLayer.
	if _, err := planner.planNext(0, []int32{0, 1, 2, 3}); err == nil {
		t.Fatalf("expected error when L+1 unique experts exceed slotsPerLayer")
	}

	// Final layer (layer 1 -> no layer 2) returns (nil, nil).
	lastPlan, err := planner.planNext(1, []int32{0, 1})
	if err != nil || lastPlan != nil {
		t.Fatalf("expected (nil, nil) after final layer, got (%+v, %v)", lastPlan, err)
	}
}

// fak-test:runtime fast est=2ms
func TestInkling2ExpertLRUWavesHighC(t *testing.T) {
	const (
		numExperts = 384
		slots      = 73
		swarmC     = 128
		topK       = 8
	)
	lru := newInk2ExpertLRU(numExperts, slots)
	ids := make([]int32, 0, swarmC*topK)
	for c := 0; c < swarmC; c++ {
		for k := 0; k < topK; k++ {
			ids = append(ids, int32((c*3+k*17)%numExperts))
		}
	}
	waves, refills, err := lru.accessBatchWaves(ids)
	if err != nil {
		t.Fatalf("accessBatchWaves failed: %v", err)
	}
	if len(waves) < 2 {
		t.Fatalf("expected multiple waves for >%d unique experts, got %d", slots, len(waves))
	}
	if len(refills[0]) != 0 {
		t.Fatalf("expected 0 refills in Wave 0 (all 73 initial slots resident), got %d", len(refills[0]))
	}
	seen := make(map[int32]bool)
	for wi, w := range waves {
		if len(w) > slots {
			t.Fatalf("wave %d len=%d > slots=%d", wi, len(w), slots)
		}
		for _, id := range w {
			seen[id] = true
		}
	}
	for _, id := range dedupRoutedExpertIDs(ids) {
		if !seen[id] {
			t.Fatalf("expert %d missing from waves", id)
		}
	}
}
