package model

import (
	"reflect"
	"testing"
)

func hfPicks() []routePick {
	return []routePick{
		{expert: 3, weight: 0.30},
		{expert: 11, weight: 0.22},
		{expert: 0, weight: 0.17},
		{expert: 47, weight: 0.11},
		{expert: 5, weight: 0.08},
		{expert: 62, weight: 0.06},
		{expert: 19, weight: 0.04},
		{expert: 7, weight: 0.02},
	}
}

func TestExpertDeferProtectedKGrade(t *testing.T) {
	for maxDeferred, want := range map[int]int{0: 8, 1: 7, 4: 4, 7: 1} {
		got, err := expertDeferProtectedK(8, maxDeferred)
		if err != nil {
			t.Fatalf("k=8 maxDeferred=%d: unexpected err: %v", maxDeferred, err)
		}
		if got != want {
			t.Fatalf("k=8 maxDeferred=%d: protectedK = %d, want %d", maxDeferred, got, want)
		}
	}
}

func TestExpertDeferProtectedKRefusesOutOfRange(t *testing.T) {
	for _, tc := range []struct{ k, maxDeferred int }{
		{8, -1}, // negative budget
		{8, 8},  // protected_k would be 0 — nothing runs immediately
		{8, 9},  // past k entirely
		{0, 0},  // no routed experts at all
		{-1, 0}, // malformed k
		{1, 1},  // k=1: the single expert can never be the deferred one
	} {
		if got, err := expertDeferProtectedK(tc.k, tc.maxDeferred); err == nil {
			t.Fatalf("k=%d maxDeferred=%d: got protectedK=%d, want refusal", tc.k, tc.maxDeferred, got)
		}
	}
}

func TestPartitionDeferredExpertsIdentityGrade(t *testing.T) {
	picks := hfPicks()
	plan, err := partitionDeferredExperts(picks, 0)
	if err != nil {
		t.Fatalf("unexpected err: %v", err)
	}
	if !reflect.DeepEqual(plan.Immediate, hfPicks()) {
		t.Fatalf("Immediate = %+v, want the input unchanged", plan.Immediate)
	}
	if plan.Deferred != nil {
		t.Fatalf("Deferred = %+v, want nil at the identity grade", plan.Deferred)
	}
}

func TestPartitionDeferredExpertsPartition(t *testing.T) {
	plan, err := partitionDeferredExperts(hfPicks(), 3)
	if err != nil {
		t.Fatalf("unexpected err: %v", err)
	}
	wantImmediate := []routePick{
		{expert: 3, weight: 0.30},
		{expert: 11, weight: 0.22},
		{expert: 0, weight: 0.17},
		{expert: 47, weight: 0.11},
		{expert: 5, weight: 0.08},
	}
	wantDeferred := []routePick{
		{expert: 62, weight: 0.06},
		{expert: 19, weight: 0.04},
		{expert: 7, weight: 0.02},
	}
	if !reflect.DeepEqual(plan.Immediate, wantImmediate) {
		t.Fatalf("Immediate = %+v, want %+v", plan.Immediate, wantImmediate)
	}
	if !reflect.DeepEqual(plan.Deferred, wantDeferred) {
		t.Fatalf("Deferred = %+v, want %+v", plan.Deferred, wantDeferred)
	}
}

func TestPartitionDeferredExpertsRanksNotInputOrder(t *testing.T) {
	canonical, err := partitionDeferredExperts(hfPicks(), 3)
	if err != nil {
		t.Fatalf("canonical: unexpected err: %v", err)
	}
	scrambled := []routePick{
		{expert: 7, weight: 0.02},
		{expert: 0, weight: 0.17},
		{expert: 62, weight: 0.06},
		{expert: 3, weight: 0.30},
		{expert: 19, weight: 0.04},
		{expert: 47, weight: 0.11},
		{expert: 11, weight: 0.22},
		{expert: 5, weight: 0.08},
	}
	got, err := partitionDeferredExperts(scrambled, 3)
	if err != nil {
		t.Fatalf("scrambled: unexpected err: %v", err)
	}
	if !reflect.DeepEqual(got, canonical) {
		t.Fatalf("scrambled partition = %+v, want the canonical %+v", got, canonical)
	}
}

func TestPartitionDeferredExpertsTieBreak(t *testing.T) {
	picks := []routePick{
		{expert: 6, weight: 0.50},
		{expert: 9, weight: 0.25},
		{expert: 4, weight: 0.25},
	}
	plan, err := partitionDeferredExperts(picks, 1)
	if err != nil {
		t.Fatalf("unexpected err: %v", err)
	}
	want := []routePick{{expert: 6, weight: 0.50}, {expert: 4, weight: 0.25}}
	if !reflect.DeepEqual(plan.Immediate, want) {
		t.Fatalf("Immediate = %+v, want %+v (lower expert index wins the tie)", plan.Immediate, want)
	}
	if !reflect.DeepEqual(plan.Deferred, []routePick{{expert: 9, weight: 0.25}}) {
		t.Fatalf("Deferred = %+v, want expert 9", plan.Deferred)
	}
}

func TestPartitionDeferredExpertsInvariants(t *testing.T) {
	for maxDeferred := 0; maxDeferred <= 7; maxDeferred++ {
		plan, err := partitionDeferredExperts(hfPicks(), maxDeferred)
		if err != nil {
			t.Fatalf("maxDeferred=%d: unexpected err: %v", maxDeferred, err)
		}
		if len(plan.Immediate) != 8-maxDeferred || len(plan.Deferred) != maxDeferred {
			t.Fatalf("maxDeferred=%d: sizes = (%d, %d), want (%d, %d)",
				maxDeferred, len(plan.Immediate), len(plan.Deferred), 8-maxDeferred, maxDeferred)
		}
		seen := map[int]float32{}
		for _, p := range append(append([]routePick{}, plan.Immediate...), plan.Deferred...) {
			if _, dup := seen[p.expert]; dup {
				t.Fatalf("maxDeferred=%d: expert %d appears in both halves", maxDeferred, p.expert)
			}
			seen[p.expert] = p.weight
		}
		for _, p := range hfPicks() {
			w, ok := seen[p.expert]
			if !ok || w != p.weight {
				t.Fatalf("maxDeferred=%d: pick %+v lost by the partition", maxDeferred, p)
			}
		}
		for _, d := range plan.Deferred {
			for _, i := range plan.Immediate {
				if d.weight > i.weight {
					t.Fatalf("maxDeferred=%d: deferred %+v outweighs immediate %+v", maxDeferred, d, i)
				}
			}
		}
	}
}

func TestPartitionDeferredExpertsIsPure(t *testing.T) {
	picks := []routePick{
		{expert: 7, weight: 0.02},
		{expert: 3, weight: 0.30},
		{expert: 11, weight: 0.22},
	}
	plan, err := partitionDeferredExperts(picks, 1)
	if err != nil {
		t.Fatalf("unexpected err: %v", err)
	}
	if !reflect.DeepEqual(picks, []routePick{
		{expert: 7, weight: 0.02},
		{expert: 3, weight: 0.30},
		{expert: 11, weight: 0.22},
	}) {
		t.Fatalf("input mutated: %+v", picks)
	}
	firstDeferred := plan.Deferred[0]
	_ = append(plan.Immediate, routePick{expert: 99, weight: 9})
	if plan.Deferred[0] != firstDeferred {
		t.Fatalf("appending to Immediate clobbered Deferred[0]: %+v, want %+v", plan.Deferred[0], firstDeferred)
	}
}
