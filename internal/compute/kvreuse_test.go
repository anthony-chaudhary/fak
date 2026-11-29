package compute

import (
	"math"
	"testing"
)

// TestKVReuseTermExactReduction verifies that zero-value and basic inputs reduce exactly to Hits + 1 (#3411).
func TestKVReuseTermExactReduction(t *testing.T) {
	cases := []struct {
		hits int
		want float64
	}{
		{0, 1.0},
		{1, 2.0},
		{5, 6.0},
		{100, 101.0},
		{-1, 1.0},
	}

	for _, tc := range cases {
		s := KVSpanStats{Hits: tc.hits}
		if got := KVReuseTerm(s); got != tc.want {
			t.Fatalf("KVReuseTerm(Hits=%d) = %v, want %v", tc.hits, got, tc.want)
		}
	}
}

// TestKVReuseSeamParityAcrossCostVariants verifies that KVEvictionCost, KVEvictionCostFanout,
// KVEvictionCostPinned, and KVEvictionCostHazard all compute byte-identical values on base inputs (#3411).
func TestKVReuseSeamParityAcrossCostVariants(t *testing.T) {
	s := KVSpanStats{
		Tokens: 100,
		Bytes:  400,
		Hits:   3,
	}

	wantBase := float64(100) * float64(4) / float64(400) // 1.0

	cost := KVEvictionCost(s)
	if cost != wantBase {
		t.Fatalf("KVEvictionCost = %v, want %v", cost, wantBase)
	}

	costFanout := KVEvictionCostFanout(s)
	if costFanout != wantBase {
		t.Fatalf("KVEvictionCostFanout = %v, want %v", costFanout, wantBase)
	}

	costPinned := KVEvictionCostPinned(s)
	if costPinned != wantBase {
		t.Fatalf("KVEvictionCostPinned = %v, want %v", costPinned, wantBase)
	}

	costHazard := KVEvictionCostHazard(s, 0)
	if costHazard != wantBase {
		t.Fatalf("KVEvictionCostHazard = %v, want %v", costHazard, wantBase)
	}
}

// TestKVEvictionCostHazardBreaksEqualHitsTie verifies that age-conditioned hazard decay breaks
// ties between spans with equal Hits, favoring the fresher span (#2669/#3411).
func TestKVEvictionCostHazardBreaksEqualHitsTie(t *testing.T) {
	clock := uint64(1000)

	// Both spans have 10 hits and same size.
	// fresh: accessed at 980 (age = 20), meanIA = 50. age <= meanIA -> no penalty, reuse = 11.
	// stale: accessed at 200 (age = 800), meanIA = 50. age >> meanIA -> decayed reuse < 11.
	fresh := KVSpanStats{
		Tokens:        100,
		Bytes:         400,
		Hits:          10,
		LastUsed:      980,
		IntervalSum:   100,
		IntervalCount: 2, // meanIA = 50
	}
	stale := KVSpanStats{
		Tokens:        100,
		Bytes:         400,
		Hits:          10,
		LastUsed:      200,
		IntervalSum:   100,
		IntervalCount: 2, // meanIA = 50
	}

	costFresh := KVEvictionCostHazard(fresh, clock)
	costStale := KVEvictionCostHazard(stale, clock)

	if costFresh <= costStale {
		t.Fatalf("expected fresh span cost (%v) > stale span cost (%v)", costFresh, costStale)
	}

	// Raw KVEvictionCost cannot separate them
	if KVEvictionCost(fresh) != KVEvictionCost(stale) {
		t.Fatalf("expected raw KVEvictionCost to be identical on equal Hits")
	}

	// PickEvictionVictimHazard must choose the stale span as the cheaper-to-lose victim
	spans := []KVSpanStats{fresh, stale}
	victim := PickEvictionVictimHazard(spans, clock)
	if victim != 1 {
		t.Fatalf("PickEvictionVictimHazard chose %d, want 1 (stale span)", victim)
	}
}

// TestKVReuseTermCustomEstimator verifies the pluggable seam with a custom estimator.
func TestKVReuseTermCustomEstimator(t *testing.T) {
	customEstimator := func(s KVSpanStats) float64 {
		return float64(s.Hits)*2.0 + 1.0
	}

	s := KVSpanStats{Hits: 5}
	got := KVReuseTermWithEstimator(s, customEstimator)
	want := 11.0
	if math.Abs(got-want) > 1e-9 {
		t.Fatalf("custom estimator got %v, want %v", got, want)
	}

	// nil falls back to default
	gotDefault := KVReuseTermWithEstimator(s, nil)
	if gotDefault != 6.0 {
		t.Fatalf("nil estimator fallback got %v, want 6.0", gotDefault)
	}
}

func TestKVEvictionCostLookupDecayEstimator(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name    string
		hits    int
		lookups int
		want    float64
	}{
		{name: "zero_prior", hits: 0, lookups: 0, want: 0.5},
		{name: "with_misses", hits: 2, lookups: 10, want: 0.25},
		{name: "all_hits", hits: 5, lookups: 5, want: 6.0 / 7.0},
		{name: "negative_clamped", hits: -3, lookups: -1, want: 0.5},
		{name: "lookups_floored_at_hits", hits: 3, lookups: 1, want: 4.0 / 5.0},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := KVReuseTermWithEstimator(
				KVSpanStats{Hits: tc.hits},
				LookupDecayKVReuseEstimator(tc.lookups),
			)
			if math.Abs(got-tc.want) > 1e-12 {
				t.Fatalf("got %.12f, want %.12f", got, tc.want)
			}
		})
	}

	// Lookup misses must strictly reduce reuse worth for fixed hits.
	lowMiss := KVReuseTermWithEstimator(KVSpanStats{Hits: 4}, LookupDecayKVReuseEstimator(5))
	highMiss := KVReuseTermWithEstimator(KVSpanStats{Hits: 4}, LookupDecayKVReuseEstimator(20))
	if !(lowMiss > highMiss) {
		t.Fatalf("expected misses to decay worth: lowMiss=%v highMiss=%v", lowMiss, highMiss)
	}

	// Direct helper and nil-estimator fallback check.
	if got, want := KVReuseLookupDecay(2, 10), 0.25; math.Abs(got-want) > 1e-12 {
		t.Fatalf("KVReuseLookupDecay(2, 10) = %.12f, want %.12f", got, want)
	}
	if got, want := KVReuseTermWithEstimator(KVSpanStats{Hits: 4}, nil), 5.0; got != want {
		t.Fatalf("nil estimator fallback = %v, want %v", got, want)
	}
}
