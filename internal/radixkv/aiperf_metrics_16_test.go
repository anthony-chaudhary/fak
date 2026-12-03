package radixkv

import (
	"math"
	"testing"
)

func TestPrefixCacheAccountantPhaseScopedAndClamped(t *testing.T) {
	acc := NewPrefixCacheAccountant()

	acc.Record(TurnBlockCount{Phase: "warmup", TotalBlocks: 10, CachedBlocks: 4})
	acc.Record(TurnBlockCount{Phase: "profile", TotalBlocks: 20, CachedBlocks: 15})
	// Over-reported and negative cached blocks must clamp to [0, TotalBlocks].
	acc.Record(TurnBlockCount{Phase: "profile", TotalBlocks: 10, CachedBlocks: 25})
	acc.Record(TurnBlockCount{Phase: "profile", TotalBlocks: 10, CachedBlocks: -3})

	warmup, ok := acc.PhaseSummary("warmup")
	if !ok {
		t.Fatalf("missing warmup phase")
	}
	if warmup.Turns != 1 || warmup.HitBlocks != 4 || warmup.MissBlocks != 6 || math.Abs(warmup.HitRate-0.4) > 1e-9 {
		t.Fatalf("unexpected warmup summary: %+v", warmup)
	}

	profile, ok := acc.PhaseSummary("profile")
	if !ok {
		t.Fatalf("missing profile phase")
	}
	// TotalBlocks = 20+10+10 = 40; HitBlocks = 15+10+0 = 25; MissBlocks = 15; HitRate = 0.625; ClampedTurns = 2.
	if profile.Turns != 3 || profile.TotalBlocks != 40 || profile.HitBlocks != 25 || profile.MissBlocks != 15 || profile.ClampedTurns != 2 {
		t.Fatalf("unexpected profile summary: %+v", profile)
	}
	if math.Abs(profile.HitRate-0.625) > 1e-9 {
		t.Fatalf("got HitRate=%v, want 0.625", profile.HitRate)
	}

	all := acc.AllPhases()
	if len(all) != 2 {
		t.Fatalf("expected 2 phases, got %d", len(all))
	}
}
