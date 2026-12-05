package gateway

import "testing"

func stagedMutPricing(t *testing.T) CachePricing {
	t.Helper()
	p, _, ok := DefaultCachePricing("anthropic", "claude")
	if !ok {
		t.Fatalf("DefaultCachePricing(anthropic, claude) = _, _, false; want the Opus 4.8 default")
	}
	return p
}

func TestStagedMutationDeferredByDefault(t *testing.T) {
	q := NewStagedMutationQueue(stagedMutPricing(t))

	res := q.Mutate(StagedMutation{Name: "skills install", NewPrefixTokens: 20_000, WriteTTL: CacheTTL5m}, false)

	if res.Timing != ApplyDeferred {
		t.Errorf("deferred mutation timing = %v; want ApplyDeferred", res.Timing)
	}
	if res.Applied {
		t.Error("deferred mutation reports Applied=true; a queued change is not yet live")
	}
	if res.CacheCreationTokens != 0 {
		t.Errorf("deferred mutation induced %d cache_creation tokens; want 0 (the running cache is preserved)", res.CacheCreationTokens)
	}
	if res.RebuildCostUSD != 0 {
		t.Errorf("deferred mutation charged $%g; want $0 (deferring to the boundary is free)", res.RebuildCostUSD)
	}
	if got := q.PendingCount(); got != 1 {
		t.Fatalf("PendingCount after one deferred stage = %d; want 1", got)
	}

	applied := q.ApplyAtBoundary()
	if len(applied) != 1 {
		t.Fatalf("ApplyAtBoundary drained %d mutations; want 1", len(applied))
	}
	if !applied[0].Applied {
		t.Error("mutation applied at the boundary reports Applied=false; it should be live now")
	}
	if applied[0].CacheCreationTokens != 0 || applied[0].RebuildCostUSD != 0 {
		t.Errorf("boundary-applied mutation induced cost (%d tok / $%g); want 0 — the new session cold-starts its prefix regardless",
			applied[0].CacheCreationTokens, applied[0].RebuildCostUSD)
	}
	if got := q.PendingCount(); got != 0 {
		t.Errorf("PendingCount after the boundary drained the queue = %d; want 0", got)
	}
}

func TestStagedMutationNowChargesRebuild(t *testing.T) {
	pricing := stagedMutPricing(t)
	q := NewStagedMutationQueue(pricing)

	const prefixTokens = 20_000
	res := q.Mutate(StagedMutation{Name: "skills install", NewPrefixTokens: prefixTokens, WriteTTL: CacheTTL5m}, true)

	if res.Timing != ApplyNow {
		t.Errorf("--now mutation timing = %v; want ApplyNow", res.Timing)
	}
	if !res.Applied {
		t.Error("--now mutation reports Applied=false; it takes effect immediately")
	}
	if res.CacheCreationTokens != prefixTokens {
		t.Errorf("--now induced %d cache_creation tokens; want %d (the whole new prefix is re-written)", res.CacheCreationTokens, prefixTokens)
	}

	want := pricing.CostUSD(CacheUsage{CacheCreationTokens: prefixTokens, WriteTTL: CacheTTL5m})
	if res.RebuildCostUSD != want {
		t.Errorf("--now RebuildCostUSD = $%g; want C1 CostUSD $%g", res.RebuildCostUSD, want)
	}
	if want <= 0 {
		t.Fatalf("expected a positive measured rebuild cost; C1 CostUSD = $%g", want)
	}

	if got := q.PendingCount(); got != 0 {
		t.Errorf("PendingCount after a --now mutation = %d; want 0 (it did not defer)", got)
	}

	res1h := q.Mutate(StagedMutation{Name: "skills install", NewPrefixTokens: prefixTokens, WriteTTL: CacheTTL1h}, true)
	if !(res1h.RebuildCostUSD > res.RebuildCostUSD) {
		t.Errorf("1h rebuild $%g not greater than 5m rebuild $%g; the 1h write premium should cost more", res1h.RebuildCostUSD, res.RebuildCostUSD)
	}
}

func TestStagedMutationHarnessAdapter(t *testing.T) {
	pricing := stagedMutPricing(t)
	q := NewStagedMutationQueue(pricing)
	h := fakeHarnessMutation{name: "toggle tool", tokens: 12_000, tier: CacheTTL5m}

	deferred := StageHarnessMutation(q, h, false)
	if deferred.Timing != ApplyDeferred || deferred.Applied {
		t.Errorf("harness mutation without --now = %+v; want deferred, not applied", deferred)
	}
	if q.PendingCount() != 1 {
		t.Fatalf("harness deferred mutation did not queue; PendingCount = %d", q.PendingCount())
	}

	now := StageHarnessMutation(q, h, true)
	if now.Timing != ApplyNow || !now.Applied {
		t.Errorf("harness mutation with --now = %+v; want applied now", now)
	}
	want := pricing.CostUSD(CacheUsage{CacheCreationTokens: h.tokens, WriteTTL: h.tier})
	if now.RebuildCostUSD != want {
		t.Errorf("harness --now RebuildCostUSD = $%g; want C1 CostUSD $%g", now.RebuildCostUSD, want)
	}
}

func TestStagedMutationNowNegativeTokensClamped(t *testing.T) {
	q := NewStagedMutationQueue(stagedMutPricing(t))
	res := q.Mutate(StagedMutation{Name: "reload memory", NewPrefixTokens: -5, WriteTTL: CacheTTL5m}, true)
	if res.CacheCreationTokens != 0 {
		t.Errorf("negative prefix tokens induced %d; want 0 (clamped)", res.CacheCreationTokens)
	}
	if res.RebuildCostUSD != 0 {
		t.Errorf("negative prefix tokens charged $%g; want $0", res.RebuildCostUSD)
	}
}

type fakeHarnessMutation struct {
	name   string
	tokens int
	tier   CacheTTL
}

func (f fakeHarnessMutation) MutationName() string    { return f.name }
func (f fakeHarnessMutation) StablePrefixTokens() int { return f.tokens }
func (f fakeHarnessMutation) CacheTier() CacheTTL     { return f.tier }
