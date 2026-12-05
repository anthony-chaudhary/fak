package gateway

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestCacheAttributionVarsMatchesMechanismSplit(t *testing.T) {
	sum := AdjudicationSummary{
		CachedPromptTokens:        1000, // provider read rebate = 900 token-equiv
		CacheCreationTokens:       200,  // provider write premium = -50 token-equiv
		CompactionShedTokens:      300,
		CompactionCacheReadTokens: 200, // warm witness: 200 of the 300 shed priced at the read marginal
		KVPrefixReusedTokens:      400,
	}
	const vdsoHits, servedInline = int64(7), uint64(3)
	ms := sum.MechanismSavings()

	got := cacheAttributionVars(sum, vdsoHits, servedInline)
	if got == nil {
		t.Fatal("cacheAttributionVars returned nil for a session with cache activity")
	}
	if !approx(got.ProviderTokenEquiv, ms.ProviderTokenEquiv()) {
		t.Errorf("provider token-equiv = %v, want %v (must match /metrics by_owner)", got.ProviderTokenEquiv, ms.ProviderTokenEquiv())
	}
	if !approx(got.FakTokenEquiv, ms.FakTokenEquiv()) {
		t.Errorf("fak token-equiv = %v, want %v (must match /metrics by_owner)", got.FakTokenEquiv, ms.FakTokenEquiv())
	}
	if !approx(got.TotalTokenEquiv, ms.TotalTokenEquiv()) {
		t.Errorf("total token-equiv = %v, want %v", got.TotalTokenEquiv, ms.TotalTokenEquiv())
	}
	if !approx(got.ProviderPromptCacheReadTokenEquiv, 900) || !approx(got.ProviderPromptCacheWritePremiumTokenEquiv, -50) {
		t.Errorf("provider mechanism split = (read %v, write %v), want (900, -50)",
			got.ProviderPromptCacheReadTokenEquiv, got.ProviderPromptCacheWritePremiumTokenEquiv)
	}
	if got.FakCompactionShedTokens != 300 || got.FakKVPrefixReusedTokens != 400 {
		t.Errorf("fak mechanism split = (shed %d, kv %d), want (300, 400)", got.FakCompactionShedTokens, got.FakKVPrefixReusedTokens)
	}
	if got.FakCompactionCacheReadTokens != 200 {
		t.Errorf("fak compaction warm witness = %d, want 200 (the cache_read the shed prices on)", got.FakCompactionCacheReadTokens)
	}
	if got.FakVDSOAvoidedCalls != uint64(vdsoHits)+servedInline {
		t.Errorf("vdso avoided calls = %d, want %d (VDSOHits + inline-served)", got.FakVDSOAvoidedCalls, uint64(vdsoHits)+servedInline)
	}
	if got.FakResponseMemoCalls != uint64(vdsoHits) || got.FakInlineServedCalls != servedInline {
		t.Fatalf("producer provenance memo=%d inline=%d, want memo=%d inline=%d", got.FakResponseMemoCalls, got.FakInlineServedCalls, vdsoHits, servedInline)
	}
}

func TestCacheAttributionVarsCarriesColdToolDeferShedDistinctly(t *testing.T) {
	sum := AdjudicationSummary{
		CompactionShedTokens: 300,
		KVPrefixReusedTokens: 400,
		DeferColdTurns:       3,
		DeferColdCount:       12,
		DeferColdToolNames:   []string{"mcp__dos__dos_arbitrate", "mcp__fak__fak_index_docs"},
	}
	got := cacheAttributionVars(sum, 0, 0)
	if got == nil {
		t.Fatal("cacheAttributionVars returned nil for a defer-on session with shed activity")
	}
	if got.FakDeferColdTurns != 3 || got.FakDeferColdCount != 12 {
		t.Errorf("defer shed = (turns %d, count %d), want (3, 12)", got.FakDeferColdTurns, got.FakDeferColdCount)
	}
	if len(got.FakDeferColdToolNames) != 2 || got.FakDeferColdToolNames[0] != "mcp__dos__dos_arbitrate" {
		t.Errorf("deferred tool names = %v, want the producer's sorted set", got.FakDeferColdToolNames)
	}
	if got.FakCompactionShedTokens != 300 {
		t.Errorf("compaction shed = %d, want 300 (defer must not be folded in)", got.FakCompactionShedTokens)
	}
	ms := sum.MechanismSavings()
	if !approx(got.FakTokenEquiv, ms.FakTokenEquiv()) {
		t.Errorf("fak token-equiv = %v, want %v — the defer shed must add no token-equiv", got.FakTokenEquiv, ms.FakTokenEquiv())
	}

	only := cacheAttributionVars(AdjudicationSummary{DeferColdTurns: 1, DeferColdCount: 4}, 0, 0)
	if only == nil {
		t.Fatal("defer-on session with no token slice must still emit cache_attribution, got nil")
	}
	if only.FakDeferColdCount != 4 || only.FakCompactionShedTokens != 0 {
		t.Errorf("defer-only block = (defer %d, shed %d), want (4, 0)", only.FakDeferColdCount, only.FakCompactionShedTokens)
	}

	on, err := json.Marshal(got)
	if err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{"fak_defer_cold_turns", "fak_defer_cold_count", "fak_defer_cold_tool_names"} {
		if !strings.Contains(string(on), key) {
			t.Errorf("defer-on wire block missing %q: %s", key, on)
		}
	}
	off, err := json.Marshal(cacheAttributionVars(AdjudicationSummary{CompactionShedTokens: 300}, 0, 0))
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(off), "fak_defer_cold") {
		t.Errorf("defer-off wire block must omit the defer keys, got: %s", off)
	}
}

func TestCacheAttributionVarsNilWhenEmpty(t *testing.T) {
	if got := cacheAttributionVars(AdjudicationSummary{}, 0, 0); got != nil {
		t.Fatalf("empty session cache_attribution = %+v, want nil (omitted)", got)
	}
}

func TestCacheAttributionVarsRendersProviderOnlyWhenFakStarved(t *testing.T) {
	got := cacheAttributionVars(AdjudicationSummary{CachedPromptTokens: 1000}, 0, 0)
	if got == nil {
		t.Fatal("provider-only session must still render the split, got nil")
	}
	if got.FakTokenEquiv != 0 {
		t.Errorf("anchor-starved fak token-equiv = %v, want 0 (honest ~0)", got.FakTokenEquiv)
	}
	if !approx(got.ProviderTokenEquiv, 900) {
		t.Errorf("provider token-equiv = %v, want 900", got.ProviderTokenEquiv)
	}
}
