package gateway

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/cacheobs"
)

func TestNonPrefixKVReuseGap_CacheBlend(t *testing.T) {
	const (
		preambleTokens = 32  // shared system prompt — the literal prefix that DOES match
		chunkTokens    = 300 // each retrieved RAG chunk (cache-resident, but non-prefix here)
		nChunks        = 3
		queryTokens    = 24 // the user question (fresh, never cached)
	)
	nonPrefixCacheResident := chunkTokens * nChunks // chunk KV exists in cache, but is non-prefix
	promptTokens := preambleTokens + nonPrefixCacheResident + queryTokens

	reusedPrefixTokens := preambleTokens

	obs := cacheobs.New() // a fresh observer — never the process-global Default
	obs.Observe(promptTokens, reusedPrefixTokens)
	got := obs.Snapshot()

	if got.ReusedTokens != uint64(reusedPrefixTokens) {
		t.Fatalf("fak credited %d reused tokens, want exactly the %d-token prefix (no non-prefix credit)",
			got.ReusedTokens, reusedPrefixTokens)
	}

	fakNonPrefixReused := int(got.ReusedTokens) - preambleTokens // 0 by construction
	if fakNonPrefixReused != 0 {
		t.Fatalf("expected 0 non-prefix reuse credit, got %d", fakNonPrefixReused)
	}
	fakNonPrefixHitRate := float64(fakNonPrefixReused) / float64(nonPrefixCacheResident)
	if fakNonPrefixHitRate != 0.0 {
		t.Fatalf("fak non-prefix KV hit rate = %.4f, want 0 (fak has no non-prefix reuse plane)",
			fakNonPrefixHitRate)
	}

	if got.ColdTurns != 1 || got.FrozenTurns != 0 || got.PartialTurns != 0 {
		t.Fatalf("RAG-reorder turn regime = frozen:%d partial:%d cold:%d, want cold (prefix-only sees only the preamble)",
			got.FrozenTurns, got.PartialTurns, got.ColdTurns)
	}
	if got.ReuseRatio >= cacheobs.ColdCeil {
		t.Fatalf("fak reuse ratio %.4f >= ColdCeil %.2f — prefix-only should be cold on a RAG-reorder turn",
			got.ReuseRatio, cacheobs.ColdCeil)
	}

	cacheBlendReusable := nonPrefixCacheResident
	if cacheBlendReusable <= fakNonPrefixReused {
		t.Fatalf("witness inverted: CacheBlend-reusable %d should exceed fak's non-prefix credit %d",
			cacheBlendReusable, fakNonPrefixReused)
	}
	t.Logf("#1052 non-prefix KV reuse gap (RAG-reorder turn, %d prompt tokens): "+
		"fak prefix-only credit=%d (ratio %.3f, COLD); non-prefix cache-resident=%d, fak reuses 0 (0%%); "+
		"CacheBlend would reuse ~%d (near-100%% KV hit). Gap is structural: cacheobs.Stats has no "+
		"non-prefix field; the share gate requires a byte-identical PrefixDigest (lossless), while a "+
		"CacheBlend blend is approximate.",
		promptTokens, got.ReusedTokens, got.ReuseRatio, nonPrefixCacheResident, cacheBlendReusable)
}
