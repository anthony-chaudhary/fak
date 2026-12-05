package gateway

import "github.com/anthony-chaudhary/fak/internal/guardvars"

type debugVCacheVars struct {
	CacheReadTokens     uint64  `json:"cache_read_tokens"`     // OBSERVED read axis
	CacheCreationTokens uint64  `json:"cache_creation_tokens"` // OBSERVED write axis
	InputTokens         uint64  `json:"input_tokens"`          // OBSERVED uncached remainder
	BaselineTokenEquiv  float64 `json:"baseline_token_equiv"`
	ActualTokenEquiv    float64 `json:"actual_token_equiv"`
	SavedTokenEquiv     float64 `json:"saved_token_equiv"` // NET; negative until reads repay writes
	SavedPct            float64 `json:"saved_pct"`
	HitRate             float64 `json:"hit_rate"`
	Multiplier          float64 `json:"multiplier"`
	Status              string  `json:"status"` // PROVEN / REFUTED
}

func vcacheVarsFromSnapshot(snap inferenceSnapshot) *debugVCacheVars {
	if snap.cachedTok == 0 && snap.cacheCreateTok == 0 {
		return nil
	}
	proof := vcacheProofFromCounters(snap.promptTok, snap.cachedTok, snap.cacheCreateTok)
	hit, mult := 0.0, 0.0
	if proof.BaselineTokenEquiv > 0 {
		hit = proof.CacheReadTokens / proof.BaselineTokenEquiv
	}
	if proof.ActualTokenEquiv > 0 {
		mult = proof.BaselineTokenEquiv / proof.ActualTokenEquiv
	}
	return &debugVCacheVars{
		CacheReadTokens:     snap.cachedTok,
		CacheCreationTokens: snap.cacheCreateTok,
		InputTokens:         snap.promptTok,
		BaselineTokenEquiv:  proof.BaselineTokenEquiv,
		ActualTokenEquiv:    proof.ActualTokenEquiv,
		SavedTokenEquiv:     proof.SavedTokenEquiv,
		SavedPct:            proof.SavedPct,
		HitRate:             hit,
		Multiplier:          mult,
		Status:              string(proof.Status),
	}
}

type debugCacheAttributionVars = guardvars.CacheAttributionVars

func positiveInt64(v int64) uint64 {
	if v <= 0 {
		return 0
	}
	return uint64(v)
}

func cacheAttributionVars(sum AdjudicationSummary, vdsoHits int64, servedInline uint64) *debugCacheAttributionVars {
	ms := sum.MechanismSavings()
	if vdsoHits > 0 {
		ms.FakVDSOAvoidedCalls += uint64(vdsoHits)
	}
	ms.FakVDSOAvoidedCalls += servedInline
	inertDefer := sum.DeferEnabledButInert()
	if !ms.HasAnyTokenActivity() && ms.FakVDSOAvoidedCalls == 0 && sum.DeferColdCount == 0 && !inertDefer {
		return nil
	}
	finding := ""
	if inertDefer {
		finding = guardvars.FindingDeferEnabledButInert
	}
	return &debugCacheAttributionVars{
		ProviderTokenEquiv:                        ms.ProviderTokenEquiv(),
		FakTokenEquiv:                             ms.FakTokenEquiv(),
		TotalTokenEquiv:                           ms.TotalTokenEquiv(),
		ProviderPromptCacheReadTokenEquiv:         ms.ProviderPromptCacheReadTokenEquiv,
		ProviderPromptCacheWritePremiumTokenEquiv: ms.ProviderPromptCacheWritePremiumTokenEquiv,
		CacheCreationTokensHeadOnly:               sum.CacheCreationTokensHeadOnly,
		CacheCreationTokensMessagePrefix:          sum.CacheCreationTokensMessagePrefix,
		FakCompactionShedTokens:                   ms.FakCompactionShedTokens,
		FakCompactionCacheReadTokens:              ms.FakCompactionCacheReadTokens,
		FakKVPrefixReusedTokens:                   ms.FakKVPrefixReusedTokens,
		FakVDSOAvoidedCalls:                       ms.FakVDSOAvoidedCalls,
		FakResponseMemoCalls:                      positiveInt64(vdsoHits),
		FakInlineServedCalls:                      servedInline,
		FakDeferColdTurns:                         sum.DeferColdTurns,
		FakDeferColdCount:                         sum.DeferColdCount,
		FakDeferColdToolNames:                     sum.DeferColdToolNames,
		FakDeferStandDownTurns:                    sum.DeferStandDownTurns,
		FakDeferFinding:                           finding,
	}
}

type debugManagedCacheVars = guardvars.ManagedCacheVars

func managedCacheVars(active bool, provider string, sum AdjudicationSummary) *debugManagedCacheVars {
	if !active && sum.CacheTTLUpgraded == 0 && len(sum.CacheTTLUpgradeReasons) == 0 {
		return nil
	}
	block := &debugManagedCacheVars{
		Active:   active,
		Upgraded: sum.CacheTTLUpgraded,
		Reasons:  sum.CacheTTLUpgradeReasons,
		Wire:     provider,
	}
	block.Inert = active && sum.CacheTTLUpgraded == 0 && !block.WireHasNo1hTTLLever()
	if block.Inert && sum.UpgradeNeverFired() {
		block.Finding = guardvars.FindingUpgradeNeverFired
	}
	return block
}
