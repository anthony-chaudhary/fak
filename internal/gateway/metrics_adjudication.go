package gateway

import (
	"github.com/anthony-chaudhary/fak/internal/cachemeta"
	"github.com/anthony-chaudhary/fak/internal/cacheobs"
	"github.com/anthony-chaudhary/fak/internal/metrics"
)

type AdjudicationSummary struct {
	Total       uint64 `json:"total"`
	Allowed     uint64 `json:"allowed"`
	Denied      uint64 `json:"denied"`
	Transformed uint64 `json:"transformed"`
	Quarantined uint64 `json:"quarantined"`
	Deferred    uint64 `json:"deferred"`
	Escalated   uint64 `json:"escalated"`
	Errored     uint64 `json:"errored"`
	// ByReason maps a deny/quarantine reason code to its count (the forensic "why").
	ByReason                         map[string]uint64         `json:"by_reason,omitempty"`
	CachedPromptTokens               uint64                    `json:"cached_prompt_tokens"`
	CachedTurns                      uint64                    `json:"cached_turns"`
	DeadlineCacheCredit              *DeadlineCacheCreditStats `json:"deadline_cache_credit,omitempty"`
	InputTokens                      uint64                    `json:"input_tokens"`
	OutputTokens                     uint64                    `json:"output_tokens"`
	CacheCreationTokens              uint64                    `json:"cache_creation_tokens"`
	SelfHostedTurns                  uint64                    `json:"self_hosted_turns,omitempty"`
	SelfHostedInputTokens            uint64                    `json:"self_hosted_input_tokens,omitempty"`
	SelfHostedOutputTokens           uint64                    `json:"self_hosted_output_tokens,omitempty"`
	VendorTurns                      uint64                    `json:"vendor_turns,omitempty"`
	VendorInputTokens                uint64                    `json:"vendor_input_tokens,omitempty"`
	VendorOutputTokens               uint64                    `json:"vendor_output_tokens,omitempty"`
	CacheCreationTokensUpgraded      uint64                    `json:"cache_creation_tokens_upgraded,omitempty"`
	CacheCreationTokensTierObserved  uint64                    `json:"cache_creation_tokens_tier_observed,omitempty"`
	CacheCreationTokensHeadOnly      uint64                    `json:"cache_creation_tokens_head_only,omitempty"`
	CacheCreationTokensMessagePrefix uint64                    `json:"cache_creation_tokens_message_prefix,omitempty"`

	CompactionFired           uint64            `json:"compaction_fired"`
	CompactionBailed          uint64            `json:"compaction_bailed"`
	CompactionOff             uint64            `json:"compaction_off"`
	CompactionDroppedTurns    uint64            `json:"compaction_dropped_turns"`
	CompactionRestoredTurns   uint64            `json:"compaction_restored_turns"`
	CompactionShedTokens      uint64            `json:"compaction_shed_tokens"`
	CompactionCacheReadTokens uint64            `json:"compaction_cache_read_tokens"`
	LastCompactionCacheRead   float64           `json:"last_compaction_cache_read"`
	CompactionBailReasons     map[string]uint64 `json:"compaction_bail_reasons,omitempty"`
	CompactionAnchorStarved   uint64            `json:"compaction_anchor_starved"`
	CompactionSolvencyForced  uint64            `json:"compaction_solvency_forced"`
	CompactionBudget          int               `json:"compaction_budget"`

	KVPrefixPromptTokens uint64                     `json:"kv_prefix_prompt_tokens"`
	KVPrefixReusedTokens uint64                     `json:"kv_prefix_reused_tokens"`
	KVPrefixColdCliff    *cacheobs.ColdCliffVerdict `json:"kv_prefix_cold_cliff,omitempty"`

	ToolPruneTurns uint64 `json:"tool_prune_turns"`
	ToolPruneCount uint64 `json:"tool_prune_count"`

	DeferColdTurns        uint64            `json:"defer_cold_turns"`
	DeferColdCount        uint64            `json:"defer_cold_count"`
	DeferColdToolNames    []string          `json:"defer_cold_tool_names,omitempty"`
	DeferColdProposed     uint64            `json:"defer_cold_proposed,omitempty"`
	DeferStandDownTurns   uint64            `json:"defer_stand_down_turns,omitempty"`
	DeferStandDownReasons map[string]uint64 `json:"defer_stand_down_reasons,omitempty"`

	ToolRefTurns     uint64 `json:"tool_ref_turns"`
	ToolRefConverted uint64 `json:"tool_ref_converted"`

	DenyAllStops      uint64 `json:"deny_all_stops"`
	ToolFeedbackTurns uint64 `json:"tool_feedback_turns"`

	CacheTTLUpgraded       uint64            `json:"cache_ttl_upgrades_upgraded"`
	CacheTTLUpgradeReasons map[string]uint64 `json:"cache_ttl_upgrade_reasons,omitempty"`

	E2ELatencySumSeconds float64 `json:"e2e_latency_sum_seconds,omitempty"`
	E2ELatencyCount      uint64  `json:"e2e_latency_count,omitempty"`

	AnchorPlacement *metrics.AnchorRefusalReport `json:"anchor_placement,omitempty"`
}

// adjudicationSummary folds the live operation counters into a verdict roll-up.
func (m *gatewayMetrics) adjudicationSummary() AdjudicationSummary {
	sum := AdjudicationSummary{ByReason: map[string]uint64{}}
	if m == nil {
		return sum
	}
	if cc := m.warmPrefixLedger().stats(); cc != (DeadlineCacheCreditStats{}) {
		sum.DeadlineCacheCredit = &cc
	}
	m.inferenceMu.Lock()
	sum.CachedPromptTokens = m.inferCachedTokens
	sum.CachedTurns = m.inferCachedHits
	sum.InputTokens = m.inferPromptTokens
	sum.OutputTokens = m.inferComplTokens
	sum.SelfHostedTurns = m.inferSelfHostedTurns
	sum.SelfHostedInputTokens = m.inferSelfHostedPromptTokens
	sum.SelfHostedOutputTokens = m.inferSelfHostedComplTokens
	sum.VendorTurns = m.inferVendorTurns
	sum.VendorInputTokens = m.inferVendorPromptTokens
	sum.VendorOutputTokens = m.inferVendorComplTokens
	sum.CacheCreationTokens = m.inferCacheCreationTokens
	sum.CacheCreationTokensUpgraded = m.inferCacheCreationTokensUpgraded
	sum.CacheCreationTokensTierObserved = m.inferCacheCreationTokensTierObserved
	sum.CacheCreationTokensHeadOnly = m.inferCacheCreationTokensHeadOnly
	sum.CacheCreationTokensMessagePrefix = m.inferCacheCreationTokensMessagePrefix
	if m.inferE2EHist != nil {
		sum.E2ELatencySumSeconds = m.inferE2EHist.sum
		sum.E2ELatencyCount = m.inferE2EHist.count
	}
	m.inferenceMu.Unlock()

	comp := m.compactionSnapshotData()
	sum.CompactionFired = comp.attempts["fired"]
	sum.CompactionBailed = comp.attempts["bailed"]
	sum.CompactionOff = comp.attempts["off"]
	sum.CompactionDroppedTurns = comp.dropped
	sum.CompactionRestoredTurns = comp.restored
	sum.CompactionShedTokens = comp.shed
	sum.CompactionCacheReadTokens = comp.cacheReads
	sum.LastCompactionCacheRead = comp.lastCacheRd
	sum.CompactionAnchorStarved = comp.anchorStarved
	sum.CompactionSolvencyForced = comp.solvencyForced
	sum.ToolPruneTurns, sum.ToolPruneCount = m.inboundToolPruneSnapshot()
	sum.DeferColdTurns, sum.DeferColdCount = m.toolDeferSnapshot()
	sum.DeferColdToolNames = m.toolDeferNamesSnapshot()
	sum.DeferColdProposed = m.toolDeferProposedSnapshot()
	sum.DeferStandDownTurns, sum.DeferStandDownReasons = m.toolDeferStandDownSnapshot()
	sum.AnchorPlacement = m.anchorRefusalReport()
	sum.ToolRefTurns, sum.ToolRefConverted = m.toolRefSanitizeSnapshot()
	sum.DenyAllStops, _ = m.denyAllSnapshot()
	sum.ToolFeedbackTurns, _ = m.toolFeedbackSnapshot()
	if len(comp.bailReasons) > 0 || comp.thrashSessions > 0 {
		reasons := make(map[string]uint64, len(comp.bailReasons)+1)
		for k, v := range comp.bailReasons {
			reasons[k] = v
		}
		if comp.thrashSessions > 0 {
			reasons[ReasonCompactionThrash] = comp.thrashSessions
		}
		sum.CompactionBailReasons = reasons
	}
	sum.CacheTTLUpgraded = comp.ttlUpgrades["upgraded"] + comp.ttlUpgrades[cacheTTLUpgradePlacedAndUpgraded]
	ttlReasons := map[string]uint64{}
	for reason, n := range comp.ttlUpgrades {
		if reason != "upgraded" && reason != cacheTTLUpgradePlacedAndUpgraded {
			ttlReasons[reason] = n
		}
	}
	if len(ttlReasons) > 0 {
		sum.CacheTTLUpgradeReasons = ttlReasons
	}
	kv := cacheobs.Default.Snapshot()
	sum.KVPrefixPromptTokens = kv.PromptTokens
	sum.KVPrefixReusedTokens = kv.ReusedTokens
	if cliff := kv.ColdCliff(); cliff.Fired {
		sum.KVPrefixColdCliff = &cliff
	}

	m.mu.Lock()
	defer m.mu.Unlock()
	for key, c := range m.operations {
		n := c.count
		if n == 0 {
			continue
		}
		sum.Total += n
		switch key.verdict {
		case "ALLOW":
			sum.Allowed += n
		case "TRANSFORM":
			sum.Transformed += n
		case "DENY":
			sum.Denied += n
			if key.reason != "" {
				sum.ByReason[key.reason] += n
			}
		case "QUARANTINE":
			sum.Quarantined += n
			if key.reason != "" {
				sum.ByReason[key.reason] += n
			}
		case "DEFER":
			sum.Deferred += n
		case "REQUIRE_WITNESS":
			// Held pending a witness / approval — an escalation, not an error.
			sum.Escalated += n
		default: // a genuine "ERROR", or an unknown future kind: counted, never silently dropped.
			sum.Errored += n
		}
	}
	return sum
}

func providerCacheEvidence(cachedTok uint64) cachemeta.LookupVerdict {
	entry := cachemeta.FromProviderCache(cachemeta.ProviderCache{CachedTokens: int64(cachedTok)})
	return cachemeta.MaterializeVerdict(
		cachemeta.MatProviderPrefix, entry, cachemeta.MaterializationKey{}, cachemeta.QualityEvidence{})
}

func (s AdjudicationSummary) ProviderCacheEvidence() cachemeta.LookupVerdict {
	return providerCacheEvidence(s.CachedPromptTokens)
}
