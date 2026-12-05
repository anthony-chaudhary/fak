package gateway

import "github.com/anthony-chaudhary/fak/internal/cacheprice"

import (
	"strings"

	"github.com/anthony-chaudhary/fak/internal/vcachegov"
)

const (
	CacheReadMultiplier = cacheprice.ReadMultiplier
	// CacheWrite5mMultiplier is the price of a 5-minute-TTL cache WRITE relative to base input.
	CacheWrite5mMultiplier = cacheprice.Write5mMultiplier
	// CacheWrite1hMultiplier is the price of a 1-hour-TTL cache WRITE relative to base input.
	CacheWrite1hMultiplier = cacheprice.Write1hMultiplier

	// ClaudeOpus48InputPerMTokUSD is the default guarded-Claude base input price.
	ClaudeOpus48InputPerMTokUSD = 5.0
	// ClaudeOpus48OutputPerMTokUSD is the default guarded-Claude base output price.
	ClaudeOpus48OutputPerMTokUSD = 25.0
	// CachePricingSourceAnthropicClaudeOpus48 names the default price source in ledgers.
	CachePricingSourceAnthropicClaudeOpus48 = "default:anthropic/claude-opus-4-8"

	ClaudeFable5InputPerMTokUSD  = 10.0
	ClaudeFable5OutputPerMTokUSD = 50.0
	// CachePricingSourceAnthropicClaudeFable5 names the fable price source in ledgers.
	CachePricingSourceAnthropicClaudeFable5 = "default:anthropic/claude-fable-5"
)

type CacheTTL string

const (
	// CacheTTL5m is the default ephemeral cache tier (5-minute TTL).
	CacheTTL5m CacheTTL = "5m"
	// CacheTTL1h is the extended ephemeral cache tier (1-hour TTL).
	CacheTTL1h CacheTTL = "1h"
)

func (t CacheTTL) WriteMultiplier() float64 {
	if t == CacheTTL1h {
		return CacheWrite1hMultiplier
	}
	return CacheWrite5mMultiplier
}

type CacheUsage struct {
	InputTokens         int
	CacheReadTokens     int
	CacheCreationTokens int
	OutputTokens        int
	WriteTTL            CacheTTL
}

type CachePricing struct {
	InputPerMTokUSD     float64
	OutputPerMTokUSD    float64
	CacheReadMultiplier float64
	// CacheWrite*Multiplier override the static provider tier only when positive.
	CacheWrite5mMultiplier float64
	CacheWrite1hMultiplier float64
}

func DefaultCachePricing(provider, context string) (CachePricing, string, bool) {
	p := strings.ToLower(strings.TrimSpace(provider))
	c := normalizedPricingContext(context)
	switch p {
	case "anthropic", "claude":
		switch c {
		case "claude", "claude.exe", "claude-opus-4-8":
			return CachePricing{
				InputPerMTokUSD:  ClaudeOpus48InputPerMTokUSD,
				OutputPerMTokUSD: ClaudeOpus48OutputPerMTokUSD,
			}, CachePricingSourceAnthropicClaudeOpus48, true
		case "claude-fable-5":
			return CachePricing{
				InputPerMTokUSD:  ClaudeFable5InputPerMTokUSD,
				OutputPerMTokUSD: ClaudeFable5OutputPerMTokUSD,
			}, CachePricingSourceAnthropicClaudeFable5, true
		}
		if strings.Contains(c, "claude-opus-4-8") || strings.Contains(c, "opus-4-8") {
			return CachePricing{
				InputPerMTokUSD:  ClaudeOpus48InputPerMTokUSD,
				OutputPerMTokUSD: ClaudeOpus48OutputPerMTokUSD,
			}, CachePricingSourceAnthropicClaudeOpus48, true
		}
		if strings.Contains(c, "claude-fable-5") || strings.Contains(c, "fable-5") {
			return CachePricing{
				InputPerMTokUSD:  ClaudeFable5InputPerMTokUSD,
				OutputPerMTokUSD: ClaudeFable5OutputPerMTokUSD,
			}, CachePricingSourceAnthropicClaudeFable5, true
		}
	}
	return CachePricing{}, "", false
}

func normalizedPricingContext(context string) string {
	c := strings.ToLower(strings.TrimSpace(context))
	c = strings.ReplaceAll(c, "\\", "/")
	c = strings.TrimRight(c, "/")
	if i := strings.LastIndex(c, "/"); i >= 0 {
		c = c[i+1:]
	}
	return c
}

// perToken converts a per-MTok price to a per-token price.
func perToken(perMTok float64) float64 { return perMTok / 1_000_000 }

func (p CachePricing) writeMultiplier(ttl CacheTTL) float64 {
	if ttl == CacheTTL1h {
		if p.CacheWrite1hMultiplier > 0 {
			return p.CacheWrite1hMultiplier
		}
	} else if p.CacheWrite5mMultiplier > 0 {
		return p.CacheWrite5mMultiplier
	}
	return ttl.WriteMultiplier()
}

func (p CachePricing) CostUSD(u CacheUsage) float64 {
	in := perToken(p.InputPerMTokUSD)
	cost := float64(u.InputTokens) * in
	readMult := p.CacheReadMultiplier
	if readMult <= 0 {
		readMult = CacheReadMultiplier
	}
	cost += float64(u.CacheReadTokens) * in * readMult
	cost += float64(u.CacheCreationTokens) * in * p.writeMultiplier(u.WriteTTL)
	cost += float64(u.OutputTokens) * perToken(p.OutputPerMTokUSD)
	return cost
}

func (p CachePricing) UncachedCostUSD(u CacheUsage) float64 {
	in := perToken(p.InputPerMTokUSD)
	promptTokens := u.InputTokens + u.CacheReadTokens + u.CacheCreationTokens
	return float64(promptTokens)*in + float64(u.OutputTokens)*perToken(p.OutputPerMTokUSD)
}

func (p CachePricing) SavingsUSD(u CacheUsage) float64 {
	return p.UncachedCostUSD(u) - p.CostUSD(u)
}

func (s AdjudicationSummary) ProviderCacheSavingsUSD(inputPerMTokUSD float64) float64 {
	return float64(s.CachedPromptTokens) * perToken(inputPerMTokUSD) * (1 - CacheReadMultiplier)
}

func (s AdjudicationSummary) ProviderCacheNetSavings() vcachegov.TelemetrySavingsProof {
	return vcacheProofFromCountersWithUpgrade(s.InputTokens, s.CachedPromptTokens, s.CacheCreationTokens, s.CacheCreationTokensUpgraded)
}

func (s AdjudicationSummary) MeanTurnLatencySeconds() float64 {
	if s.E2ELatencyCount == 0 {
		return 0
	}
	return s.E2ELatencySumSeconds / float64(s.E2ELatencyCount)
}

type MechanismSavings struct {
	ProviderPromptCacheReadTokenEquiv         float64 `json:"provider_prompt_cache_read_token_equiv"`
	ProviderPromptCacheWritePremiumTokenEquiv float64 `json:"provider_prompt_cache_write_premium_token_equiv"`
	FakCompactionShedTokens                   uint64  `json:"fak_compaction_shed_tokens"`
	FakCompactionCacheReadTokens              uint64  `json:"fak_compaction_cache_read_tokens,omitempty"`
	FakKVPrefixReusedTokens                   uint64  `json:"fak_kv_prefix_reused_tokens"`
	FakVDSOAvoidedCalls                       uint64  `json:"fak_vdso_avoided_calls"`
}

func (s AdjudicationSummary) MechanismSavings() MechanismSavings {
	return MechanismSavings{
		ProviderPromptCacheReadTokenEquiv:         float64(s.CachedPromptTokens) * (1 - CacheReadMultiplier),
		ProviderPromptCacheWritePremiumTokenEquiv: splitCacheCreationPremiumTokenEquiv(s.CacheCreationTokens, s.CacheCreationTokensUpgraded),
		FakCompactionShedTokens:                   s.CompactionShedTokens,
		FakCompactionCacheReadTokens:              s.CompactionCacheReadTokens,
		FakKVPrefixReusedTokens:                   s.KVPrefixReusedTokens,
	}
}

func splitCacheCreationPremiumTokenEquiv(total, upgraded uint64) float64 {
	if upgraded > total {
		upgraded = total
	}
	remainder := total - upgraded
	return float64(upgraded)*(1-CacheWrite1hMultiplier) + float64(remainder)*(1-CacheWrite5mMultiplier)
}

func (m MechanismSavings) ProviderTokenEquiv() float64 {
	return m.ProviderPromptCacheReadTokenEquiv + m.ProviderPromptCacheWritePremiumTokenEquiv
}

func (m MechanismSavings) FakTokenEquiv() float64 {
	return cacheprice.ShedTokenEquiv(m.FakCompactionShedTokens, m.FakCompactionCacheReadTokens) +
		float64(m.FakKVPrefixReusedTokens)
}

// TotalTokenEquiv is the sum of the token-equivalent owner slices.
func (m MechanismSavings) TotalTokenEquiv() float64 {
	return m.ProviderTokenEquiv() + m.FakTokenEquiv()
}

func (m MechanismSavings) HasAnyTokenActivity() bool {
	return m.ProviderPromptCacheReadTokenEquiv != 0 ||
		m.ProviderPromptCacheWritePremiumTokenEquiv != 0 ||
		m.FakCompactionShedTokens != 0 ||
		m.FakKVPrefixReusedTokens != 0
}

func vcacheProofFromCounters(input, read, creation uint64) vcachegov.TelemetrySavingsProof {
	return vcacheProofFromCountersWithUpgrade(input, read, creation, 0)
}

func vcacheProofFromCountersWithUpgrade(input, read, creation, creationUpgraded uint64) vcachegov.TelemetrySavingsProof {
	if creationUpgraded > creation {
		creationUpgraded = creation
	}
	return vcachegov.ProveTelemetrySavings(vcachegov.TelemetrySavingsInput{
		Rows: []vcachegov.TelemetryRow{{
			InputTokens:              float64(input),
			CacheReadInputTokens:     float64(read),
			CacheCreationInputTokens: float64(creation),
			Ephemeral1hInputTokens:   float64(creationUpgraded),
		}},
		ReadMult:    CacheReadMultiplier,
		Write5mMult: CacheWrite5mMultiplier,
		Write1hMult: CacheWrite1hMultiplier,
	})
}
