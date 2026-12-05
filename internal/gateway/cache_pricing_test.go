package gateway

import (
	"math"
	"testing"
)

const eps = 1e-12

func approx(a, b float64) bool { return math.Abs(a-b) <= eps }

func TestCacheTTLWriteMultiplier(t *testing.T) {
	cases := []struct {
		ttl  CacheTTL
		want float64
	}{
		{CacheTTL5m, CacheWrite5mMultiplier},
		{CacheTTL1h, CacheWrite1hMultiplier},
		{"", CacheWrite5mMultiplier},    // unset → default (cheaper) tier
		{"30m", CacheWrite5mMultiplier}, // unknown → default, never free
	}
	for _, c := range cases {
		if got := c.ttl.WriteMultiplier(); !approx(got, c.want) {
			t.Errorf("CacheTTL(%q).WriteMultiplier() = %v, want %v", c.ttl, got, c.want)
		}
	}
	if CacheReadMultiplier != 0.1 || CacheWrite5mMultiplier != 1.25 || CacheWrite1hMultiplier != 2.0 {
		t.Fatalf("cache multipliers drifted: read=%v write5m=%v write1h=%v",
			CacheReadMultiplier, CacheWrite5mMultiplier, CacheWrite1hMultiplier)
	}
}

func TestCostUSD(t *testing.T) {
	p := CachePricing{InputPerMTokUSD: 5, OutputPerMTokUSD: 25}
	u := CacheUsage{
		InputTokens:         1_000_000, // 1.0× → $5
		CacheReadTokens:     1_000_000, // 0.1× → $0.50
		CacheCreationTokens: 1_000_000, // 1.25× (5m default) → $6.25
		OutputTokens:        1_000_000, // output → $25
		WriteTTL:            CacheTTL5m,
	}
	if got := p.CostUSD(u); !approx(got, 36.75) {
		t.Errorf("CostUSD = %v, want 36.75", got)
	}
	u.WriteTTL = CacheTTL1h
	if got := p.CostUSD(u); !approx(got, 40.50) {
		t.Errorf("CostUSD(1h) = %v, want 40.50", got)
	}
}

func TestUncachedCostUSD(t *testing.T) {
	p := CachePricing{InputPerMTokUSD: 5, OutputPerMTokUSD: 25}
	u := CacheUsage{InputTokens: 1_000_000, CacheReadTokens: 1_000_000, CacheCreationTokens: 1_000_000, OutputTokens: 1_000_000}
	if got := p.UncachedCostUSD(u); !approx(got, 40) {
		t.Errorf("UncachedCostUSD = %v, want 40", got)
	}
}

func TestSavingsReadOnlyIsPositive(t *testing.T) {
	p := CachePricing{InputPerMTokUSD: 5, OutputPerMTokUSD: 25}
	u := CacheUsage{InputTokens: 0, CacheReadTokens: 1_000_000, OutputTokens: 100}
	if got := p.SavingsUSD(u); !approx(got, 4.50) {
		t.Errorf("SavingsUSD(read-only) = %v, want 4.50", got)
	}
}

func TestSavingsColdWriteIsNegative(t *testing.T) {
	p := CachePricing{InputPerMTokUSD: 5, OutputPerMTokUSD: 25}
	u := CacheUsage{CacheCreationTokens: 1_000_000, WriteTTL: CacheTTL5m, OutputTokens: 100}
	if got := p.SavingsUSD(u); !approx(got, -1.25) {
		t.Errorf("SavingsUSD(cold write) = %v, want -1.25", got)
	}
	u.WriteTTL = CacheTTL1h
	if got := p.SavingsUSD(u); !approx(got, -5) {
		t.Errorf("SavingsUSD(cold write, 1h) = %v, want -5", got)
	}
}

func TestSavingsEqualsDifference(t *testing.T) {
	p := CachePricing{InputPerMTokUSD: 3, OutputPerMTokUSD: 15} // Sonnet-4.6-shaped
	u := CacheUsage{InputTokens: 400, CacheReadTokens: 9_000, CacheCreationTokens: 600, OutputTokens: 1_234, WriteTTL: CacheTTL1h}
	if got, want := p.SavingsUSD(u), p.UncachedCostUSD(u)-p.CostUSD(u); !approx(got, want) {
		t.Errorf("SavingsUSD = %v, want UncachedCostUSD−CostUSD = %v", got, want)
	}
	u2 := u
	u2.OutputTokens *= 2
	if !approx(p.SavingsUSD(u), p.SavingsUSD(u2)) {
		t.Errorf("SavingsUSD changed with output tokens: %v vs %v", p.SavingsUSD(u), p.SavingsUSD(u2))
	}
}

func TestProviderCacheSavingsUSD(t *testing.T) {
	s := AdjudicationSummary{CachedPromptTokens: 2_000_000}
	if got := s.ProviderCacheSavingsUSD(5); !approx(got, 9) {
		t.Errorf("ProviderCacheSavingsUSD = %v, want 9", got)
	}
	if got := (AdjudicationSummary{}).ProviderCacheSavingsUSD(5); got != 0 {
		t.Errorf("ProviderCacheSavingsUSD(zero) = %v, want 0", got)
	}
}

func TestCostUSDZeroUsageIsZeroCost(t *testing.T) {
	p := CachePricing{InputPerMTokUSD: 5, OutputPerMTokUSD: 25}
	var u CacheUsage
	if got := p.CostUSD(u); got != 0 {
		t.Errorf("CostUSD(zero usage) = %v, want 0", got)
	}
	if got := p.UncachedCostUSD(u); got != 0 {
		t.Errorf("UncachedCostUSD(zero usage) = %v, want 0", got)
	}
	if got := p.SavingsUSD(u); got != 0 {
		t.Errorf("SavingsUSD(zero usage) = %v, want 0", got)
	}
}

func TestCostUSDNegativeTokensMirrorsPositive(t *testing.T) {
	p := CachePricing{InputPerMTokUSD: 5, OutputPerMTokUSD: 25}
	cases := []CacheUsage{
		{InputTokens: 1_000_000},
		{CacheReadTokens: 1_000_000},
		{CacheCreationTokens: 1_000_000, WriteTTL: CacheTTL1h},
	}
	for _, pos := range cases {
		neg := pos
		neg.InputTokens, neg.CacheReadTokens, neg.CacheCreationTokens =
			-neg.InputTokens, -neg.CacheReadTokens, -neg.CacheCreationTokens
		if got, want := p.CostUSD(neg), -p.CostUSD(pos); !approx(got, want) {
			t.Errorf("CostUSD(%+v) = %v, want %v (negation of the positive case)", neg, got, want)
		}
	}
}

func TestCostUSDLargeCountsStayWithinRelativeError(t *testing.T) {
	const tokens = 1_000_000_000_000 // 1e12, three orders below the float64 exact-integer ceiling
	p := CachePricing{InputPerMTokUSD: 5, OutputPerMTokUSD: 25}
	u := CacheUsage{InputTokens: tokens, CacheReadTokens: tokens, CacheCreationTokens: tokens, OutputTokens: tokens, WriteTTL: CacheTTL5m}
	want := float64(tokens) * (5.0/1e6*1 + 5.0/1e6*CacheReadMultiplier + 5.0/1e6*CacheWrite5mMultiplier + 25.0/1e6)
	got := p.CostUSD(u)
	if relErr := math.Abs(got-want) / want; relErr > 1e-9 {
		t.Errorf("CostUSD(1e12 tokens) = %v, want %v (relative error %.3e > 1e-9)", got, want, relErr)
	}
}

func TestProviderCacheSavingsUSDNearUint64MaxStaysFinite(t *testing.T) {
	s := AdjudicationSummary{CachedPromptTokens: ^uint64(0) - 1}
	got := s.ProviderCacheSavingsUSD(5)
	if math.IsNaN(got) || math.IsInf(got, 0) {
		t.Fatalf("ProviderCacheSavingsUSD(near-max uint64) = %v, want a finite number", got)
	}
	if got <= 0 {
		t.Fatalf("ProviderCacheSavingsUSD(near-max uint64) = %v, want > 0", got)
	}
}

func TestDefaultCachePricingResolvesKnownModels(t *testing.T) {
	cases := []struct {
		name            string
		provider, ctx   string
		wantOK          bool
		wantIn, wantOut float64
		wantSource      string
	}{
		{"opus bare", "anthropic", "claude-opus-4-8", true, ClaudeOpus48InputPerMTokUSD, ClaudeOpus48OutputPerMTokUSD, CachePricingSourceAnthropicClaudeOpus48},
		{"opus via claude binary", "anthropic", "claude", true, ClaudeOpus48InputPerMTokUSD, ClaudeOpus48OutputPerMTokUSD, CachePricingSourceAnthropicClaudeOpus48},
		{"fable bare", "anthropic", "claude-fable-5", true, ClaudeFable5InputPerMTokUSD, ClaudeFable5OutputPerMTokUSD, CachePricingSourceAnthropicClaudeFable5},
		{"fable via session path tail", "anthropic", "/home/run/sessions/claude-fable-5", true, ClaudeFable5InputPerMTokUSD, ClaudeFable5OutputPerMTokUSD, CachePricingSourceAnthropicClaudeFable5},
		{"fable via claude provider alias", "claude", "claude-fable-5", true, ClaudeFable5InputPerMTokUSD, ClaudeFable5OutputPerMTokUSD, CachePricingSourceAnthropicClaudeFable5},
		{"unknown model is a fail-closed miss", "anthropic", "some-unlisted-model", false, 0, 0, ""},
		{"unknown provider is a fail-closed miss", "openai", "codex", false, 0, 0, ""},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			p, source, ok := DefaultCachePricing(c.provider, c.ctx)
			if ok != c.wantOK {
				t.Fatalf("DefaultCachePricing(%q,%q) ok = %v, want %v", c.provider, c.ctx, ok, c.wantOK)
			}
			if !c.wantOK {
				return
			}
			if !approx(p.InputPerMTokUSD, c.wantIn) || !approx(p.OutputPerMTokUSD, c.wantOut) {
				t.Errorf("DefaultCachePricing(%q,%q) = {in:%v out:%v}, want {in:%v out:%v}",
					c.provider, c.ctx, p.InputPerMTokUSD, p.OutputPerMTokUSD, c.wantIn, c.wantOut)
			}
			if source != c.wantSource {
				t.Errorf("DefaultCachePricing(%q,%q) source = %q, want %q", c.provider, c.ctx, source, c.wantSource)
			}
		})
	}
	if ClaudeFable5InputPerMTokUSD <= ClaudeOpus48InputPerMTokUSD || ClaudeFable5OutputPerMTokUSD <= ClaudeOpus48OutputPerMTokUSD {
		t.Fatalf("fable pricing (%v/%v) must exceed opus (%v/%v)",
			ClaudeFable5InputPerMTokUSD, ClaudeFable5OutputPerMTokUSD, ClaudeOpus48InputPerMTokUSD, ClaudeOpus48OutputPerMTokUSD)
	}
}

func TestMechanismSavingsSumsOwnersAndMechanisms(t *testing.T) {
	s := AdjudicationSummary{
		CachedPromptTokens:   1000, // provider read rebate = 900 token-equiv
		CacheCreationTokens:  200,  // provider write premium = -50 token-equiv
		CompactionShedTokens: 300,
		KVPrefixReusedTokens: 400,
	}
	m := s.MechanismSavings()
	m.FakVDSOAvoidedCalls = 7

	if !approx(m.ProviderPromptCacheReadTokenEquiv, 900) {
		t.Fatalf("provider read rebate = %v, want 900", m.ProviderPromptCacheReadTokenEquiv)
	}
	if !approx(m.ProviderPromptCacheWritePremiumTokenEquiv, -50) {
		t.Fatalf("provider write premium = %v, want -50", m.ProviderPromptCacheWritePremiumTokenEquiv)
	}
	if !approx(m.ProviderTokenEquiv(), 850) {
		t.Fatalf("provider net = %v, want 850", m.ProviderTokenEquiv())
	}
	if !approx(m.FakTokenEquiv(), 700) {
		t.Fatalf("fak token-equiv = %v, want compaction+kv = 700", m.FakTokenEquiv())
	}
	if !approx(m.TotalTokenEquiv(), 1550) {
		t.Fatalf("total token-equiv = %v, want provider+fak = 1550", m.TotalTokenEquiv())
	}
	if m.FakVDSOAvoidedCalls != 7 {
		t.Fatalf("vdso avoided calls = %d, want 7", m.FakVDSOAvoidedCalls)
	}
}

// fak-realized) keeps its full 1.0x marginal. Booking warm shed at 1.0x was the ~10x
func TestFakTokenEquivWarmShedPricedAtMarginal(t *testing.T) {
	warm := AdjudicationSummary{
		CompactionShedTokens:      1000,
		CompactionCacheReadTokens: 5000, // >0 => at least one warm fire this session
		KVPrefixReusedTokens:      400,
	}.MechanismSavings()
	if want := 1000*CacheReadMultiplier + 400; !approx(warm.FakTokenEquiv(), want) {
		t.Fatalf("warm fak token-equiv = %v, want shed*0.1 + kv = %v", warm.FakTokenEquiv(), want)
	}
	cold := AdjudicationSummary{
		CompactionShedTokens: 1000,
		KVPrefixReusedTokens: 400,
	}.MechanismSavings()
	if !approx(cold.FakTokenEquiv(), 1400) {
		t.Fatalf("cold fak token-equiv = %v, want shed*1.0 + kv = 1400", cold.FakTokenEquiv())
	}
	if warm.FakTokenEquiv() >= cold.FakTokenEquiv() {
		t.Fatalf("warm %v must be < cold %v", warm.FakTokenEquiv(), cold.FakTokenEquiv())
	}
}

func TestFakTokenEquivBlendsWarmCold(t *testing.T) {
	sliver := AdjudicationSummary{
		CompactionShedTokens:      30_000,
		CompactionCacheReadTokens: 1,
	}.MechanismSavings()
	if want := 1*CacheReadMultiplier + 29_999.0; !approx(sliver.FakTokenEquiv(), want) {
		t.Fatalf("cold-sliver fak token-equiv = %v, want warm1*0.1 + cold29999 = %v", sliver.FakTokenEquiv(), want)
	}
	if sliver.FakTokenEquiv() < 29_000 {
		t.Fatalf("cold-sliver value %v collapsed toward the binary 0.1x floor (~3000) — the undercount is back", sliver.FakTokenEquiv())
	}

	mid := AdjudicationSummary{
		CompactionShedTokens:      1000,
		CompactionCacheReadTokens: 400,
		KVPrefixReusedTokens:      100,
	}.MechanismSavings()
	if want := 400*CacheReadMultiplier + 600.0 + 100.0; !approx(mid.FakTokenEquiv(), want) {
		t.Fatalf("blended fak token-equiv = %v, want warm400*0.1 + cold600 + kv100 = %v", mid.FakTokenEquiv(), want)
	}

	var prev float64 = 1e18
	for _, cr := range []uint64{0, 250, 500, 750, 1000, 5000} {
		v := AdjudicationSummary{CompactionShedTokens: 1000, CompactionCacheReadTokens: cr}.MechanismSavings().FakTokenEquiv()
		if v > prev {
			t.Fatalf("FakTokenEquiv rose from %v to %v as cache_read grew to %d — must be monotone non-increasing", prev, v, cr)
		}
		prev = v
	}
}

func TestFakShareCollapsesUnderWarmShedDiscount(t *testing.T) {
	const (
		cachedRead = 100_000 // provider cache_reads this session -> 90_000 read-rebate token-equiv
		shed       = 30_000  // compaction shed on WARM fires
	)
	warm := AdjudicationSummary{
		CachedPromptTokens:        cachedRead,
		CompactionShedTokens:      shed,
		CompactionCacheReadTokens: shed,
	}.MechanismSavings()

	correctedShare := 100 * warm.FakTokenEquiv() / warm.TotalTokenEquiv()

	grossFakTeq := float64(shed) * 1.0
	grossShare := 100 * grossFakTeq / (warm.ProviderTokenEquiv() + grossFakTeq)

	if grossShare <= 20 {
		t.Fatalf("gross (full-input) fak share = %.2f%%, want the >20%% over-credit the audit found", grossShare)
	}
	if correctedShare >= 5 {
		t.Fatalf("corrected (marginal) fak share = %.2f%%, want the honest few-percent (<5%%)", correctedShare)
	}
	if factor := grossShare / correctedShare; factor < 7.0 {
		t.Fatalf("warm-traffic overstatement factor = %.2fx, want >= 7x (audit found 7.7x-10x)", factor)
	}
}

func TestMechanismSavingsWritePremiumAttributesUpgradedTokensAt1h(t *testing.T) {
	allUpgraded := AdjudicationSummary{CacheCreationTokens: 1000, CacheCreationTokensUpgraded: 1000}
	if got := allUpgraded.MechanismSavings().ProviderPromptCacheWritePremiumTokenEquiv; !approx(got, -1000) {
		t.Fatalf("all-upgraded write premium = %v, want -1000 (2.0x tier)", got)
	}

	halfUpgraded := AdjudicationSummary{CacheCreationTokens: 1000, CacheCreationTokensUpgraded: 500}
	if got := halfUpgraded.MechanismSavings().ProviderPromptCacheWritePremiumTokenEquiv; !approx(got, -625) {
		t.Fatalf("half-upgraded write premium = %v, want -625 (blended 2.0x/1.25x)", got)
	}

	unattributed := AdjudicationSummary{CacheCreationTokens: 1000}
	if got := unattributed.MechanismSavings().ProviderPromptCacheWritePremiumTokenEquiv; !approx(got, -250) {
		t.Fatalf("unattributed write premium = %v, want -250 (flat 5m convention unchanged)", got)
	}
}

func TestProviderCacheNetSavingsPricesUpgradedCreationAt1h(t *testing.T) {
	s := AdjudicationSummary{CacheCreationTokens: 1000, CacheCreationTokensUpgraded: 1000, CachedPromptTokens: 10000}
	proof := s.ProviderCacheNetSavings()
	if !approx(proof.Ephemeral1hInputTokens, 1000) {
		t.Fatalf("Ephemeral1hInputTokens = %v, want 1000 (all creation tokens attributed to 1h)", proof.Ephemeral1hInputTokens)
	}
	if !approx(proof.Ephemeral5mInputTokens, 0) {
		t.Fatalf("Ephemeral5mInputTokens = %v, want 0", proof.Ephemeral5mInputTokens)
	}
}
