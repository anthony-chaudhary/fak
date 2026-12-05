package gateway

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func rawClaudeCallerNoCacheControl(t *testing.T, headChars int, userTurn string) []byte {
	t.Helper()
	head := strings.Repeat("You are a careful assistant. Follow the policy exactly. ", 1+headChars/56)
	if len(head) > headChars {
		head = head[:headChars]
	}
	raw, err := json.Marshal(map[string]any{
		"model":      "claude-opus-4-8",
		"max_tokens": 1024,
		"stream":     true,
		"system":     []map[string]any{{"type": "text", "text": head}},
		"messages":   []map[string]any{{"role": "user", "content": userTurn}},
	})
	if err != nil {
		t.Fatalf("marshal raw caller body: %v", err)
	}
	if bytes.Contains(raw, []byte("cache_control")) {
		t.Fatal("fixture sanity: raw caller body must carry NO cache_control")
	}
	return raw
}

func providerCacheAccounting(body []byte, prefixSeenBefore bool) CacheUsage {
	total := int(estimatedTokensFromBytes(len(body)))
	bp := bytes.Index(body, []byte(`"cache_control":{"type":"ephemeral"}`))
	if bp < 0 {
		return CacheUsage{InputTokens: total}
	}
	prefix := int(estimatedTokensFromBytes(bp))
	if prefix > total {
		prefix = total
	}
	tail := total - prefix
	if prefixSeenBefore {
		return CacheUsage{InputTokens: tail, CacheReadTokens: prefix}
	}
	return CacheUsage{InputTokens: tail, CacheCreationTokens: prefix, WriteTTL: CacheTTL5m}
}

func TestFakPlacementUnlocksProviderCacheSavings(t *testing.T) {
	const (
		headChars = 8000 // ~2000-token stable system head (4 chars/token)
		userTurn  = "Please summarize the open incidents and propose next steps for the on-call."
		turns     = 8
	)
	raw := rawClaudeCallerNoCacheControl(t, headChars, userTurn)

	reqOff, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		t.Fatalf("decode (off): %v", err)
	}
	orig := append([]byte(nil), reqOff.Raw...)
	anthropicPassthroughServer(0).maybeCompactAnthropicRaw(reqOff)
	if !bytes.Equal(reqOff.Raw, orig) {
		t.Fatal("lever OFF must forward the raw body byte-for-byte (the no-fak counterfactual)")
	}

	reqOn, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		t.Fatalf("decode (on): %v", err)
	}
	anthropicPassthroughServer(DefaultCompactHistoryBudget).maybeCompactAnthropicRaw(reqOn)
	if bytes.Equal(reqOn.Raw, orig) {
		t.Fatal("fak must place a cache_control breakpoint on the stable head (the body must change)")
	}
	if !bytes.Contains(reqOn.Raw, []byte(`"cache_control":{"type":"ephemeral"}`)) {
		t.Fatalf("fak did not splice an ephemeral cache_control breakpoint:\n%s", reqOn.Raw)
	}
	recovered := bytes.Replace(reqOn.Raw, []byte(`,"cache_control":{"type":"ephemeral"}`), nil, 1)
	if !bytes.Equal(recovered, orig) {
		t.Fatal("placement must only INSERT the breakpoint; the rest of the body must be byte-identical")
	}
	if _, err := agent.DecodeAnthropicMessagesRequest(reqOn.Raw); err != nil {
		t.Fatalf("placed body failed to re-decode as a valid request: %v", err)
	}

	pricing := CachePricing{InputPerMTokUSD: 5, OutputPerMTokUSD: 25} // Opus-4.8 example base rates
	const outputTokens = 200                                          // cancels in the saving; realistic per-turn cost

	var baselineUSD, fakUSD, cumSavingsAfterTurn1 float64
	var offCacheRead, onCacheRead, onCacheCreate int
	for turn := 1; turn <= turns; turn++ {
		seen := turn > 1

		offCacheRead += providerCacheAccounting(reqOff.Raw, seen).CacheReadTokens

		on := providerCacheAccounting(reqOn.Raw, seen)
		on.OutputTokens = outputTokens
		onCacheRead += on.CacheReadTokens
		onCacheCreate += on.CacheCreationTokens
		fakUSD += pricing.CostUSD(on)

		prefix := on.CacheReadTokens + on.CacheCreationTokens
		baseline := CacheUsage{InputTokens: prefix + on.InputTokens, OutputTokens: outputTokens}
		baselineUSD += pricing.CostUSD(baseline)

		if turn == 1 {
			cumSavingsAfterTurn1 = baselineUSD - fakUSD
		}
	}
	savingsUSD := baselineUSD - fakUSD

	if offCacheRead != 0 {
		t.Fatalf("no-fak counterfactual cache_read = %d, want 0 (a raw caller gets no provider cache)", offCacheRead)
	}
	if onCacheRead <= 0 || onCacheCreate <= 0 {
		t.Fatalf("fak arm cache_read=%d create=%d, want both > 0 (placement unlocked the cache)", onCacheRead, onCacheCreate)
	}
	if cumSavingsAfterTurn1 >= 0 {
		t.Fatalf("turn-1 cumulative saving = %.8f, want negative (the one-time write premium)", cumSavingsAfterTurn1)
	}
	if savingsUSD <= 0 {
		t.Fatalf("net saving over %d turns = %.8f, want strictly positive", turns, savingsUSD)
	}

	sum := AdjudicationSummary{
		CachedPromptTokens:  uint64(onCacheRead),
		CacheCreationTokens: uint64(onCacheCreate),
	}
	ms := sum.MechanismSavings()
	if ms.ProviderTokenEquiv() <= 0 {
		t.Fatalf("net fak-unlocked token-equiv = %.2f, want positive", ms.ProviderTokenEquiv())
	}
	tokenEquivUSD := ms.ProviderTokenEquiv() * (pricing.InputPerMTokUSD / 1_000_000)
	if !approx(tokenEquivUSD, savingsUSD) {
		t.Fatalf("token-equiv $ (%.8f) and per-turn $ (%.8f) disagree", tokenEquivUSD, savingsUSD)
	}

	pct := 100.0 * savingsUSD / baselineUSD
	t.Log(strings.TrimSpace(fmt.Sprintf(`
FAK-SPECIFIC PROMPT-CACHE SAVINGS WITNESS (offensive placement #806, Claude/Anthropic path)
  scope         : one caller that sent NO cache_control; %d-turn session; 5m cache tier; Opus-4.8 example rates {$%.0f/$%.0f per MTok}
  placement     : WITNESSED — real Server.maybeCompactAnthropicRaw spliced an ephemeral breakpoint on the stable head, prefix byte-identical
  counterfactual: WITNESSED — same body, lever off => forwarded unchanged; no breakpoint => provider cache_read=0 across all %d turns
  causality     : WITNESSED — cache_read derived from the forwarded bytes: 0 without fak, %d tok with fak (creation %d tok on turn 1)
  magnitude     : MODELED   — shipped CachePricing + published Anthropic 0.1x read / 1.25x write economics, net of the write premium
  ---- economics ----
  baseline (no fak) : $%.6f   (head re-prefilled at full price every turn)
  with fak          : $%.6f
  net saving        : $%.6f  = %.1f%% of the prompt-cache spend over %d turns
  turn-1 saving     : $%.6f  (NEGATIVE — the honest one-time write premium; break-even at turn 2)
  attribution       : provider(read rebate) %.0f + provider(write premium) %.0f = net %.0f token-equiv, 100%% fak-unlocked`,
		turns, pricing.InputPerMTokUSD, pricing.OutputPerMTokUSD, turns,
		onCacheRead, onCacheCreate,
		baselineUSD, fakUSD, savingsUSD, pct, turns, cumSavingsAfterTurn1,
		ms.ProviderPromptCacheReadTokenEquiv, ms.ProviderPromptCacheWritePremiumTokenEquiv, ms.ProviderTokenEquiv())))
}
