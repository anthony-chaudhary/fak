package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/cacheobs"
	"github.com/anthony-chaudhary/fak/internal/compactcohere"
)

func compactWireBody(t *testing.T, nMsgs int) []byte {
	t.Helper()
	type block map[string]any
	msgs := make([]map[string]any, 0, nMsgs)
	msgs = append(msgs, map[string]any{
		"role": "user",
		"content": []block{
			{"type": "text", "text": strings.Repeat("cached early context. ", 20), "cache_control": map[string]any{"type": "ephemeral"}},
		},
	})
	for i := 1; i < nMsgs; i++ {
		role := "user"
		if i%2 == 0 {
			role = "assistant"
		}
		msgs = append(msgs, map[string]any{
			"role":    role,
			"content": []block{{"type": "text", "text": strings.Repeat("conversation turn body. ", 15)}},
		})
	}
	raw, err := json.Marshal(map[string]any{
		"model": "claude-sonnet-4-6", "max_tokens": 1024, "stream": true,
		"system": []block{
			{"type": "text", "text": strings.Repeat("policy. ", 30), "cache_control": map[string]any{"type": "ephemeral"}},
		},
		"messages": msgs,
	})
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	return raw
}

func anthropicPassthroughServer(budget int) *Server {
	return &Server{
		planner:              &agent.HTTPPlanner{Provider: agent.ProviderAnthropic},
		compactHistoryBudget: budget,
		logf:                 func(string, ...any) {},
	}
}

func TestMaybeUpgradeCacheTTL1HGate(t *testing.T) {
	raw := []byte(`{"model":"claude","max_tokens":1024,` +
		`"system":[{"type":"text","text":"stable policy","cache_control":{"type":"ephemeral"}}],` +
		`"messages":[{"role":"user","content":"hi"}]}`)
	reqOff, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		t.Fatalf("decode off: %v", err)
	}
	if anthropicPassthroughServer(1200).maybeUpgradeAnthropicCacheTTL1H(reqOff) {
		t.Fatal("TTL upgrade must be gated off by default")
	}
	if !bytes.Equal(reqOff.Raw, raw) {
		t.Fatal("gated-off TTL upgrade must leave req.Raw unchanged")
	}

	reqOn, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		t.Fatalf("decode on: %v", err)
	}
	s := anthropicPassthroughServer(1200)
	s.cacheTTL1H.Store(true)
	if !s.maybeUpgradeAnthropicCacheTTL1H(reqOn) {
		t.Fatal("TTL upgrade gate should fire on a stable system breakpoint")
	}
	if !bytes.Contains(reqOn.Raw, []byte(`"cache_control":{"type":"ephemeral","ttl":"1h"}`)) {
		t.Fatalf("stable system breakpoint was not upgraded to 1h:\n%s", reqOn.Raw)
	}
	cc := bytes.Index(raw, []byte(`"cache_control"`))
	if cc < 0 {
		t.Fatal("fixture sanity: missing cache_control")
	}
	if !bytes.Equal(raw[:cc], reqOn.Raw[:cc]) {
		t.Fatalf("bytes before cache_control changed:\nraw=%s\nout=%s", raw[:cc], reqOn.Raw[:cc])
	}
}

func TestPrepareServedRequestUnionsExtendedCacheTTLBeta(t *testing.T) {
	raw := []byte(`{"model":"claude","max_tokens":1024,` +
		`"system":[{"type":"text","text":"stable policy","cache_control":{"type":"ephemeral"}}],` +
		`"messages":[{"role":"user","content":"hi"}]}`)
	newReq := func(t *testing.T) *agent.AnthropicMessagesRequest {
		t.Helper()
		req, err := agent.DecodeAnthropicMessagesRequest(raw)
		if err != nil {
			t.Fatalf("decode: %v", err)
		}
		return req
	}
	const inboundBeta = "claude-code-20250219,fine-grained-tool-streaming-2025-05-14"
	inboundReq := func() *http.Request {
		r := httptest.NewRequest("POST", "/v1/messages", nil)
		r.Header.Set("anthropic-beta", inboundBeta)
		return r
	}

	t.Run("upgrade_fires_unions_beta", func(t *testing.T) {
		s := anthropicPassthroughServer(1200)
		s.cacheTTL1H.Store(true)
		s.metrics = newGatewayMetrics(time.Now())

		req := newReq(t)
		prep := s.prepareServedAnthropicRequest(context.Background(), inboundReq(), req, "", servedSessionTurn{})

		if !bytes.Contains(req.Raw, []byte(`"ttl":"1h"`)) {
			t.Fatalf("fixture sanity: TTL upgrade did not fire on a stable breakpoint:\n%s", req.Raw)
		}
		if !strings.Contains(prep.upstreamBeta, extendedCacheTTLBeta) {
			t.Fatalf("upstreamBeta = %q, want it to contain the extended-cache-ttl beta %q (ttl:1h without it is 400'd upstream)", prep.upstreamBeta, extendedCacheTTLBeta)
		}
		for _, want := range []string{"claude-code-20250219", "fine-grained-tool-streaming-2025-05-14"} {
			if !strings.Contains(prep.upstreamBeta, want) {
				t.Errorf("upstreamBeta = %q dropped inbound beta %q — must UNION, not replace", prep.upstreamBeta, want)
			}
		}
	})

	t.Run("no_upgrade_no_beta", func(t *testing.T) {
		s := anthropicPassthroughServer(1200) // cacheTTL1H stays false
		s.metrics = newGatewayMetrics(time.Now())

		req := newReq(t)
		prep := s.prepareServedAnthropicRequest(context.Background(), inboundReq(), req, "", servedSessionTurn{})

		if bytes.Contains(req.Raw, []byte(`"ttl":"1h"`)) {
			t.Fatalf("fixture sanity: TTL upgrade must be gated off when cacheTTL1H is false:\n%s", req.Raw)
		}
		if strings.Contains(prep.upstreamBeta, extendedCacheTTLBeta) {
			t.Fatalf("upstreamBeta = %q must NOT carry the extended-cache-ttl beta when no upgrade fired", prep.upstreamBeta)
		}
	})
}

func TestMaybeUpgradeCacheTTL1HPlacesThenUpgrades(t *testing.T) {
	raw := []byte(`{"model":"claude","max_tokens":1024,` +
		`"system":[{"type":"text","text":"stable policy, no caching hint at all"}],` +
		`"messages":[{"role":"user","content":"hi"}]}`)
	req, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	s := anthropicPassthroughServer(0) // compaction OFF: placement must not depend on it
	s.cacheTTL1H.Store(true)
	s.metrics = newGatewayMetrics(time.Now())

	if !s.maybeUpgradeAnthropicCacheTTL1H(req) {
		t.Fatal("managed-cache ACTIVE must place-then-upgrade a zero-cache_control stable head")
	}
	if !bytes.Contains(req.Raw, []byte(`"cache_control":{"type":"ephemeral","ttl":"1h"}`)) {
		t.Fatalf("system head was not placed+upgraded to 1h:\n%s", req.Raw)
	}
	if n := s.metrics.ttlUpgrades[agent.TTLUpgradeReasonNoStableBreakpoint]; n != 0 {
		t.Fatalf("no_stable_breakpoint must stay flat on the composed path, got %d", n)
	}
	if n := s.metrics.ttlUpgrades[cacheTTLUpgradePlacedAndUpgraded]; n != 1 {
		t.Fatalf("placed_and_upgraded must count the composed attempt, got %d", n)
	}
	if n := s.metrics.ttlUpgrades["upgraded"]; n != 0 {
		t.Fatalf("the composed row must not double-count into upgrade-only, got %d", n)
	}
}

func TestMaybeUpgradeCacheTTL1HVolatileHeadStaysByteSafe(t *testing.T) {
	raw := []byte(`{"model":"claude","max_tokens":1024,` +
		`"tools":[{"name":"run","description":"per-request nonce 11111111-2222-3333-4444-555555555555","input_schema":{"type":"object"}}],` +
		`"system":[{"type":"text","text":"stable policy, no caching hint at all"}],` +
		`"messages":[{"role":"user","content":"hi"}]}`)
	req, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	orig := append([]byte(nil), req.Raw...)
	s := anthropicPassthroughServer(0) // compaction OFF: the composed path must stand on its own
	s.cacheTTL1H.Store(true)           // --managed-cache ACTIVE
	s.metrics = newGatewayMetrics(time.Now())

	if s.maybeUpgradeAnthropicCacheTTL1H(req) {
		t.Fatal("a volatile-only head must NOT upgrade: no byte-stable prefix to secure")
	}
	if !bytes.Equal(req.Raw, orig) {
		t.Fatalf("volatile-head body must be forwarded byte-for-byte unchanged:\n%s", req.Raw)
	}
	if n := s.metrics.placementAttempts[agent.BreakpointReasonVolatileHead]; n != 1 {
		t.Fatalf("the composed placement must witness the volatile_head refusal, got %d", n)
	}
	if n := s.metrics.ttlUpgrades[cacheTTLUpgradePlacedAndUpgraded]; n != 0 {
		t.Fatalf("placed_and_upgraded must stay flat when placement refuses, got %d", n)
	}
	if n := s.metrics.ttlUpgrades[agent.TTLUpgradeReasonNoStableBreakpoint]; n != 1 {
		t.Fatalf("no_stable_breakpoint bail must stay witnessed on the refused path, got %d", n)
	}
}

func TestMaybeCompactOffIsIdentity(t *testing.T) {
	raw := compactWireBody(t, 16)
	req, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	orig := append([]byte(nil), req.Raw...)
	anthropicPassthroughServer(0).maybeCompactAnthropicRaw(req)
	if !bytes.Equal(req.Raw, orig) {
		t.Fatalf("budget 0 must leave req.Raw unchanged")
	}
}

func TestMaybeCompactNonPassthroughIsIdentity(t *testing.T) {
	raw := compactWireBody(t, 16)
	req, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	orig := append([]byte(nil), req.Raw...)
	s := &Server{
		planner:              agent.NewMockPlanner("m"),
		compactHistoryBudget: 50,
		logf:                 func(string, ...any) {},
	}
	if s.anthropicPassthrough() {
		t.Fatal("mock planner must NOT be an anthropic passthrough")
	}
	s.maybeCompactAnthropicRaw(req)
	if !bytes.Equal(req.Raw, orig) {
		t.Fatalf("non-passthrough wire must leave req.Raw unchanged")
	}
}

func TestMaybeCompactOnShortensKeepsPrefix(t *testing.T) {
	raw := compactWireBody(t, 20)
	req, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	orig := append([]byte(nil), req.Raw...)

	var obj map[string]json.RawMessage
	if err := json.Unmarshal(orig, &obj); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	elems, spans, ok := decodeArrayElementsFromTest(t, orig, obj["messages"])
	if !ok {
		t.Fatal("decodeArrayElements failed")
	}
	split := spans[lastBreakpointMessageFromTest(elems)].end

	anthropicPassthroughServer(120).maybeCompactAnthropicRaw(req)

	if bytes.Equal(req.Raw, orig) {
		t.Fatalf("expected compaction with a 20-message body at budget=120, got identity")
	}
	if len(req.Raw) >= len(orig) {
		t.Fatalf("expected a shorter body, got %d >= %d", len(req.Raw), len(orig))
	}
	if split > len(req.Raw) || !bytes.Equal(orig[:split], req.Raw[:split]) {
		t.Fatalf("cache prefix bytes changed (split=%d)", split)
	}
	if _, err := agent.DecodeAnthropicMessagesRequest(req.Raw); err != nil {
		t.Fatalf("compacted body failed to re-decode: %v", err)
	}
}

func sprawlWireBody(t *testing.T, nMsgs, charsPerTurn int) []byte {
	t.Helper()
	type block map[string]any
	msgs := make([]map[string]any, 0, nMsgs)
	msgs = append(msgs, map[string]any{
		"role": "user",
		"content": []block{
			{"type": "text", "text": strings.Repeat("cached early context. ", 20), "cache_control": map[string]any{"type": "ephemeral"}},
		},
	})
	body := strings.Repeat("x", charsPerTurn)
	for i := 1; i < nMsgs; i++ {
		role := "user"
		if i%2 == 0 {
			role = "assistant"
		}
		msgs = append(msgs, map[string]any{
			"role":    role,
			"content": []block{{"type": "text", "text": body}},
		})
	}
	raw, err := json.Marshal(map[string]any{
		"model": "claude-sonnet-4-6", "max_tokens": 1024, "stream": true,
		"system": []block{
			{"type": "text", "text": strings.Repeat("policy. ", 30), "cache_control": map[string]any{"type": "ephemeral"}},
		},
		"messages": msgs,
	})
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	return raw
}

func TestMaybeCompactDefaultBudgetTrigger(t *testing.T) {
	raw := sprawlWireBody(t, 12, 24000)
	req, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	orig := append([]byte(nil), req.Raw...)

	var obj map[string]json.RawMessage
	if err := json.Unmarshal(orig, &obj); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	elems, spans, ok := decodeArrayElementsFromTest(t, orig, obj["messages"])
	if !ok {
		t.Fatal("decodeArrayElements failed")
	}
	split := spans[lastBreakpointMessageFromTest(elems)].end

	anthropicPassthroughServer(DefaultCompactHistoryBudget).maybeCompactAnthropicRaw(req)

	if bytes.Equal(req.Raw, orig) {
		t.Fatalf("a body sprawled past the default budget must compact, got identity")
	}
	if len(req.Raw) >= len(orig) {
		t.Fatalf("expected a shorter body, got %d >= %d", len(req.Raw), len(orig))
	}
	if split > len(req.Raw) || !bytes.Equal(orig[:split], req.Raw[:split]) {
		t.Fatalf("cache prefix bytes changed (split=%d)", split)
	}
	if _, err := agent.DecodeAnthropicMessagesRequest(req.Raw); err != nil {
		t.Fatalf("compacted body failed to re-decode: %v", err)
	}
}

func TestMaybeCompactDefaultBudgetLeavesShortSessionAlone(t *testing.T) {
	raw := compactWireBody(t, 8) // ~8 small turns, far under 48k tokens
	req, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	orig := append([]byte(nil), req.Raw...)
	anthropicPassthroughServer(DefaultCompactHistoryBudget).maybeCompactAnthropicRaw(req)
	if !bytes.Equal(req.Raw, orig) {
		t.Fatalf("a short session under the default budget must be left byte-for-byte unchanged")
	}
}

func TestMaybeCompactAppliesM2SystemAnchorRewrite(t *testing.T) {
	rawA := []byte(`{"model":"m","max_tokens":1,` +
		`"system":[{"type":"text","text":"trace 11111111-2222-3333-4444-555555555555"},{"type":"text","text":"stable policy"}],` +
		`"messages":[{"role":"user","content":"one"},{"role":"assistant","content":"two"},{"role":"user","content":"three"}]}`)
	rawB := []byte(`{"model":"m","max_tokens":1,` +
		`"system":[{"type":"text","text":"trace aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"},{"type":"text","text":"stable policy"}],` +
		`"messages":[{"role":"user","content":"one"},{"role":"assistant","content":"two"},{"role":"user","content":"three"}]}`)
	reqA, err := agent.DecodeAnthropicMessagesRequest(rawA)
	if err != nil {
		t.Fatalf("decode A: %v", err)
	}
	reqB, err := agent.DecodeAnthropicMessagesRequest(rawB)
	if err != nil {
		t.Fatalf("decode B: %v", err)
	}

	anthropicPassthroughServer(DefaultCompactHistoryBudget).maybeCompactAnthropicRaw(reqA)
	anthropicPassthroughServer(DefaultCompactHistoryBudget).maybeCompactAnthropicRaw(reqB)

	if bytes.Equal(reqA.Raw, rawA) {
		t.Fatal("gateway preflight left volatile-before-stable system anchor unchanged")
	}
	if !bytes.Contains(reqA.Raw, []byte(`"text":"stable policy","cache_control":{"type":"ephemeral"}`)) {
		t.Fatalf("gateway preflight did not place the breakpoint on the stable system block:\n%s", reqA.Raw)
	}
	if bytes.Contains(reqA.Raw, []byte(`555555555555","cache_control"`)) {
		t.Fatalf("gateway preflight cached the volatile UUID block:\n%s", reqA.Raw)
	}
	if !bytes.Equal(systemCachePrefixFromTest(t, reqA.Raw), systemCachePrefixFromTest(t, reqB.Raw)) {
		t.Fatalf("gateway M2 rewrite did not make the forwarded cache prefix stable:\nA=%s\nB=%s", systemCachePrefixFromTest(t, reqA.Raw), systemCachePrefixFromTest(t, reqB.Raw))
	}
	if _, err := agent.DecodeAnthropicMessagesRequest(reqA.Raw); err != nil {
		t.Fatalf("rewritten gateway body A failed to decode: %v", err)
	}
	if _, err := agent.DecodeAnthropicMessagesRequest(reqB.Raw); err != nil {
		t.Fatalf("rewritten gateway body B failed to decode: %v", err)
	}
}

func decodeArrayElementsFromTest(t *testing.T, raw []byte, msgs json.RawMessage) ([]json.RawMessage, []elementSpanT, bool) {
	t.Helper()
	base := bytes.Index(raw, msgs)
	if base < 0 {
		return nil, nil, false
	}
	dec := json.NewDecoder(bytes.NewReader(msgs))
	if tok, err := dec.Token(); err != nil {
		return nil, nil, false
	} else if d, ok := tok.(json.Delim); !ok || d != '[' {
		return nil, nil, false
	}
	var elems []json.RawMessage
	var spans []elementSpanT
	for dec.More() {
		start := int(dec.InputOffset())
		for start < len(msgs) && (msgs[start] == ' ' || msgs[start] == ',' || msgs[start] == '\n' || msgs[start] == '\t' || msgs[start] == '\r') {
			start++
		}
		var el json.RawMessage
		if err := dec.Decode(&el); err != nil {
			return nil, nil, false
		}
		elems = append(elems, el)
		spans = append(spans, elementSpanT{start: base + start, end: base + int(dec.InputOffset())})
	}
	return elems, spans, true
}

type elementSpanT struct{ start, end int }

func lastBreakpointMessageFromTest(elems []json.RawMessage) int {
	last := -1
	for i, el := range elems {
		var m struct {
			Content json.RawMessage `json:"content"`
		}
		if json.Unmarshal(el, &m) != nil {
			continue
		}
		var blocks []map[string]json.RawMessage
		if json.Unmarshal(m.Content, &blocks) != nil {
			continue
		}
		for _, b := range blocks {
			if _, ok := b["cache_control"]; ok {
				last = i
			}
		}
	}
	return last
}

func systemCachePrefixFromTest(t *testing.T, raw []byte) []byte {
	t.Helper()
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil {
		t.Fatalf("unmarshal rewritten body: %v", err)
	}
	elems, spans, ok := decodeArrayElementsFromTest(t, raw, obj["system"])
	if !ok {
		t.Fatal("decode system elements failed")
	}
	for i, el := range elems {
		if bytes.Contains(el, []byte("cache_control")) {
			return raw[:spans[i].end]
		}
	}
	t.Fatal("no system cache_control block found")
	return nil
}

func TestSpliceMaxTokensPreservesPrefix(t *testing.T) {
	raw := []byte(`{"model":"claude","max_tokens":1024,"system":[{"type":"text","text":"sys","cache_control":{"type":"ephemeral"}}],"messages":[{"role":"user","content":"hi"}]}`)
	out, ok := spliceMaxTokens(raw, 64)
	if !ok {
		t.Fatalf("spliceMaxTokens returned ok=false on a valid body")
	}
	if !bytes.Contains(out, []byte(`"max_tokens":64`)) {
		t.Fatalf("max_tokens not capped to 64: %s", out)
	}
	if !bytes.HasPrefix(out, []byte(`{"model":"claude","max_tokens":`)) {
		t.Fatalf("top-level key order changed (cache prefix would bust): %s", out)
	}
	if !bytes.Contains(out, []byte(`"system":[{"type":"text","text":"sys","cache_control":{"type":"ephemeral"}}]`)) {
		t.Fatalf("system/cache_control bytes changed: %s", out)
	}
	if _, ok := spliceMaxTokens([]byte(`{"model":"c","messages":[]}`), 64); ok {
		t.Fatalf("expected ok=false when max_tokens is absent")
	}
}

func headOrderedWireBody(t *testing.T, nMsgs, recentBpBack int) []byte {
	t.Helper()
	type block map[string]any
	recentBpIdx := nMsgs - 1 - recentBpBack
	msgs := make([]map[string]any, 0, nMsgs)
	for i := 0; i < nMsgs; i++ {
		role := "user"
		if i%2 == 1 {
			role = "assistant"
		}
		blk := block{"type": "text", "text": strings.Repeat("conversation turn body words. ", 12)}
		if i == recentBpIdx {
			blk["cache_control"] = map[string]any{"type": "ephemeral"}
		}
		msgs = append(msgs, map[string]any{"role": role, "content": []block{blk}})
	}
	ordered := struct {
		Model     string           `json:"model"`
		MaxTokens int              `json:"max_tokens"`
		System    []block          `json:"system"`
		Messages  []map[string]any `json:"messages"`
	}{
		Model:     "claude-sonnet-4-6",
		MaxTokens: 1024,
		System: []block{
			{"type": "text", "text": "You are a coding agent."},
			{"type": "text", "text": strings.Repeat("policy text. ", 40), "cache_control": map[string]any{"type": "ephemeral"}},
		},
		Messages: msgs,
	}
	raw, err := json.Marshal(ordered)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	return raw
}

func TestFakCompactionShedNetSavingOnClaudeCodePath(t *testing.T) {
	t.Cleanup(swapCacheObserver(cacheobs.New()))
	body := headOrderedWireBody(t, 120, 2)

	fireSrv := anthropicPassthroughServer(1200)
	fireSrv.compactAnchorHead = true
	fireSrv.metrics = newGatewayMetrics(time.Now())
	now := time.Now()
	fireSrv.metrics.observeHarnessCoherence("long-session", now.Add(-2*compactcohere.DefaultProviderCacheTTL), "", false, "", false, false, 0, 0, 0)

	reqFire, err := agent.DecodeAnthropicMessagesRequest(body)
	if err != nil {
		t.Fatalf("decode fire body: %v", err)
	}
	origLen := len(reqFire.Raw)
	fired, reason := fireSrv.compactAnthropicRawWithReason(reqFire, 0, "long-session")
	if !fired || reason != "" {
		t.Fatalf("head-anchored compaction must fire on the observed-cold Claude Code body, got fired=%v reason=%q", fired, reason)
	}
	if len(reqFire.Raw) >= origLen {
		t.Fatalf("a fire must shrink the forwarded body, got %d (in %d)", len(reqFire.Raw), origLen)
	}
	if _, err := agent.DecodeAnthropicMessagesRequest(reqFire.Raw); err != nil {
		t.Fatalf("compacted body failed to re-decode: %v", err)
	}

	sum := fireSrv.metrics.adjudicationSummary()
	if sum.CompactionShedTokens == 0 {
		t.Fatal("a fired compaction must record a nonzero WITNESSED shed on the live summary")
	}
	mech := sum.MechanismSavings()
	if mech.FakCompactionShedTokens != sum.CompactionShedTokens {
		t.Fatalf("compaction shed must attribute to owner=fak: got %d, summary %d", mech.FakCompactionShedTokens, sum.CompactionShedTokens)
	}
	pricing := CachePricing{InputPerMTokUSD: ClaudeOpus48InputPerMTokUSD, OutputPerMTokUSD: ClaudeOpus48OutputPerMTokUSD}
	fakTokenEquiv := mech.FakTokenEquiv()
	fakSavingUSD := fakTokenEquiv * perToken(pricing.InputPerMTokUSD)
	if fakSavingUSD <= 0 {
		t.Fatalf("fak-authored compaction saving must be positive, got $%.6f", fakSavingUSD)
	}

	baseSrv := anthropicPassthroughServer(1200) // compactAnchorHead stays false (the default)
	baseSrv.metrics = newGatewayMetrics(time.Now())
	baseSrv.metrics.observeHarnessCoherence("long-session", now.Add(-2*compactcohere.DefaultProviderCacheTTL), "", false, "", false, false, 0, 0, 0)
	reqBase, err := agent.DecodeAnthropicMessagesRequest(body)
	if err != nil {
		t.Fatalf("decode base body: %v", err)
	}
	origBase := append([]byte(nil), reqBase.Raw...)
	baseFired, _ := baseSrv.compactAnthropicRawWithReason(reqBase, 0, "long-session")
	if baseFired {
		t.Fatal("the firstBP default must stay dormant (anchor-starved) on this Claude Code body — the #1407 baseline")
	}
	if !bytes.Equal(reqBase.Raw, origBase) {
		t.Fatal("a dormant firstBP default must forward the body byte-for-byte")
	}
	baseMech := baseSrv.metrics.adjudicationSummary().MechanismSavings()
	baseSavingUSD := baseMech.FakTokenEquiv() * perToken(pricing.InputPerMTokUSD)
	if baseSavingUSD != 0 {
		t.Fatalf("the firstBP-default counterfactual must save $0 of fak-authored value, got $%.6f", baseSavingUSD)
	}

	t.Logf("FAK-AUTHORED COMPACTION-SHED SAVINGS WITNESS (#1407 head-anchored, flagship `fak guard -- claude` path)")
	t.Logf("  scope         : real Claude-Code-shaped body (system head marks its OWN cache_control + a recent message breakpoint); 120-turn session; observed-cold long-session trace; Opus-4.8 example input rate {$%.0f/MTok}", pricing.InputPerMTokUSD)
	t.Logf("  fire          : WITNESSED — real Server.compactAnthropicRawWithReason head-anchored fire, forwarded body %d→%d bytes, re-decodes clean, cached prefix byte-identical", origLen, len(reqFire.Raw))
	t.Logf("  counterfactual: WITNESSED — same body on the firstBP default (compactAnchorHead off) stays dormant (anchor-starved, #1407) → forwarded byte-for-byte → $0 fak saving")
	t.Logf("  attribution   : STRUCTURAL — compaction-shed is owner=fak (the provider re-bills the un-cached conversation middle every turn; only fak sheds it)")
	t.Logf("  magnitude     : MODELED   — shipped gateway.CachePricing at the base input rate, the same model+rate the offensive-placement witness uses")
	t.Logf("  ---- economics ----")
	t.Logf("  fak shed          : %d tok (WITNESSED, owner=fak, off the live adjudication summary)", sum.CompactionShedTokens)
	t.Logf("  fak saving        : $%.6f  (head-anchored long session)", fakSavingUSD)
	t.Logf("  firstBP baseline  : $%.6f  (the #1407 anchor-starved dormancy this fixes)", baseSavingUSD)
	t.Logf("  net fak-authored  : $%.6f  = 100%% fak-attributed (the provider never sheds the middle)", fakSavingUSD-baseSavingUSD)
}

func TestMaybeCompactAnchorHeadDormantWithoutTurnsLeft(t *testing.T) {
	raw := headOrderedWireBody(t, 120, 2)
	req, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	orig := append([]byte(nil), req.Raw...)

	s := anthropicPassthroughServer(1200)
	s.compactAnchorHead = true
	fired, reason := s.compactAnthropicRawWithReason(req, 0, "")
	if fired {
		t.Fatalf("head anchor with no turns-left horizon must NOT fire, got fired=true reason=%q", reason)
	}
	if reason != agent.CompactReasonBurstUnprofitable {
		t.Fatalf("reason=%q, want %q (bail must name the economics gate, not just stay silent)", reason, agent.CompactReasonBurstUnprofitable)
	}
	if !bytes.Equal(req.Raw, orig) {
		t.Fatalf("a burst_unprofitable bail must leave req.Raw byte-identical")
	}
}

func TestMaybeCompactAnchorHeadBreakEvenKeepsWarmSpanWhenUnprofitable(t *testing.T) {
	raw := headOrderedWireBody(t, 120, 2)
	req, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	orig := append([]byte(nil), req.Raw...)

	s := anthropicPassthroughServer(2400)
	s.compactAnchorHead = true
	fired, reason := s.compactAnthropicRawWithReason(req, 1, "")
	if fired {
		t.Fatalf("head anchor with a too-short break-even horizon must NOT fire, got fired=true reason=%q", reason)
	}
	if reason != agent.CompactReasonBurstUnprofitable {
		t.Fatalf("reason=%q, want %q", reason, agent.CompactReasonBurstUnprofitable)
	}
	if !bytes.Equal(req.Raw, orig) {
		t.Fatal("unprofitable cache-burst gate must retain the warm span byte-for-byte")
	}
}

func TestMaybeCompactAnchorHeadFiresWithTurnsLeft(t *testing.T) {
	raw := headOrderedWireBody(t, 120, 2)
	req, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	orig := append([]byte(nil), req.Raw...)

	var obj map[string]json.RawMessage
	if err := json.Unmarshal(orig, &obj); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	_, spans, ok := decodeArrayElementsFromTest(t, orig, obj["messages"])
	if !ok {
		t.Fatal("decodeArrayElements failed")
	}
	headEnd := spans[0].start // verbatim head region a head-anchored fire must preserve

	def := anthropicPassthroughServer(1200)
	if fired, reason := def.compactAnthropicRawWithReason(req, 1000, ""); fired || reason != agent.CompactReasonUnderBudget {
		t.Fatalf("default anchor must stay dormant (under_budget) even with turnsLeft supplied (it only gates head mode); got fired=%v reason=%q", fired, reason)
	}
	if !bytes.Equal(req.Raw, orig) {
		t.Fatalf("default-anchor dormant bail must leave req.Raw unchanged")
	}

	head := anthropicPassthroughServer(1200)
	head.compactAnchorHead = true
	fired, reason := head.compactAnthropicRawWithReason(req, 1000, "")
	if !fired || reason != "" {
		t.Fatalf("head anchor with a paying turns-left horizon must FIRE, got fired=%v reason=%q", fired, reason)
	}
	if bytes.Equal(req.Raw, orig) || len(req.Raw) >= len(orig) {
		t.Fatalf("a head-anchored fire must shrink the body, got %d (in %d)", len(req.Raw), len(orig))
	}
	if headEnd > len(req.Raw) || !bytes.Equal(orig[:headEnd], req.Raw[:headEnd]) {
		t.Fatalf("head-anchored fire changed the stable head bytes [0,%d) — would burst the dominant cache", headEnd)
	}
	if _, err := agent.DecodeAnthropicMessagesRequest(req.Raw); err != nil {
		t.Fatalf("head-anchored body failed to decode: %v", err)
	}
}

func TestMaybeCompactAnchorHeadFiresOnObservedColdTrace(t *testing.T) {
	s := anthropicPassthroughServer(1200)
	s.compactAnchorHead = true
	s.metrics = newGatewayMetrics(time.Now())

	now := time.Now()
	s.metrics.observeHarnessCoherence("trace-cold", now.Add(-2*compactcohere.DefaultProviderCacheTTL), "", false, "", false, false, 0, 0, 0)
	s.metrics.observeHarnessCoherence("trace-warm", now, "", false, "", false, false, 0, 0, 0)

	reqWarm, err := agent.DecodeAnthropicMessagesRequest(headOrderedWireBody(t, 120, 2))
	if err != nil {
		t.Fatalf("decode warm: %v", err)
	}
	origWarm := append([]byte(nil), reqWarm.Raw...)
	if fired, reason := s.compactAnthropicRawWithReason(reqWarm, 0, "trace-warm"); fired || reason != agent.CompactReasonBurstUnprofitable {
		t.Fatalf("warm trace with no horizon must bail burst_unprofitable, got fired=%v reason=%q", fired, reason)
	}
	if !bytes.Equal(reqWarm.Raw, origWarm) {
		t.Fatal("warm-trace bail must leave req.Raw byte-identical")
	}

	reqCold, err := agent.DecodeAnthropicMessagesRequest(headOrderedWireBody(t, 120, 2))
	if err != nil {
		t.Fatalf("decode cold: %v", err)
	}
	origCold := append([]byte(nil), reqCold.Raw...)
	fired, reason := s.compactAnthropicRawWithReason(reqCold, 0, "trace-cold")
	if !fired || reason != "" {
		t.Fatalf("provably-cold trace must fire horizon-free, got fired=%v reason=%q", fired, reason)
	}
	if bytes.Equal(reqCold.Raw, origCold) || len(reqCold.Raw) >= len(origCold) {
		t.Fatalf("a cold fire must shrink the body, got %d (in %d)", len(reqCold.Raw), len(origCold))
	}
	if _, err := agent.DecodeAnthropicMessagesRequest(reqCold.Raw); err != nil {
		t.Fatalf("cold-fired body failed to decode: %v", err)
	}

	reqNew, err := agent.DecodeAnthropicMessagesRequest(headOrderedWireBody(t, 120, 2))
	if err != nil {
		t.Fatalf("decode new: %v", err)
	}
	if fired, reason := s.compactAnthropicRawWithReason(reqNew, 0, "trace-never-seen"); fired || reason != agent.CompactReasonBurstUnprofitable {
		t.Fatalf("an unseen trace must never read as cold, got fired=%v reason=%q", fired, reason)
	}
}

func TestMaybeCompactAnchorHeadFiresOnAssumedSessionPrior(t *testing.T) {
	s := anthropicPassthroughServer(1200)
	s.compactAnchorHead = true
	s.assumeSessionTurns = 100
	s.metrics = newGatewayMetrics(time.Now())
	req, err := agent.DecodeAnthropicMessagesRequest(headOrderedWireBody(t, 120, 2))
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	orig := append([]byte(nil), req.Raw...)
	fired, reason := s.compactAnthropicRawWithReason(req, 0, "trace-fresh")
	if !fired || reason != "" {
		t.Fatalf("warm un-budgeted session must fire on the assumed-session prior, got fired=%v reason=%q", fired, reason)
	}
	if bytes.Equal(req.Raw, orig) || len(req.Raw) >= len(orig) {
		t.Fatalf("a prior-driven fire must shrink the body, got %d (in %d)", len(req.Raw), len(orig))
	}
	if _, err := agent.DecodeAnthropicMessagesRequest(req.Raw); err != nil {
		t.Fatalf("prior-fired body failed to decode: %v", err)
	}
}

func TestMaybeCompactAnchorHeadPriorRefusesLateInAssumedSession(t *testing.T) {
	s := anthropicPassthroughServer(1200)
	s.compactAnchorHead = true
	s.assumeSessionTurns = 100
	s.metrics = newGatewayMetrics(time.Now())
	now := time.Now()
	for i := 0; i < 99; i++ {
		s.metrics.observeHarnessCoherence("trace-deep", now, "", false, "", false, false, 0, 0, 0)
	}
	req, err := agent.DecodeAnthropicMessagesRequest(headOrderedWireBody(t, 120, 2))
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	orig := append([]byte(nil), req.Raw...)
	if fired, reason := s.compactAnthropicRawWithReason(req, 0, "trace-deep"); fired || reason != agent.CompactReasonBurstUnprofitable {
		t.Fatalf("deep in a presumed session the burst must not repay, got fired=%v reason=%q", fired, reason)
	}
	if !bytes.Equal(req.Raw, orig) {
		t.Fatal("a late-session bail must leave req.Raw byte-identical")
	}
}

func TestMaybeCompactAnchorHeadPriorDisabledPreservesConservativeBail(t *testing.T) {
	s := anthropicPassthroughServer(1200)
	s.compactAnchorHead = true
	s.assumeSessionTurns = 0 // prior OFF
	s.metrics = newGatewayMetrics(time.Now())
	req, err := agent.DecodeAnthropicMessagesRequest(headOrderedWireBody(t, 120, 2))
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	orig := append([]byte(nil), req.Raw...)
	if fired, reason := s.compactAnthropicRawWithReason(req, 0, "trace-fresh"); fired || reason != agent.CompactReasonBurstUnprofitable {
		t.Fatalf("with the prior disabled a warm session must bail burst_unprofitable, got fired=%v reason=%q", fired, reason)
	}
	if !bytes.Equal(req.Raw, orig) {
		t.Fatal("prior-disabled bail must leave req.Raw byte-identical")
	}
}

func TestMaybeCompactAnchorHeadBoundedTurnsLeftBeatsPrior(t *testing.T) {
	s := anthropicPassthroughServer(1200)
	s.compactAnchorHead = true
	s.assumeSessionTurns = DefaultAssumedSessionTurns
	s.metrics = newGatewayMetrics(time.Now())
	now := time.Now()
	for i := 0; i < 99; i++ { // deep enough that the prior alone would refuse
		s.metrics.observeHarnessCoherence("trace-deep", now, "", false, "", false, false, 0, 0, 0)
	}
	req, err := agent.DecodeAnthropicMessagesRequest(headOrderedWireBody(t, 120, 2))
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	orig := append([]byte(nil), req.Raw...)
	fired, reason := s.compactAnthropicRawWithReason(req, 1000, "trace-deep")
	if !fired || reason != "" {
		t.Fatalf("a wired bounded horizon must win over the prior, got fired=%v reason=%q", fired, reason)
	}
	if bytes.Equal(req.Raw, orig) || len(req.Raw) >= len(orig) {
		t.Fatalf("a bounded-horizon fire must shrink the body, got %d (in %d)", len(req.Raw), len(orig))
	}
}

func TestServedTurnCountIncrementsPerFold(t *testing.T) {
	m := newGatewayMetrics(time.Now())
	now := time.Now()
	const k = 7
	for i := 0; i < k; i++ {
		m.observeHarnessCoherence("t", now, "", false, "", false, false, 0, 0, 0)
	}
	if got := m.servedTurnCount("t"); got != k {
		t.Fatalf("servedTurnCount=%d, want %d", got, k)
	}
	if got := m.servedTurnCount("unseen"); got != 0 {
		t.Fatalf("unseen trace servedTurnCount=%d, want 0", got)
	}
	var nilM *gatewayMetrics
	if got := nilM.servedTurnCount("t"); got != 0 {
		t.Fatalf("nil-metrics servedTurnCount=%d, want 0", got)
	}
}

func TestManagedCacheMessagePrefixUpgradeAndCreationAttribution(t *testing.T) {
	s := anthropicPassthroughServer(0)
	s.cacheTTL1H.Store(true)
	s.metrics = newGatewayMetrics(time.Now())
	req, err := agent.DecodeAnthropicMessagesRequest([]byte(`{"model":"claude-test","system":[{"type":"text","text":"head","cache_control":{"type":"ephemeral"}}],"messages":[{"role":"user","content":[{"type":"text","text":"stable history","cache_control":{"type":"ephemeral"}}]}],"max_tokens":64}`))
	if err != nil {
		t.Fatal(err)
	}
	upgraded, messagePrefix := s.maybeUpgradeAnthropicCacheTTL1HScoped(req)
	if !upgraded || !messagePrefix {
		t.Fatalf("upgrade = %v, message prefix = %v; want true/true", upgraded, messagePrefix)
	}
	s.noteCtxValueTTL1hScope("trace-message", messagePrefix)
	s.metrics.recordCacheCreationTierSplit(1200, s.ttl1hActiveFor("trace-message"), s.ttl1hMessagePrefixFor("trace-message"))

	s.noteCtxValueTTL1hScope("trace-head", false)
	s.metrics.recordCacheCreationTierSplit(300, s.ttl1hActiveFor("trace-head"), s.ttl1hMessagePrefixFor("trace-head"))
	summary := s.metrics.adjudicationSummary()
	if summary.CacheCreationTokensMessagePrefix != 1200 || summary.CacheCreationTokensHeadOnly != 300 {
		t.Fatalf("creation split = message %d head %d, want 1200/300", summary.CacheCreationTokensMessagePrefix, summary.CacheCreationTokensHeadOnly)
	}
	if summary.CacheCreationTokensUpgraded != 1500 {
		t.Fatalf("upgraded total = %d, want 1500", summary.CacheCreationTokensUpgraded)
	}
}

func TestCacheCreationSpanLabel(t *testing.T) {
	for _, tc := range []struct {
		tokens  int
		up, msg bool
		want    string
	}{
		{0, true, true, "none"},
		{10, false, false, "head_5m"},
		{10, true, false, "head_1h"},
		{10, true, true, "message_prefix_1h"},
	} {
		if got := cacheCreationSpanLabel(tc.tokens, tc.up, tc.msg); got != tc.want {
			t.Errorf("label(%d,%v,%v) = %q, want %q", tc.tokens, tc.up, tc.msg, got, tc.want)
		}
	}
}

func TestManagedCacheHeadOnlyEnvironmentAblation(t *testing.T) {
	t.Setenv("FAK_ABLATE_TTL_1H_HEAD_ONLY", "1")
	s := anthropicPassthroughServer(0)
	s.cacheTTL1H.Store(true)
	req, err := agent.DecodeAnthropicMessagesRequest([]byte(`{"model":"claude-test","system":[{"type":"text","text":"head","cache_control":{"type":"ephemeral"}}],"messages":[{"role":"user","content":[{"type":"text","text":"history","cache_control":{"type":"ephemeral"}}]}],"max_tokens":64}`))
	if err != nil {
		t.Fatal(err)
	}
	upgraded, messagePrefix := s.maybeUpgradeAnthropicCacheTTL1HScoped(req)
	if !upgraded || messagePrefix {
		t.Fatalf("head-only ablation = upgraded %v message %v, want true/false", upgraded, messagePrefix)
	}
	if got := bytes.Count(req.Raw, []byte(`"ttl":"1h"`)); got != 1 {
		t.Fatalf("1h count = %d, want head only: %s", got, req.Raw)
	}
}
