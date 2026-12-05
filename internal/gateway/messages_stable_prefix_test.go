package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/cachemeta"
)

func runServeRequestChain(s *Server, req *agent.AnthropicMessagesRequest) {
	s.sanitizeAnthropicToolReferences(req) // correctness, every wire
	s.maybeUpgradeAnthropicCacheTTL1H(req) // managed-cache 1h TTL
	s.maybePlanAnthropicRaw(context.Background(), "stable-prefix-witness", req)
	s.compactAnthropicRawWithReason(req, 1000, "stable-prefix-witness") // #555 history compaction
	s.maybeElideAnthropicRaw(req)                                       // oversized tool_result elision
	s.maybeCompactInboundTools(req)                                     // #555 twin: prune floor-denied tool defs
	s.logInboundSystemPrune(s.maybeCompactInboundSystem(req))           // system-block prune + its witness
}

func TestServeRequestChainKeepsAnthropicCacheControlPrefix(t *testing.T) {
	t.Run("elision_fires", func(t *testing.T) {
		req, err := agent.DecodeAnthropicMessagesRequest(elideWireBody(t))
		if err != nil {
			t.Fatalf("decode: %v", err)
		}
		orig := append([]byte(nil), req.Raw...)
		prefixEnd := firstBreakpointMessageEnd(t, orig) // protected prefix = through message[0]'s breakpoint

		s := anthropicPassthroughServer(DefaultCompactHistoryBudget) // large budget → compaction is a no-op here
		s.elideResultBytes = 2048
		s.metrics = newGatewayMetrics(time.Now())

		runServeRequestChain(s, req)

		if bytes.Equal(req.Raw, orig) {
			t.Fatal("expected the chain to shrink the oversized tool_result, got identity")
		}
		if len(req.Raw) >= len(orig) {
			t.Fatalf("expected a shorter body, got %d >= %d", len(req.Raw), len(orig))
		}
		if prefixEnd > len(req.Raw) || !bytes.Equal(orig[:prefixEnd], req.Raw[:prefixEnd]) {
			t.Fatalf("cache_control-protected prefix bytes changed (prefixEnd=%d) — provider reuse would be lost", prefixEnd)
		}
		if _, err := agent.DecodeAnthropicMessagesRequest(req.Raw); err != nil {
			t.Fatalf("body failed to re-decode after the chain: %v", err)
		}
	})

	t.Run("compaction_fires", func(t *testing.T) {
		req, err := agent.DecodeAnthropicMessagesRequest(compactWireBody(t, 20))
		if err != nil {
			t.Fatalf("decode: %v", err)
		}
		orig := append([]byte(nil), req.Raw...)
		split := lastBreakpointMessageEnd(t, orig) // protected prefix = through the last message breakpoint

		s := anthropicPassthroughServer(120) // tight budget → compaction fires
		s.elideResultBytes = 2048            // enabled, but this body carries no tool_result to shrink
		s.metrics = newGatewayMetrics(time.Now())

		runServeRequestChain(s, req)

		if bytes.Equal(req.Raw, orig) {
			t.Fatal("expected the chain to compact a 20-message body at budget=120, got identity")
		}
		if len(req.Raw) >= len(orig) {
			t.Fatalf("expected a shorter body, got %d >= %d", len(req.Raw), len(orig))
		}
		if split > len(req.Raw) || !bytes.Equal(orig[:split], req.Raw[:split]) {
			t.Fatalf("cache_control-protected prefix bytes changed (split=%d) — provider reuse would be lost", split)
		}
		if _, err := agent.DecodeAnthropicMessagesRequest(req.Raw); err != nil {
			t.Fatalf("body failed to re-decode after the chain: %v", err)
		}
	})
}

func TestServeRequestChainKeepsOpenAIStablePrefix(t *testing.T) {
	body := []byte(`{"model":"gpt-4o",` +
		`"messages":[` +
		`{"role":"system","content":"You are a coding agent. These are the stable standing instructions the provider caches positionally, byte-for-byte, every turn."},` +
		`{"role":"user","content":"first question of the session"}` +
		`],` +
		`"tools":[{"type":"function","function":{"name":"read_file","description":"read a file from the repo","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}],` +
		`"max_tokens":1024}`)

	s := &Server{
		planner:              agent.NewMockPlanner("gpt-4o"),
		compactHistoryBudget: 50,
		compactAnchorHead:    true,
		assumeSessionTurns:   DefaultAssumedSessionTurns,
		elideResultBytes:     512,

		toolFloorDenies: func(string) bool { return true }, // "deny every tool" — would prune the whole tools[] on the Anthropic wire
		systemBlockDrop: func(string, string) bool { return true },
		logf:            func(string, ...any) {},
		metrics:         newGatewayMetrics(time.Now()),
	}
	if s.anthropicPassthrough() {
		t.Fatal("mock planner must NOT be an anthropic passthrough — the OpenAI-compatible wire under test")
	}

	req := &agent.AnthropicMessagesRequest{Model: "gpt-4o", Raw: append([]byte(nil), body...)}
	orig := append([]byte(nil), req.Raw...)

	runServeRequestChain(s, req)

	if !bytes.Equal(req.Raw, orig) {
		t.Fatalf("the safety layer rewrote the OpenAI-compatible body off the Anthropic wire — provider reuse would be lost:\nwant %s\ngot  %s", orig, req.Raw)
	}

	before := openAIStableHeadSegments(t, orig)
	after := openAIStableHeadSegments(t, req.Raw)
	d := cachemeta.Diverge(before, after)
	if !d.Identical {
		t.Fatalf("OpenAI stable system+tools head diverged after the transform chain: %+v", d)
	}
	var wantStable int64
	for _, seg := range before {
		wantStable += seg.Tokens
	}
	if d.StableTokens != wantStable {
		t.Fatalf("stable head not fully provider-cacheable after the chain: StableTokens=%d want %d", d.StableTokens, wantStable)
	}
}

func firstBreakpointMessageEnd(t *testing.T, raw []byte) int {
	t.Helper()
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	_, spans, ok := decodeArrayElementsFromTest(t, raw, obj["messages"])
	if !ok || len(spans) == 0 {
		t.Fatal("decodeArrayElements failed")
	}
	return spans[0].end
}

func lastBreakpointMessageEnd(t *testing.T, raw []byte) int {
	t.Helper()
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	elems, spans, ok := decodeArrayElementsFromTest(t, raw, obj["messages"])
	if !ok {
		t.Fatal("decodeArrayElements failed")
	}
	i := lastBreakpointMessageFromTest(elems)
	if i < 0 {
		t.Fatal("fixture sanity: no cache_control breakpoint in messages")
	}
	return spans[i].end
}

func openAIStableHeadSegments(t *testing.T, body []byte) []cachemeta.PromptSegment {
	t.Helper()
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(body, &obj); err != nil {
		t.Fatalf("unmarshal OpenAI body: %v", err)
	}
	var msgs []json.RawMessage
	if err := json.Unmarshal(obj["messages"], &msgs); err != nil || len(msgs) == 0 {
		t.Fatalf("unmarshal messages: %v", err)
	}
	var sys struct {
		Role    string          `json:"role"`
		Content json.RawMessage `json:"content"`
	}
	if err := json.Unmarshal(msgs[0], &sys); err != nil || sys.Role != "system" {
		t.Fatalf("expected messages[0] to be the stable system head, got %s", msgs[0])
	}
	segs := []cachemeta.PromptSegment{{
		Kind:    cachemeta.SegStable,
		Content: append([]byte(nil), sys.Content...),
		Tokens:  int64(len(sys.Content)/4 + 1),
	}}
	if tools := obj["tools"]; len(bytes.TrimSpace(tools)) > 0 {
		segs = append(segs, cachemeta.PromptSegment{
			Kind:    cachemeta.SegToolSchema,
			Content: append([]byte(nil), tools...),
			Tokens:  int64(len(tools)/4 + 1),
		})
	}
	return segs
}
