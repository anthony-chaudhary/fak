package gateway

import (
	"bytes"
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

const realisticTranscriptBody = `{"model":"claude-sonnet-4-6","max_tokens":8192,"stream":true,` +
	`"system":[` +
	`{"type":"text","text":"You are Claude Code, Anthropic's official CLI for Claude."},` +
	`{"type":"text","text":"Today's date is 2026-07-10. The user's OS is darwin. The working dir is a local project checkout."},` +
	`{"type":"text","text":"# Project context\nThis repo builds the fak gateway. Follow the house style.","cache_control":{"type":"ephemeral"}}` +
	`],` +
	`"tools":[` +
	`{"name":"Bash","description":"Run a shell command.","input_schema":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}},` +
	`{"name":"Read","description":"Read a file.","input_schema":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}` +
	`],` +
	`"messages":[` +
	`{"role":"user","content":[{"type":"text","text":"List the go files in cmd."}]},` +
	`{"role":"assistant","content":[{"type":"tool_use","id":"toolu_stableid01","name":"Bash","input":{"command":"ls cmd"}}]},` +
	`{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_stableid01","content":"main.go\nvcache.go"}]},` +
	`{"role":"user","content":[{"type":"text","text":"Now open main.go."}]}` +
	`]}`

const rawClientTranscriptBody = `{"model":"claude-sonnet-4-6","max_tokens":4096,"stream":true,` +
	`"system":[` +
	`{"type":"text","text":"You are a helpful assistant embedded in a build tool."},` +
	`{"type":"text","text":"# Repo policy\nPrefer small, reviewable diffs. Never invent APIs."}` +
	`],` +
	`"messages":[{"role":"user","content":[{"type":"text","text":"Summarize the repo."}]}]}`

const inboundClientBetas = "claude-code-20250219,fine-grained-tool-streaming-2025-05-14"

func inboundTranscriptRequest() *http.Request {
	r := httptest.NewRequest("POST", "/v1/messages", nil)
	r.Header.Set("anthropic-beta", inboundClientBetas)
	return r
}

func TestManagedCacheSelfCheckRealisticTranscript_UpgradesLastSystemBlock(t *testing.T) {
	raw := []byte(realisticTranscriptBody)
	req, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		t.Fatalf("fixture must decode as a valid Anthropic request: %v", err)
	}

	s := anthropicPassthroughServer(0) // compaction OFF: isolate the managed-cache transform
	s.cacheTTL1H.Store(true)           // --managed-cache ACTIVE
	s.metrics = newGatewayMetrics(time.Now())

	prep := s.prepareServedAnthropicRequest(context.Background(), inboundTranscriptRequest(), req, "", servedSessionTurn{})

	if !bytes.Contains(req.Raw, []byte(`"cache_control":{"type":"ephemeral","ttl":"1h"}`)) {
		t.Fatalf("managed cache did not upgrade the stable-head breakpoint to 1h on a realistic body:\n%s", req.Raw)
	}
	if n := bytes.Count(req.Raw, []byte(`"cache_control"`)); n != 1 {
		t.Fatalf("expected exactly one cache_control after upgrade, got %d:\n%s", n, req.Raw)
	}

	cc := bytes.Index(raw, []byte(`"cache_control"`))
	if cc < 0 {
		t.Fatal("fixture sanity: input is missing the stable-head cache_control")
	}
	if !bytes.Equal(raw[:cc], req.Raw[:cc]) {
		t.Fatalf("bytes before the upgraded breakpoint changed — cached prefix not preserved:\nin =%s\nout=%s", raw[:cc], req.Raw[:cc])
	}

	if !strings.Contains(prep.upstreamBeta, extendedCacheTTLBeta) {
		t.Fatalf("upstreamBeta = %q must union the extended-cache-ttl beta (ttl:1h without it is 400'd upstream)", prep.upstreamBeta)
	}
	for _, want := range []string{"claude-code-20250219", "fine-grained-tool-streaming-2025-05-14"} {
		if !strings.Contains(prep.upstreamBeta, want) {
			t.Errorf("upstreamBeta = %q dropped inbound beta %q — must UNION, not replace", prep.upstreamBeta, want)
		}
	}

	for _, want := range []string{`"tool_use_id":"toolu_stableid01"`, `"text":"Now open main.go."`} {
		if !bytes.Contains(req.Raw, []byte(want)) {
			t.Errorf("forwarded body dropped conversation content %q — managed cache must not touch messages", want)
		}
	}

	if _, err := agent.DecodeAnthropicMessagesRequest(req.Raw); err != nil {
		t.Fatalf("forwarded body no longer decodes after the upgrade: %v", err)
	}

	if n := s.metrics.ttlUpgrades["upgraded"]; n != 1 {
		t.Fatalf("expected the outcome counter to witness exactly one 'upgraded', got %d", n)
	}
	if n := s.metrics.ttlUpgrades[agent.TTLUpgradeReasonNoStableBreakpoint]; n != 0 {
		t.Fatalf("no_stable_breakpoint must stay flat on a body that shipped a breakpoint, got %d", n)
	}
}

func TestManagedCacheSelfCheckRealisticTranscript_OffIsByteIdentity(t *testing.T) {
	raw := []byte(realisticTranscriptBody)
	req, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	orig := append([]byte(nil), req.Raw...)

	s := anthropicPassthroughServer(0) // cacheTTL1H stays false → lever OFF
	s.metrics = newGatewayMetrics(time.Now())

	prep := s.prepareServedAnthropicRequest(context.Background(), inboundTranscriptRequest(), req, "", servedSessionTurn{})

	if !bytes.Equal(req.Raw, orig) {
		t.Fatalf("managed cache OFF must forward the body byte-for-byte unchanged:\nin =%s\nout=%s", orig, req.Raw)
	}
	if strings.Contains(prep.upstreamBeta, extendedCacheTTLBeta) {
		t.Fatalf("managed cache OFF must not add the extended-cache-ttl beta, got upstreamBeta = %q", prep.upstreamBeta)
	}
}

func TestManagedCacheSelfCheckRawClient_PlacesThenUpgrades(t *testing.T) {
	raw := []byte(rawClientTranscriptBody)
	req, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	if bytes.Contains(raw, []byte(`"cache_control"`)) {
		t.Fatal("fixture sanity: the raw-client body must carry NO cache_control")
	}

	s := anthropicPassthroughServer(0) // compaction OFF and vcacheAnchor OFF: the composed
	s.cacheTTL1H.Store(true)           // place-then-upgrade path must stand on its own.
	s.metrics = newGatewayMetrics(time.Now())

	prep := s.prepareServedAnthropicRequest(context.Background(), inboundTranscriptRequest(), req, "", servedSessionTurn{})

	if !bytes.Contains(req.Raw, []byte(`"cache_control":{"type":"ephemeral","ttl":"1h"}`)) {
		t.Fatalf("raw-client body did not get a 1h breakpoint placed+upgraded on its stable head:\n%s", req.Raw)
	}
	if !strings.Contains(prep.upstreamBeta, extendedCacheTTLBeta) {
		t.Fatalf("upstreamBeta = %q must union the extended-cache-ttl beta after a place-then-upgrade", prep.upstreamBeta)
	}
	if _, err := agent.DecodeAnthropicMessagesRequest(req.Raw); err != nil {
		t.Fatalf("forwarded body no longer decodes after place-then-upgrade: %v", err)
	}
	if n := s.metrics.ttlUpgrades[cacheTTLUpgradePlacedAndUpgraded]; n != 1 {
		t.Fatalf("expected exactly one placed_and_upgraded outcome, got %d", n)
	}
	if n := s.metrics.ttlUpgrades[agent.TTLUpgradeReasonNoStableBreakpoint]; n != 0 {
		t.Fatalf("no_stable_breakpoint must stay flat on the composed path, got %d", n)
	}
}
