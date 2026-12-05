package gateway

import (
	"strings"
	"testing"
	"time"
)

func TestProviderCacheTelemetryIsPerformanceNotTrust(t *testing.T) {
	m := newGatewayMetrics(time.Now())

	m.observeOperation("proxy_admit", WireVerdict{Kind: "ALLOW"}, nil, time.Millisecond)
	m.observeInference(10, 5, 4096, 0, "end_turn", time.Second)
	m.observeInference(10, 5, 1024, 0, "end_turn", time.Second)

	s := m.adjudicationSummary()

	if s.CachedPromptTokens != 5120 || s.CachedTurns != 2 {
		t.Fatalf("provider cache telemetry not recorded: %d tok / %d turns", s.CachedPromptTokens, s.CachedTurns)
	}
	ev := s.ProviderCacheEvidence()
	if ev.CanServe() {
		t.Fatalf("provider cache must never serve as local trust: %+v", ev)
	}
	if ev.Meta["provider_cache"] != "cost_latency_only" {
		t.Fatalf("provider cache must be marked cost/latency-only telemetry: %+v", ev.Meta)
	}

	if s.Total != 1 || s.Allowed != 1 {
		t.Fatalf("provider cache reuse must not count as a trust verdict: total=%d allowed=%d", s.Total, s.Allowed)
	}

	scrape := renderInference(m)
	if !strings.Contains(scrape, "fak_gateway_provider_cache_local_trust 0\n") {
		t.Fatalf("scrape must export the provider-cache-not-trust invariant as 0:\n%s", scrape)
	}
}

func TestProviderCacheEvidenceHoldsWhenIdle(t *testing.T) {
	m := newGatewayMetrics(time.Now())
	if m.adjudicationSummary().ProviderCacheEvidence().CanServe() {
		t.Fatal("an idle gateway must still classify provider cache as non-serveable")
	}
	if !strings.Contains(renderInference(m), "fak_gateway_provider_cache_local_trust 0\n") {
		t.Fatalf("idle scrape must export the invariant as 0:\n%s", renderInference(m))
	}
}
