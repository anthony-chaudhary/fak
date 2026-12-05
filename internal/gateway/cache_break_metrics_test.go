package gateway

import (
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/metrics"
)

func TestCacheBreakMetricsWitnessOnDeliberateBreak(t *testing.T) {
	m := newGatewayMetrics(time.Now())
	m.recordCacheBreak(metrics.CacheBreakToolsetChange, 900)
	m.recordCacheBreak(metrics.CacheBreakToolsetChange, 300)
	m.recordCacheBreak(metrics.CacheBreakProviderQuirk, 120)

	var b strings.Builder
	m.writeCacheBreakMetrics(&b)
	got := b.String()
	for _, want := range []string{
		"# TYPE fak_cache_break_events_total counter",
		"# TYPE fak_cache_break_cost_tokens_total counter",
		`fak_cache_break_events_total{cause="toolset_change"} 2`,
		`fak_cache_break_cost_tokens_total{cause="toolset_change"} 1200`,
		`fak_cache_break_events_total{cause="provider_quirk"} 1`,
		`fak_cache_break_cost_tokens_total{cause="provider_quirk"} 120`,
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("cache-break metrics missing %q:\n%s", want, got)
		}
	}

	if err := m.cacheBreakReport().CheckBudget(metrics.CacheBreakBudget{MaxEvents: 1, MaxCostTokens: 1000}); err == nil {
		t.Fatal("a regressed session did not fail the cache-break budget gate")
	}
}

func TestCacheBreakMetricsCleanZero(t *testing.T) {
	m := newGatewayMetrics(time.Now())
	var b strings.Builder
	m.writeCacheBreakMetrics(&b)
	got := b.String()
	for _, want := range []string{
		"# TYPE fak_cache_break_events_total counter",
		"# TYPE fak_cache_break_cost_tokens_total counter",
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("clean-zero session dropped a family declaration %q:\n%s", want, got)
		}
	}
	if strings.Contains(got, `fak_cache_break_events_total{cause=`) {
		t.Fatalf("clean-zero session emitted a phantom per-cause sample:\n%s", got)
	}
	if err := m.cacheBreakReport().CheckBudget(metrics.CacheBreakBudget{MaxEvents: 0, MaxCostTokens: 0}); err != nil {
		t.Fatalf("clean-zero session failed a zero budget: %v", err)
	}
}

func TestCacheBreakMetricsWiredIntoRenderMetrics(t *testing.T) {
	srv := newTestServer(t)
	if srv.metrics == nil {
		t.Fatal("test server has no metrics sink")
	}
	pre := srv.renderMetrics()
	if !strings.Contains(pre, "# TYPE fak_cache_break_events_total counter") {
		t.Fatalf("cache-break family not declared on the live /metrics surface:\n%s", pre)
	}
	if strings.Contains(pre, `fak_cache_break_events_total{cause=`) {
		t.Fatalf("cache-break family emitted a sample before any break was witnessed:\n%s", pre)
	}

	srv.metrics.recordCacheBreak(metrics.CacheBreakRebuiltPrompt, 512)
	post := srv.renderMetrics()
	for _, want := range []string{
		`fak_cache_break_events_total{cause="rebuilt_prompt"} 1`,
		`fak_cache_break_cost_tokens_total{cause="rebuilt_prompt"} 512`,
	} {
		if !strings.Contains(post, want) {
			t.Fatalf("witnessed break missing from live /metrics %q:\n%s", want, post)
		}
	}
}
