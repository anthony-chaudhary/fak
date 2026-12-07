package gateway

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func TestWireOtelGenAISemconvInProviderSpan(t *testing.T) {
	var mu sync.Mutex
	var body string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b := make([]byte, 8192)
		n, _ := r.Body.Read(b)
		mu.Lock()
		body = string(b[:n])
		mu.Unlock()
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	exp, err := newOTLPExporter(srv.URL, 8, time.Second)
	if err != nil {
		t.Fatalf("newOTLPExporter: %v", err)
	}
	defer exp.close(context.Background())

	ctx := providerSpanContext(context.Background(), exp)
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, "https://api.example.com/v1/chat/completions", nil)
	req.Header.Set(traceparentHeader, "00-0123456789abcdef0123456789abcdef-0123456789abcdef-01")
	done := agent.BeginProviderCall(req)
	done(http.StatusOK, nil)
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		mu.Lock()
		got := body
		mu.Unlock()
		if got != "" {
			if !strings.Contains(got, "gen_ai.operation.name") || !strings.Contains(got, "api.example.com") {
				t.Fatalf("missing GenAI semconv attributes in %s", got)
			}
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("timed out waiting for OTLP export")
}

func TestWireTensorfoldScorerGated(t *testing.T) {
	t.Setenv("FAK_GATEWAY_TENSORFOLD_SCORER", "1")
	t.Cleanup(func() { InstallDecisionsScorer(nil) })

	srv, err := New(Config{})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer srv.Close()

	req := httptest.NewRequest(http.MethodPost, "/v1/decisions", strings.NewReader(`{"prompt_format_version":1,"temperature":1.0,"prompt":"pick","options":[{"id":"a"},{"id":"b"}]}`))
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", rec.Code, rec.Body.String())
	}
}

func TestWirePrefillTokenBudgetGated(t *testing.T) {
	t.Setenv("FAK_GATEWAY_PREFILL_BUDGET", "1")
	p := admissionPolicyFromEnv(DefaultAdmissionPolicy())
	if p.PrefillTokenBudget <= 0 {
		t.Fatalf("PrefillTokenBudget = %d, want > 0", p.PrefillTokenBudget)
	}
}

func TestWireStickyPrefixRouteGated(t *testing.T) {
	t.Setenv("FAK_GATEWAY_STICKY_PREFIX_ROUTE", "1")
	s1 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(http.StatusOK) }))
	defer s1.Close()
	s2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(http.StatusOK) }))
	defer s2.Close()

	srv, err := New(Config{BaseURL: s1.URL, ReplicaBaseURLs: []string{s2.URL}, Model: "m"})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer srv.Close()
	if srv.fleetRouter == nil || srv.fleetRouter.policy == nil {
		t.Fatal("expected fleetRouter policy to be wired")
	}
}

func TestWireCacheAwareRoutingGated(t *testing.T) {
	t.Setenv("FAK_GATEWAY_CACHE_AWARE_ROUTING", "1")
	s1 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(http.StatusOK) }))
	defer s1.Close()
	s2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(http.StatusOK) }))
	defer s2.Close()

	p, err := newProxyPlanner(Config{Model: "m"}, "m", []string{s1.URL, s2.URL})
	if err != nil {
		t.Fatalf("newProxyPlanner: %v", err)
	}
	rr, ok := p.(*ReplicaDispatch)
	if !ok || rr.policy == nil {
		t.Fatal("expected CacheAwareRouting policy on ReplicaDispatch")
	}
}

func TestWireMixedTierChainCreditGated(t *testing.T) {
	t.Setenv("FAK_GATEWAY_MIXED_TIER_CHAIN_CREDIT", "1")
	idx := NewPrefixResidencyIndex(8)
	idx.Ingest(KVCacheEvent{Worker: "w1", Prefix: []string{"b1", "b2"}, Op: ResidentAdd})
	pol := NewCacheAwarePolicy(idx, SkewThreshold{}).WithTierWeightedOverlap(true, DefaultTierWeights())
	c := pol.TierContribution("w1", []string{"b1", "b2"}, nil)
	if c.Credit <= 0 {
		t.Fatalf("Credit = %v, want > 0", c.Credit)
	}
}

func TestWireChannelSplitGated(t *testing.T) {
	t.Setenv("FAK_GATEWAY_CHANNEL_SPLIT", "1")
	srv, err := New(Config{})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer srv.Close()
	if srv.channelSplit == nil {
		t.Fatal("expected channelSplit to be wired")
	}
}

func TestWireOTLPBacklogSenderGated(t *testing.T) {
	t.Setenv("FAK_GATEWAY_OTLP_BACKLOG", "1")
	exp, err := newOTLPExporter("http://127.0.0.1:0", 1, time.Second)
	if err != nil {
		t.Fatalf("newOTLPExporter: %v", err)
	}
	defer exp.close(context.Background())
	if exp.backlog == nil {
		t.Fatal("expected OTLP backlog sender to be wired")
	}
}

func TestWireServingHistQuantilesGated(t *testing.T) {
	render := func(t *testing.T, envVal string) string {
		t.Helper()
		t.Setenv("FAK_GATEWAY_SERVING_QUANTILES", envVal)
		srv, err := New(Config{})
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		defer srv.Close()

		em := NewServingScrapeEmitter(ServingMetricLabels{Worker: "w1", Engine: "vllm", Model: "m"})
		if err := em.IngestPrometheus("vllm:time_to_first_token_seconds_bucket{le=\"0.1\"} 5\nvllm:time_to_first_token_seconds_bucket{le=\"1.0\"} 10\nvllm:time_to_first_token_seconds_bucket{le=\"+Inf\"} 10\nvllm:time_to_first_token_seconds_count 10\n"); err != nil {
			t.Fatalf("IngestPrometheus: %v", err)
		}
		srv.SetServingMetricsEmitters(em)
		var b strings.Builder
		srv.writeServingMetricsWithStats(&b, inferenceSnapshot{}, agent.KVMemoryStats{}, false)
		return b.String()
	}

	if out := render(t, ""); !strings.Contains(out, "fak_serving_time_to_first_token_quantile_seconds") {
		t.Fatalf("expected default-on quantile metric in:\n%s", out)
	}
	if out := render(t, "1"); !strings.Contains(out, "fak_serving_time_to_first_token_quantile_seconds") {
		t.Fatalf("expected explicit-on quantile metric in:\n%s", out)
	}
	for _, off := range []string{"0", "false", "no", "off"} {
		if out := render(t, off); strings.Contains(out, "fak_serving_time_to_first_token_quantile_seconds") {
			t.Fatalf("expected opt-out=%q to omit quantile metric in:\n%s", off, out)
		}
	}
}

func TestWireResolveServerMetricsDefaultOn(t *testing.T) {
	em := NewServingScrapeEmitter(ServingMetricLabels{Worker: "w1", Engine: "vllm", Model: "m"})
	if err := em.IngestPrometheus("vllm:kv_cache_usage_perc 0.42\n"); err != nil {
		t.Fatalf("IngestPrometheus: %v", err)
	}
	res := em.ResolvedMetrics()
	if got, ok := res[ServerMetricKVCacheUsage]; !ok || got.Value != 0.42 {
		t.Fatalf("ResolvedMetrics = %+v", res)
	}
}

func TestWireDiscoverMetricsEndpointDefaultOn(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("vllm:num_requests_running 2\n"))
	}))
	defer srv.Close()
	t.Setenv("FAK_GATEWAY_METRICS_ENDPOINT", srv.URL)
	em := NewServingScrapeEmitter(ServingMetricLabels{Worker: "w1", Engine: "vllm", Model: "m"})
	if err := em.Scrape(context.Background(), ""); err != nil {
		t.Fatalf("Scrape: %v", err)
	}
	if len(em.SnapshotServingMetrics()) == 0 {
		t.Fatal("expected scraped metrics from discovered endpoint")
	}
}

func TestWirePrefixResidencyScorerGated(t *testing.T) {
	t.Setenv("FAK_GATEWAY_PREFIX_RESIDENCY_SCORER", "1")
	pol := NewCacheAwarePolicy(NewPrefixResidencyIndex(8), SkewThreshold{})
	if pol.scorer == nil {
		t.Fatal("expected scorer to be wired")
	}
	pol.scorer.ApplyStored("w1", "", []string{"h1", "h2"})
	c := pol.TierContribution("w1", []string{"h1", "h2"}, nil)
	if c.RawOverlap != 2 {
		t.Fatalf("RawOverlap = %d, want 2", c.RawOverlap)
	}
}

func TestWirePairRouterGated(t *testing.T) {
	t.Setenv("FAK_GATEWAY_PAIR_ROUTER", "1")
	srv, err := New(Config{})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer srv.Close()
	if srv.pairRouter == nil {
		t.Fatal("expected pairRouter to be wired")
	}
}

func TestWireGrammarMaskEngineGated(t *testing.T) {
	t.Setenv("FAK_GATEWAY_GRAMMAR_MASKS", "1")
	rec := httptest.NewRecorder()
	raw := json.RawMessage(`{"type":"json_schema","json_schema":{"name":"s","schema":{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}}}`)
	if rejectInvalidResponseFormatCarrier(rec, raw) {
		t.Fatalf("unexpected rejection: %s", rec.Body.String())
	}
}
