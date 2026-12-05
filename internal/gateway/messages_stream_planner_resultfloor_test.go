package gateway

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
	"github.com/anthony-chaudhary/fak/internal/enginecache"
)

func TestMessagesStreamPlannerResultFloorErrorIsCountedAndRendered(t *testing.T) {
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})
	abi.RegisterResultAdmitter(10, ctxmmu.New()) // the REAL result-side screen, not a double

	var upstreamHits int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		atomic.AddInt32(&upstreamHits, 1)
		http.Error(w, "the planner upstream must not be reached", http.StatusInternalServerError)
	}))
	defer upstream.Close()

	var dbgMu sync.Mutex
	var dbg []string
	srv, err := New(Config{
		EngineID: "test", Model: "x:model", BaseURL: upstream.URL + "/compat",
		Provider: "openai-compatible",
		DebugStatsf: func(format string, args ...any) {
			dbgMu.Lock()
			defer dbgMu.Unlock()
			dbg = append(dbg, fmt.Sprintf(format, args...))
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)

	if srv.anthropicPassthroughFor("claude-test") {
		t.Fatal("this server would take the Anthropic passthrough, not the planner-live route — the #5536 arm would never run")
	}
	sp, ok := srv.planner.(agent.StreamingPlanner)
	if !ok || !sp.StreamingSupported() {
		t.Fatalf("planner %T does not stream, so streamAnthropicPlannerLive returns false and the request falls back to the buffered path", srv.planner)
	}

	drop := &droppedControlPlane{}
	srv.engineCache = &enginecache.Client{
		Engine:     enginecache.EngineSGLang,
		BaseURL:    "http://engine-control.invalid",
		HTTPClient: &http.Client{Transport: drop},
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	body, status := postStreamCollect(t, ts.URL, resultFloorInbound())

	if got := atomic.LoadInt32(&drop.hits); got != 1 {
		t.Fatalf("engine cache control plane hit %d times, want 1 — the quarantine did not drive the reset, so no result-floor rejection happened", got)
	}
	if got := atomic.LoadInt32(&upstreamHits); got != 0 {
		t.Fatalf("planner upstream hit %d times, want 0 — the floor must refuse BEFORE the stream opens, or the counted error is streamPlannerUpstreamError's, not the floor's", got)
	}

	if status != http.StatusBadGateway {
		t.Fatalf("status = %d, want 502: %s", status, body)
	}
	if n := strings.Count(body, "upstream model error"); n != 1 {
		t.Fatalf("client body carries the 502 message %d times, want exactly 1 (a duplicated/corrupted body): %q", n, body)
	}
	if strings.Contains(body, "event:") || strings.Contains(body, "message_start") {
		t.Fatalf("client body leaked SSE frames alongside the terminal error: %q", body)
	}

	srv.metrics.upstreamErrMu.Lock()
	counts := map[string]uint64{}
	var total uint64
	for k, v := range srv.metrics.upstreamErrors {
		counts[k] = v
		total += v
	}
	srv.metrics.upstreamErrMu.Unlock()
	if total != 1 {
		t.Fatalf("upstream-error counter total = %d, want exactly 1 — a planner-live result-floor 502 must not be invisible on /metrics (counts=%v)", total, counts)
	}
	if counts["transport"] != 1 {
		t.Fatalf("upstream-error kinds = %v, want transport=1: the counted error must be the real cause the floor returned, not a stand-in", counts)
	}

	dbgMu.Lock()
	lines := append([]string(nil), dbg...)
	dbgMu.Unlock()
	failed := 0
	for _, l := range lines {
		if strings.Contains(l, "FAILED") && strings.Contains(l, "wire=anthropic_messages") {
			failed++
		}
	}
	if failed != 1 {
		t.Fatalf("debug FAILED lines = %d, want exactly 1: %v", failed, lines)
	}
}
