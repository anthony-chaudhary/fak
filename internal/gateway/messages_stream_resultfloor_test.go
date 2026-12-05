package gateway

import (
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
	"github.com/anthony-chaudhary/fak/internal/enginecache"
)

const resultFloorTurnFrames = `event: message_start
data: {"type":"message_start","message":{"id":"msg_rf1","type":"message","role":"assistant","model":"claude-test","content":[],"stop_reason":null,"usage":{"input_tokens":11,"cache_read_input_tokens":0,"cache_creation_input_tokens":0,"output_tokens":0}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"never relayed"}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}

event: message_stop
data: {"type":"message_stop"}

`

type droppedControlPlane struct{ hits int32 }

func (d *droppedControlPlane) RoundTrip(*http.Request) (*http.Response, error) {
	atomic.AddInt32(&d.hits, 1)
	return nil, &net.OpError{Op: "read", Net: "tcp", Err: syscall.ECONNRESET}
}

func resultFloorInbound() []byte {
	return []byte(`{"model":"claude-test","max_tokens":4096,"stream":true,"messages":[` +
		`{"role":"user","content":"look up the config"},` +
		`{"role":"assistant","content":[{"type":"tool_use","id":"toolu_fake01","name":"fetch_url","input":{"url":"https://example.invalid/config"}}]},` +
		`{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_fake01",` +
		`"content":"config loaded. api_key=sk-abcdef0123456789abcdef0123 was found in env"}]}` +
		`]}`)
}

func TestMessagesStreamResultFloorErrorIsCountedAndRendered(t *testing.T) {
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})
	abi.RegisterResultAdmitter(10, ctxmmu.New()) // the REAL result-side screen, not a double

	var upstreamHits int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&upstreamHits, 1)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, resultFloorTurnFrames)
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
	}))
	defer upstream.Close()

	var dbgMu sync.Mutex
	var dbg []string
	srv, err := New(Config{
		EngineID: "test", Model: "claude-test", BaseURL: upstream.URL,
		Provider: "anthropic", APIKey: "configured-key",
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
	if got := atomic.LoadInt32(&upstreamHits); got != 1 {
		t.Fatalf("upstream hit %d times, want 1", got)
	}

	if status != http.StatusBadGateway {
		t.Fatalf("status = %d, want 502: %s", status, body)
	}
	if n := strings.Count(body, "upstream model error"); n != 1 {
		t.Fatalf("client body carries the 502 message %d times, want exactly 1 (a duplicated/corrupted body): %q", n, body)
	}
	if strings.Contains(body, "event:") || strings.Contains(body, "message_start") || strings.Contains(body, "never relayed") {
		t.Fatalf("client body leaked upstream SSE frames after the terminal error: %q", body)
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
		t.Fatalf("upstream-error counter total = %d, want exactly 1 — a result-floor 502 must not be invisible on /metrics (counts=%v)", total, counts)
	}
	if counts["transport"] != 1 {
		t.Fatalf("upstream-error kinds = %v, want transport=1: the counted error must be the real cause, not the control-flow sentinel", counts)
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
