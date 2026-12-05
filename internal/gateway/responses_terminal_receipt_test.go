package gateway

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
)

func TestResponsesHTTP200InvalidCompletionEmitsTerminalReceipt(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[],"usage":{"prompt_tokens":11,"completion_tokens":0,"total_tokens":11}}`))
	}))
	defer upstream.Close()

	var mu sync.Mutex
	var receipts []UpstreamFailureReceipt
	srv, err := New(Config{
		EngineID: "mock",
		Model:    "test-model",
		BaseURL:  upstream.URL,
		Provider: "openai-compatible",
		UpstreamFailureObserver: func(r UpstreamFailureReceipt) {
			mu.Lock()
			receipts = append(receipts, r)
			mu.Unlock()
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	body, err := json.Marshal(map[string]any{
		"model":  "test-model",
		"input":  "hello",
		"stream": false,
	})
	if err != nil {
		t.Fatal(err)
	}
	req, err := http.NewRequest(http.MethodPost, ts.URL+"/v1/responses", bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Fak-Session-Id", "sess-11567")
	req.Header.Set("X-Fak-Call-Id", "call-11567")
	httpResp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("POST /v1/responses: %v", err)
	}
	defer httpResp.Body.Close()
	respRaw, _ := io.ReadAll(httpResp.Body)

	if httpResp.StatusCode != http.StatusBadGateway {
		t.Fatalf("downstream status = %d, want 502 (body: %s)", httpResp.StatusCode, respRaw)
	}

	mu.Lock()
	got := append([]UpstreamFailureReceipt(nil), receipts...)
	mu.Unlock()

	if len(got) != 1 {
		t.Fatalf("terminal receipts = %d, want exactly 1 (receipts: %+v)", len(got), got)
	}
	r := got[0]
	if r.EmittingLayer != "gateway" {
		t.Fatalf("emitting_layer = %q, want gateway (a 200-then-decode failure is a gateway-onset terminal failure, not provider/transport)", r.EmittingLayer)
	}
	if r.Outcome != "terminal" {
		t.Fatalf("outcome = %q, want terminal", r.Outcome)
	}
	if r.SessionID != "sess-11567" || r.CallID != "call-11567" {
		t.Fatalf("correlation lost: session=%q call=%q", r.SessionID, r.CallID)
	}
	if r.TraceID == "" {
		t.Fatal("terminal receipt must carry the request correlation trace")
	}
	if r.Method != http.MethodPost {
		t.Fatalf("method = %q, want POST", r.Method)
	}
	if r.PathClass != "/v1/responses" {
		t.Fatalf("path_class = %q, want /v1/responses", r.PathClass)
	}
}

func TestResponsesProviderStatusDoesNotEmitGatewayReceipt(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Openai-Request-Id", "prov-400")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":{"message":"bad model"}}`))
	}))
	defer upstream.Close()

	var mu sync.Mutex
	var receipts []UpstreamFailureReceipt
	srv, err := New(Config{
		EngineID: "mock",
		Model:    "test-model",
		BaseURL:  upstream.URL,
		Provider: "openai-compatible",
		UpstreamFailureObserver: func(r UpstreamFailureReceipt) {
			mu.Lock()
			receipts = append(receipts, r)
			mu.Unlock()
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	body, _ := json.Marshal(map[string]any{"model": "test-model", "input": "hello", "stream": false})
	httpResp, err := http.Post(ts.URL+"/v1/responses", "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatalf("POST /v1/responses: %v", err)
	}
	defer httpResp.Body.Close()
	_, _ = io.ReadAll(httpResp.Body)

	mu.Lock()
	got := append([]UpstreamFailureReceipt(nil), receipts...)
	mu.Unlock()

	for _, r := range got {
		if r.EmittingLayer == "gateway" {
			t.Fatalf("provider HTTP 400 must not be relabeled a gateway terminal failure: %+v", r)
		}
	}
}
