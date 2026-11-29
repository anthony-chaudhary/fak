package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"
)

func TestNoCacheNonceClientInjectsUniqueNoncesAndHeader(t *testing.T) {
	var mu sync.Mutex
	seenBodies := make([]string, 0, 4)
	seenCacheHeaders := make([]string, 0, 4)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("read request body: %v", err)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		var payload struct {
			Messages []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
		}
		if err := json.Unmarshal(body, &payload); err != nil || len(payload.Messages) == 0 {
			t.Errorf("invalid payload %q err=%v", string(body), err)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		mu.Lock()
		seenBodies = append(seenBodies, payload.Messages[len(payload.Messages)-1].Content)
		seenCacheHeaders = append(seenCacheHeaders, r.Header.Get("Cache-Control"))
		mu.Unlock()

		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":1,\"total_tokens\":5}}\n\n")
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer srv.Close()

	cfg := &Config{
		URL:           srv.URL,
		Model:         "mock",
		Prompt:        "Measure serving latency.",
		MaxTokens:     16,
		Concurrencies: []int{2},
		RequestsPer:   4,
		HTTPClient:    newNoCacheNonceClient(srv.Client()),
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	res := Run(ctx, cfg)
	if len(res.Points) != 1 || res.Points[0].Requests != 4 || res.Points[0].Errors != 0 {
		t.Fatalf("unexpected loadgen result: %+v", res)
	}
	if len(seenBodies) != 4 {
		t.Fatalf("seen %d requests, want 4", len(seenBodies))
	}
	unique := make(map[string]bool, 4)
	for i := range seenBodies {
		if seenCacheHeaders[i] != "no-store" {
			t.Fatalf("request %d Cache-Control = %q, want no-store", i, seenCacheHeaders[i])
		}
		unique[seenBodies[i]] = true
	}
	if len(unique) != 4 {
		t.Fatalf("expected 4 unique nonced prompts to defeat response caching, got %v", seenBodies)
	}
}
