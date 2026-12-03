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

func TestWarmPrefixOnlyTagAndUniquePromptsOption(t *testing.T) {
	var mu sync.Mutex
	var seen []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var payload struct {
			Messages []struct {
				Content string `json:"content"`
			} `json:"messages"`
		}
		if err := json.Unmarshal(body, &payload); err == nil && len(payload.Messages) > 0 {
			mu.Lock()
			seen = append(seen, payload.Messages[0].Content)
			mu.Unlock()
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":1,\"total_tokens\":5}}\n\n")
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer srv.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	// Fixed-prompt run must be tagged warm_prefix_only.
	fixedRes := Run(ctx, &Config{
		URL:           srv.URL,
		Model:         "mock",
		Prompt:        "Fixed prompt",
		MaxTokens:     8,
		Concurrencies: []int{2},
		RequestsPer:   4,
		HTTPClient:    srv.Client(),
	})
	if fixedRes.WorkloadMode != "warm_prefix_only" {
		t.Fatalf("fixed-prompt WorkloadMode = %q, want warm_prefix_only", fixedRes.WorkloadMode)
	}

	// UniquePrompts run must tag unique_prompts and send distinct prompts.
	seen = nil
	uniqueRes := Run(ctx, &Config{
		URL:           srv.URL,
		Model:         "mock",
		Prompt:        "Base prompt",
		MaxTokens:     8,
		Concurrencies: []int{2},
		RequestsPer:   4,
		UniquePrompts: true,
		HTTPClient:    srv.Client(),
	})
	if uniqueRes.WorkloadMode != "unique_prompts" {
		t.Fatalf("unique-prompts WorkloadMode = %q, want unique_prompts", uniqueRes.WorkloadMode)
	}
	uniq := make(map[string]bool, len(seen))
	for _, p := range seen {
		uniq[p] = true
	}
	if len(uniq) != 4 {
		t.Fatalf("expected 4 unique prompts, got %d (%v)", len(uniq), seen)
	}
}

func TestOpenDatasetForRunAndReplay(t *testing.T) {
	if ds, err := openDatasetForRun("", "", true); err != nil || ds != nil {
		t.Fatalf("openDatasetForRun(empty) = (%v, %v), want (nil, nil)", ds, err)
	}
	if _, err := openDatasetForRun("only-data", "", true); err == nil {
		t.Fatal("openDatasetForRun(data only) = nil, want error")
	}
	if _, err := openDatasetForRun("", "only-index", true); err == nil {
		t.Fatal("openDatasetForRun(index only) = nil, want error")
	}

	store, err := NewDatasetStore(t.TempDir(), "run-main", FormatPayloadBytes)
	if err != nil {
		t.Fatalf("NewDatasetStore: %v", err)
	}
	p0 := []byte(`{"model":"mock","messages":[{"role":"user","content":"ds-turn-0"}],"stream":true}`)
	p1 := []byte(`{"model":"mock","messages":[{"role":"user","content":"ds-turn-1"}],"stream":true}`)
	if err := store.AddSession("s1", []TurnRecord{
		{Payload: p0},
		{Payload: p1},
	}); err != nil {
		t.Fatalf("AddSession: %v", err)
	}
	if err := store.Finalize(); err != nil {
		t.Fatalf("Finalize: %v", err)
	}

	ds, err := openDatasetForRun(store.DataPath(), store.IndexPath(), true)
	if err != nil {
		t.Fatalf("openDatasetForRun: %v", err)
	}
	defer func() { _ = ds.Close() }()
	if ds.region == nil || ds.region.report.Pages < 1 {
		t.Fatalf("expected prefaulted MappedRegion with Pages >= 1, got %+v", ds.region)
	}

	var mu sync.Mutex
	seen := make([]string, 0, 2)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		mu.Lock()
		seen = append(seen, string(body))
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":1,\"total_tokens\":5}}\n\n")
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer srv.Close()

	cfg := &Config{
		URL:           srv.URL,
		Model:         "mock",
		Concurrencies: []int{1},
		RequestsPer:   2,
		Dataset:       ds,
		HTTPClient:    srv.Client(),
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	res := Run(ctx, cfg)
	if len(res.Points) != 1 || res.Points[0].Requests != 2 || res.Points[0].Errors != 0 {
		t.Fatalf("unexpected loadgen result: %+v", res)
	}
	if len(seen) != 2 || seen[0] != string(p0) || seen[1] != string(p1) {
		t.Fatalf("replayed payloads = %q, want [%q, %q]", seen, string(p0), string(p1))
	}
}
