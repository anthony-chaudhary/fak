package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func newWiringTestServer(t *testing.T, onReq func(prompt string, maxTokens int)) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body chatRequest
		if err := json.NewDecoder(r.Body).Decode(&body); err == nil && onReq != nil && len(body.Messages) > 0 {
			onReq(body.Messages[0].Content, body.MaxTokens)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"ok"}}],"usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6}}`))
	}))
}

func TestWiredAssemblePrompt(t *testing.T) {
	t.Setenv("FAK_LOADGEN_ASSEMBLE_PROMPT", "1")
	req := syntheticChatRequest(&Config{
		Model:         "mock",
		Prompt:        "hello",
		MaxTokens:     16,
		UniquePrompts: true,
	})
	if !strings.HasPrefix(req.Messages[0].Content, "hello [unique:") {
		t.Fatalf("unexpected assembled prompt: %q", req.Messages[0].Content)
	}
}

func TestWiredDatasetCacheKeyAndPopulateLock(t *testing.T) {
	dir := t.TempDir()
	store, err := NewDatasetStore(dir, "wired", FormatPayloadBytes)
	if err != nil {
		t.Fatalf("NewDatasetStore: %v", err)
	}
	lockPath := filepath.Join(dir, "loadgen_mmap_wired", ".populate.lock")
	if _, err := os.Stat(lockPath); err != nil {
		t.Fatalf("expected populate lock at %s: %v", lockPath, err)
	}
	if _, err := NewDatasetStore(dir, "wired", FormatPayloadBytes); err == nil {
		t.Fatal("expected second concurrent NewDatasetStore on same id to fail lock")
	}
	payload := []byte(`{"model":"mock","messages":[{"role":"user","content":"hi"}],"stream":false}`)
	if err := store.AddSession("s1", []TurnRecord{{Payload: payload}}); err != nil {
		t.Fatalf("AddSession: %v", err)
	}
	if err := store.Finalize(); err != nil {
		t.Fatalf("Finalize: %v", err)
	}
	if _, err := os.Stat(lockPath); !os.IsNotExist(err) {
		t.Fatalf("expected populate lock removed after Finalize, got err=%v", err)
	}
	client, err := OpenDatasetClientWithPrefault(store.DataPath(), store.IndexPath(), false)
	if err != nil {
		t.Fatalf("OpenDatasetClientWithPrefault: %v", err)
	}
	defer client.Close()

	srv := newWiringTestServer(t, nil)
	defer srv.Close()

	res := Run(context.Background(), &Config{
		URL:           srv.URL,
		Model:         "mock",
		MaxTokens:     8,
		Concurrencies: []int{1},
		RequestsPer:   1,
		Dataset:       client,
	})
	if res.DatasetCacheKey == "" {
		t.Fatal("expected DatasetCacheKey to be populated for dataset-backed Run")
	}
}

func TestWiredGatedExecutionPaths(t *testing.T) {
	t.Run("split_budget_and_loop_scheduler_and_cpu_shares", func(t *testing.T) {
		t.Setenv("FAK_LOADGEN_SPLIT_BUDGET", "1")
		t.Setenv("FAK_LOADGEN_LOOP_SCHEDULER", "1")
		t.Setenv("FAK_LOADGEN_CPU_SHARES", "1")
		srv := newWiringTestServer(t, nil)
		defer srv.Close()
		res := Run(context.Background(), &Config{
			URL:           srv.URL,
			Model:         "mock",
			Prompt:        "hi",
			MaxTokens:     8,
			Concurrencies: []int{1, 2},
			RequestsPer:   3,
		})
		if len(res.Points) != 2 {
			t.Fatalf("expected 2 points, got %d", len(res.Points))
		}
		if res.Points[0].Requests+res.Points[1].Requests != 6 {
			t.Fatalf("expected total 6 split requests, got %d+%d", res.Points[0].Requests, res.Points[1].Requests)
		}
	})

	t.Run("hashid_cache", func(t *testing.T) {
		t.Setenv("FAK_LOADGEN_HASHID_CACHE", "1")
		var gotPrompt string
		srv := newWiringTestServer(t, func(prompt string, _ int) {
			gotPrompt = prompt
		})
		defer srv.Close()
		res := Run(context.Background(), &Config{
			URL:           srv.URL,
			Model:         "mock",
			Prompt:        "ignored",
			MaxTokens:     8,
			Concurrencies: []int{1},
			RequestsPer:   1,
			ArrivalSeed:   7,
		})
		if len(res.Points) != 1 || res.Points[0].Errors != 0 {
			t.Fatalf("unexpected result: %+v", res.Points)
		}
		if len(gotPrompt) != 16 { //boundarylint:ignore CHANGE_DETECTOR_TEST hashid block encoding is a fixed 16-char width
			t.Fatalf("expected 16-char hashid block prompt, got %q (len %d)", gotPrompt, len(gotPrompt))
		}
	})

	t.Run("isl_compensation", func(t *testing.T) {
		t.Setenv("FAK_LOADGEN_ISL_COMPENSATION", "1")
		var gotMax int
		srv := newWiringTestServer(t, func(_ string, maxTokens int) {
			gotMax = maxTokens
		})
		defer srv.Close()
		res := Run(context.Background(), &Config{
			URL:           srv.URL,
			Model:         "mock",
			Prompt:        "hi",
			MaxTokens:     100,
			TargetISL:     20,
			Concurrencies: []int{1},
			RequestsPer:   1,
		})
		if len(res.Points) != 1 || res.Points[0].Errors != 0 {
			t.Fatalf("unexpected result: %+v", res.Points)
		}
		if gotMax != 11 {
			t.Fatalf("expected compensated max_tokens 11, got %d", gotMax)
		}
	})

	t.Run("bounded_json", func(t *testing.T) {
		srv := newWiringTestServer(t, nil)
		defer srv.Close()
		outPath := filepath.Join(t.TempDir(), "matrix.json")
		t.Setenv("FAK_LOADGEN_BOUNDED_JSON", "1")
		err := writeMatrixOutput(outPath, MatrixResult{
			Endpoint:     srv.URL,
			Model:        "mock",
			StartedAtUTC: time.Now().UTC().Format(time.RFC3339),
			Points:       []PointResult{{Concurrency: 1, Requests: 1}},
		})
		if err != nil {
			t.Fatalf("writeMatrixOutput: %v", err)
		}
		if _, err := os.Stat(outPath + ".chunk-000.json"); err != nil {
			t.Fatalf("expected bounded JSON chunk file: %v", err)
		}
	})
}
