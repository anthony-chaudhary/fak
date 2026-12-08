package upstream

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

func TestResolveKindAndProfiles(t *testing.T) {
	cases := []struct {
		raw      string
		wantKind Kind
		wantURL  string
	}{
		{"vllm", KindVLLM, "http://127.0.0.1:8000/v1"},
		{"VLLM", KindVLLM, "http://127.0.0.1:8000/v1"},
		{"sglang", KindSGLang, "http://127.0.0.1:30000/v1"},
		{"llamacpp", KindLlamaCpp, "http://127.0.0.1:8080/v1"},
		{"llama", KindLlamaCpp, "http://127.0.0.1:8080/v1"},
		{"llama.cpp", KindLlamaCpp, "http://127.0.0.1:8080/v1"},
		{"ollama", KindOllama, "http://127.0.0.1:11434/v1"},
		{"mlx", KindMLX, "http://127.0.0.1:8080/v1"},
		{"openai", KindOpenAI, ""},
		{"openai-compat", KindOpenAI, ""},
	}
	for _, tc := range cases {
		k, prof, err := ResolveKind(tc.raw)
		if err != nil {
			t.Fatalf("ResolveKind(%q): unexpected error: %v", tc.raw, err)
		}
		if k != tc.wantKind {
			t.Fatalf("ResolveKind(%q): got kind %q, want %q", tc.raw, k, tc.wantKind)
		}
		if prof.DefaultBaseURL != tc.wantURL {
			t.Fatalf("ResolveKind(%q): got url %q, want %q", tc.raw, prof.DefaultBaseURL, tc.wantURL)
		}
		if prof.ExactSpanKV {
			t.Fatalf("ResolveKind(%q): ExactSpanKV must be false", tc.raw)
		}
	}

	if _, _, err := ResolveKind("unknown-engine"); err == nil {
		t.Fatal("ResolveKind(unknown): expected error, got nil")
	}

	profs := Profiles()
	if len(profs) != 6 {
		t.Fatalf("Profiles(): got %d profiles, want 6", len(profs))
	}
	for i := 1; i < len(profs); i++ {
		if profs[i-1].Kind >= profs[i].Kind {
			t.Fatalf("Profiles() not sorted: %q >= %q", profs[i-1].Kind, profs[i].Kind)
		}
	}
}

func TestNewConfigValidationAndEnv(t *testing.T) {
	if _, err := New(Config{Kind: KindOpenAI}); err == nil {
		t.Fatal("New(openai without BaseURL): expected error")
	}

	t.Setenv("TEST_UPSTREAM_KEY", "env-secret-123")
	c, err := New(Config{
		Kind:      KindVLLM,
		BaseURL:   "http://127.0.0.1:8000/v1///",
		Model:     "qwen3.8",
		APIKeyEnv: "TEST_UPSTREAM_KEY",
	})
	if err != nil {
		t.Fatalf("New(): unexpected error: %v", err)
	}
	if c.BaseURL() != "http://127.0.0.1:8000/v1" {
		t.Fatalf("BaseURL(): got %q", c.BaseURL())
	}
	if c.Model() != "qwen3.8" {
		t.Fatalf("Model(): got %q", c.Model())
	}
	if c.apiKey != "env-secret-123" {
		t.Fatalf("apiKey: got %q, want env-secret-123", c.apiKey)
	}
	if c.Profile().Kind != KindVLLM {
		t.Fatalf("Profile().Kind: got %q", c.Profile().Kind)
	}
}

func TestHealthcheckAndAuthHeaders(t *testing.T) {
	var gotAuth string
	var gotCustom string
	var status atomic.Int32
	status.Store(http.StatusOK)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" || r.Method != http.MethodGet {
			http.Error(w, "not found", http.StatusNotFound)
			return
		}
		gotAuth = r.Header.Get("Authorization")
		gotCustom = r.Header.Get("X-Custom-Header")
		w.WriteHeader(int(status.Load()))
		_, _ = w.Write([]byte(`{"data":[]}`))
	}))
	defer srv.Close()

	c, err := New(Config{
		Kind:         KindOpenAI,
		BaseURL:      srv.URL + "/v1",
		APIKey:       "tok-abc",
		ExtraHeaders: map[string]string{"X-Custom-Header": "val-1"},
	})
	if err != nil {
		t.Fatalf("New(): %v", err)
	}

	if err := c.Healthcheck(context.Background()); err != nil {
		t.Fatalf("Healthcheck(200): %v", err)
	}
	if gotAuth != "Bearer tok-abc" {
		t.Fatalf("Authorization header: got %q", gotAuth)
	}
	if gotCustom != "val-1" {
		t.Fatalf("X-Custom-Header: got %q", gotCustom)
	}

	status.Store(http.StatusServiceUnavailable)
	if err := c.Healthcheck(context.Background()); err == nil {
		t.Fatal("Healthcheck(503): expected error")
	}
}

func TestDecodeStepNonStreaming(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			http.Error(w, "not found", http.StatusNotFound)
			return
		}
		if r.Header.Get("Authorization") != "Bearer key-1" {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		var req chatRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if req.Stream {
			http.Error(w, "expected non-stream", http.StatusBadRequest)
			return
		}
		if strings.Contains(req.Messages[0].Content, "fail") {
			http.Error(w, "backend failure", http.StatusInternalServerError)
			return
		}
		time.Sleep(2 * time.Millisecond)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"hello world"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":2}}`))
	}))
	defer srv.Close()

	c, err := New(Config{
		Kind:    KindOpenAI,
		BaseURL: srv.URL + "/v1",
		Model:   "test-model",
		APIKey:  "key-1",
	})
	if err != nil {
		t.Fatalf("New(): %v", err)
	}

	hooks := c.Hooks()
	res, err := hooks.DecodeStep(
		context.Background(),
		enginekit.EngineSpec{},
		enginekit.TurnRequest{Prompt: "hi", MaxTokens: 16},
		enginekit.ScheduleDecision{Admitted: true, BatchSize: 1},
		enginekit.ControlState{},
	)
	if err != nil {
		t.Fatalf("DecodeStep(): %v", err)
	}
	if res.Text != "hello world" || res.Tokens != 2 || res.PromptTokens != 5 {
		t.Fatalf("unexpected DecodeResult: %+v", res)
	}
	if res.TTFTMs <= 0 || res.TauMsPerTok <= 0 {
		t.Fatalf("expected positive timings, got TTFTMs=%v TauMsPerTok=%v", res.TTFTMs, res.TauMsPerTok)
	}

	if _, err := hooks.DecodeStep(
		context.Background(),
		enginekit.EngineSpec{},
		enginekit.TurnRequest{Prompt: "please fail"},
		enginekit.ScheduleDecision{},
		enginekit.ControlState{},
	); err == nil {
		t.Fatal("DecodeStep(fail): expected error")
	}
}

func TestDecodeStreamSSE(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req chatRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil || !req.Stream {
			http.Error(w, "expected stream=true", http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)

		chunks := []string{
			`{"choices":[{"delta":{"content":""}}]}`,
			`{"choices":[{"delta":{"content":"hello "}}]}`,
			`{"choices":[{"delta":{"content":"stream"},"finish_reason":"stop"}],"usage":{"prompt_tokens":4,"completion_tokens":2}}`,
		}
		for _, ch := range chunks {
			time.Sleep(2 * time.Millisecond)
			_, _ = fmt.Fprintf(w, "data: %s\n\n", ch)
			if flusher != nil {
				flusher.Flush()
			}
		}
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
		if flusher != nil {
			flusher.Flush()
		}
	}))
	defer srv.Close()

	c, err := New(Config{
		Kind:    KindOpenAI,
		BaseURL: srv.URL + "/v1",
		Model:   "test-model",
	})
	if err != nil {
		t.Fatalf("New(): %v", err)
	}

	var emitted []enginekit.StreamChunk
	res, err := c.Hooks().DecodeStream(
		context.Background(),
		enginekit.EngineSpec{},
		enginekit.TurnRequest{Prompt: "stream me"},
		enginekit.ScheduleDecision{Admitted: true, BatchSize: 1},
		enginekit.ControlState{},
		func(sc enginekit.StreamChunk) error {
			emitted = append(emitted, sc)
			return nil
		},
	)
	if err != nil {
		t.Fatalf("DecodeStream(): %v", err)
	}
	if res.Text != "hello stream" || res.Tokens != 2 || res.PromptTokens != 4 {
		t.Fatalf("unexpected DecodeStream result: %+v", res)
	}
	if res.TTFTMs <= 0 || res.TauMsPerTok <= 0 {
		t.Fatalf("expected positive timings, got TTFTMs=%v TauMsPerTok=%v", res.TTFTMs, res.TauMsPerTok)
	}
	if len(emitted) != 2 || emitted[0].Text != "hello " || !emitted[1].Done || emitted[1].FinishReason != "stop" {
		t.Fatalf("unexpected emitted chunks: %+v", emitted)
	}
}

func TestWrapHooksPreservesLockedFloors(t *testing.T) {
	var upstreamCalls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		upstreamCalls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":1,"completion_tokens":1}}`))
	}))
	defer srv.Close()

	c, err := New(Config{
		Kind:    KindOpenAI,
		BaseURL: srv.URL + "/v1",
		Model:   "m",
	})
	if err != nil {
		t.Fatalf("New(): %v", err)
	}

	eng, err := enginekit.New("upstream-test", "0.1.0").
		WithHardware(enginekit.HardwareTarget{Backend: "http"}).
		WithModel(enginekit.ModelTarget{ID: "m"}).
		WithCyber(enginekit.CyberPolicy{
			Posture:           enginekit.CyberDefaultOpen,
			LockedFloors:      []string{"quarantine"},
			QuarantineEnabled: true,
		}).
		Build()
	if err != nil {
		t.Fatalf("Build(): %v", err)
	}

	var admitCalled atomic.Bool
	base := enginekit.Hooks{
		AdmitCyber: func(_ context.Context, spec enginekit.EngineSpec, req enginekit.TurnRequest) (enginekit.CyberDecision, error) {
			admitCalled.Store(true)
			for _, f := range spec.Cyber.LockedFloors {
				if f == "quarantine" && strings.Contains(req.Prompt, "blocked") {
					return enginekit.CyberDecision{Allowed: false, Reason: "locked_floor:quarantine", Quarantined: true}, nil
				}
			}
			return enginekit.CyberDecision{Allowed: true, Reason: "ok"}, nil
		},
		CountTokens: func(s string) int { return len(s) },
	}

	wrapped := c.WrapHooks(base)
	if wrapped.CountTokens == nil || wrapped.CountTokens("abc") != 3 {
		t.Fatal("WrapHooks did not preserve CountTokens")
	}

	runner := enginekit.NewRunner(eng, wrapped)

	_, err = runner.ExecuteTurn(context.Background(), enginekit.TurnRequest{SessionID: "s1", TenantID: "t1", Prompt: "blocked"})
	if err == nil {
		t.Fatal("expected policy violation error on blocked turn")
	}
	var ekErr *enginekit.Error
	if !errors.As(err, &ekErr) || ekErr.Code != enginekit.CodePolicyViolation {
		t.Fatalf("expected CodePolicyViolation, got %v", err)
	}
	if !admitCalled.Load() {
		t.Fatal("expected AdmitCyber hook to be called")
	}
	if upstreamCalls.Load() != 0 {
		t.Fatalf("expected 0 upstream calls on denied turn, got %d", upstreamCalls.Load())
	}

	allowed, err := runner.ExecuteTurn(context.Background(), enginekit.TurnRequest{SessionID: "s1", TenantID: "t1", Prompt: "hello"})
	if err != nil {
		t.Fatalf("RunTurn(allowed): %v", err)
	}
	if !allowed.Cyber.Allowed || allowed.Decode.Text != "ok" {
		t.Fatalf("expected allowed turn with upstream text 'ok', got %+v", allowed)
	}
	if upstreamCalls.Load() != 1 {
		t.Fatalf("expected 1 upstream call, got %d", upstreamCalls.Load())
	}
}
