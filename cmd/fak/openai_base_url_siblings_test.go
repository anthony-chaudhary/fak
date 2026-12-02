package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
)

// openAIBaseSiblingServer serves only the OpenAI /v1 surface (plus root /healthz) and records
// every request path, so a caller that doubles or drops /v1 is observable as a path.
func openAIBaseSiblingServer(t *testing.T) (*httptest.Server, func() []string) {
	t.Helper()
	var mu sync.Mutex
	var paths []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		paths = append(paths, r.URL.Path)
		mu.Unlock()
		switch r.URL.Path {
		case "/healthz", "/v1/models", "/v1/chat/completions", "/v1/fak/session/sess-1/client":
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"data":    []any{},
				"choices": []any{map[string]any{"message": map[string]any{"role": "assistant", "content": "ok"}}},
			})
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)
	return srv, func() []string {
		mu.Lock()
		defer mu.Unlock()
		return append([]string(nil), paths...)
	}
}

func assertNoDoubledV1(t *testing.T, paths []string) {
	t.Helper()
	for _, p := range paths {
		if strings.Contains(p, "/v1/v1") {
			t.Errorf("request path %q doubled /v1", p)
		}
	}
}

// Red-before witness for the single OpenAI /v1 base owner: every caller that receives a base
// must produce exactly one /v1 for both the /v1-suffixed and the bare base.
func TestOpenAIBaseSiblingCallersNormalizeV1(t *testing.T) {
	t.Run("guardEnvValue openai base already /v1 is not doubled", func(t *testing.T) {
		gw := "http://127.0.0.1:9999/v1"
		if got := guardEnvValue("openai", gw); got != gw {
			t.Errorf("guardEnvValue(openai, %q) = %q, want %q", gw, got, gw)
		}
	})

	t.Run("guardPreflightRemoteServe /v1 base probes /v1/models not /v1/v1/models", func(t *testing.T) {
		srv, paths := openAIBaseSiblingServer(t)
		if err := guardPreflightRemoteServe(srv.URL + "/v1"); err != nil {
			t.Errorf("guardPreflightRemoteServe(%q) = %v, want nil", srv.URL+"/v1", err)
		}
		assertNoDoubledV1(t, paths())
	})

	t.Run("guardPreflightRemoteServe bare base probes /v1/models", func(t *testing.T) {
		srv, paths := openAIBaseSiblingServer(t)
		if err := guardPreflightRemoteServe(srv.URL); err != nil {
			t.Errorf("guardPreflightRemoteServe(%q) = %v, want nil", srv.URL, err)
		}
		assertNoDoubledV1(t, paths())
	})

	t.Run("callTalkCompletion bare base posts /v1/chat/completions", func(t *testing.T) {
		srv, paths := openAIBaseSiblingServer(t)
		client := &http.Client{Timeout: 5 * time.Second}
		_, err := callTalkCompletion(context.Background(), client, srv.URL, "", "m", []talkChatMsg{{Role: "user", Content: "hi"}})
		if err != nil {
			t.Errorf("callTalkCompletion(bare %q) error = %v", srv.URL, err)
		}
		got := paths()
		if len(got) != 1 || got[0] != "/v1/chat/completions" {
			t.Errorf("callTalkCompletion(bare %q) paths = %v, want [/v1/chat/completions]", srv.URL, got)
		}
	})

	t.Run("callTalkCompletion /v1 base posts /v1/chat/completions", func(t *testing.T) {
		srv, paths := openAIBaseSiblingServer(t)
		client := &http.Client{Timeout: 5 * time.Second}
		_, err := callTalkCompletion(context.Background(), client, srv.URL+"/v1", "", "m", []talkChatMsg{{Role: "user", Content: "hi"}})
		if err != nil {
			t.Errorf("callTalkCompletion(%q) error = %v", srv.URL+"/v1", err)
		}
		assertNoDoubledV1(t, paths())
	})

	t.Run("runSessionOpen /v1 base builds /v1/fak/session paths", func(t *testing.T) {
		srv, paths := openAIBaseSiblingServer(t)
		var out, errOut strings.Builder
		_ = runSessionOpen(&out, &errOut, []string{"--url", srv.URL + "/v1", "sess-1"})
		assertNoDoubledV1(t, paths())
	})

	t.Run("runSessionOpen bare base builds /v1/fak/session paths", func(t *testing.T) {
		srv, paths := openAIBaseSiblingServer(t)
		var out, errOut strings.Builder
		_ = runSessionOpen(&out, &errOut, []string{"--url", srv.URL, "sess-1"})
		for _, p := range paths() {
			if strings.HasPrefix(p, "/fak/") {
				t.Errorf("bare base produced %q without /v1", p)
			}
		}
	})

	t.Run("fetchPiRouterCatalogOnce bare base lists /v1/models", func(t *testing.T) {
		srv, paths := openAIBaseSiblingServer(t)
		client := &http.Client{Timeout: 5 * time.Second}
		_, _ = fetchPiRouterCatalogOnce(client, srv.URL)
		got := paths()
		if len(got) != 1 || got[0] != "/v1/models" {
			t.Errorf("fetchPiRouterCatalogOnce(bare %q) paths = %v, want [/v1/models]", srv.URL, got)
		}
	})
}

// A scheme-less base is invalid for the owner, but the guard helper must still append /v1 so
// a bare base never reaches the wire without the version segment.
func TestGuardOpenAIV1BaseInvalidStillAppendsV1(t *testing.T) {
	if got := guardOpenAIV1Base("127.0.0.1:9999"); got != "127.0.0.1:9999/v1" {
		t.Errorf("guardOpenAIV1Base(scheme-less) = %q, want %q", got, "127.0.0.1:9999/v1")
	}
	if got := guardOpenAIV1Base("127.0.0.1:9999/v1"); got != "127.0.0.1:9999/v1" {
		t.Errorf("guardOpenAIV1Base(scheme-less /v1) = %q, want unchanged", got)
	}
}
