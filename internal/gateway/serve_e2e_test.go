package gateway

import (
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"strings"
	"testing"
	"time"
)

func TestServeSmokeE2E(t *testing.T) {
	srv := newTestServer(t) // offline mock planner + a tool-adjudicating kernel, no auth

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("bind ephemeral port: %v", err)
	}
	base := "http://" + ln.Addr().String()

	ctx, cancel := context.WithCancel(context.Background())
	served := make(chan error, 1)
	go func() { served <- srv.Serve(ctx, ln) }()
	t.Cleanup(func() {
		cancel()
		select {
		case err := <-served:
			if err != nil && err != http.ErrServerClosed {
				t.Errorf("Serve returned unexpected error on shutdown: %v", err)
			}
		case <-time.After(6 * time.Second):
			t.Error("Serve did not return within 6s of ctx cancel (graceful shutdown wedged)")
		}
	})

	client := &http.Client{Timeout: 5 * time.Second}
	waitServing(t, client, base+"/healthz")

	if code, body := smokeGet(t, client, base+"/healthz"); code != http.StatusOK || body["ok"] != true {
		t.Fatalf("/healthz = %d %v, want 200 ok:true", code, body)
	}

	code, chat := smokePost(t, client, base+"/v1/chat/completions",
		`{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"allow_x","parameters":{"type":"object"}}}]}`)
	if code != http.StatusOK {
		t.Fatalf("/v1/chat/completions = %d, want 200 (body %v)", code, chat)
	}
	if _, ok := chat["choices"]; !ok {
		t.Fatalf("/v1/chat/completions missing choices: %v", chat)
	}

	code, msg := smokePost(t, client, base+"/v1/messages",
		`{"model":"m","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`)
	if code != http.StatusOK {
		t.Fatalf("/v1/messages = %d, want 200 (body %v)", code, msg)
	}
	if msg["type"] != "message" || msg["role"] != "assistant" {
		t.Fatalf("/v1/messages not a well-formed Anthropic message: %v", msg)
	}
	if blocks, ok := msg["content"].([]any); !ok || len(blocks) == 0 {
		t.Fatalf("/v1/messages content not a non-empty block array: %v", msg["content"])
	}
}

func waitServing(t *testing.T, client *http.Client, url string) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		resp, err := client.Get(url)
		if err == nil {
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				return
			}
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("gateway did not start serving within 3s")
}

func smokeGet(t *testing.T, client *http.Client, url string) (int, map[string]any) {
	t.Helper()
	resp, err := client.Get(url)
	if err != nil {
		t.Fatalf("GET %s: %v", url, err)
	}
	return resp.StatusCode, decodeBody(t, resp.Body)
}

func smokePost(t *testing.T, client *http.Client, url, body string) (int, map[string]any) {
	t.Helper()
	resp, err := client.Post(url, "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatalf("POST %s: %v", url, err)
	}
	return resp.StatusCode, decodeBody(t, resp.Body)
}

func decodeBody(t *testing.T, r io.ReadCloser) map[string]any {
	t.Helper()
	defer r.Close()
	var m map[string]any
	if err := json.NewDecoder(r).Decode(&m); err != nil {
		t.Fatalf("decode response body: %v", err)
	}
	return m
}
