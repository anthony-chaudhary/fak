package gateway

import (
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"
)

func TestEmbeddedGatewayZeroNetwork(t *testing.T) {
	srv, err := New(Config{EngineID: "mock", Model: "test-model"})
	if err != nil {
		t.Fatalf("failed to create gateway: %v", err)
	}

	emb := NewEmbeddedGateway(srv)
	defer emb.Close()

	resp, err := emb.Client().Get("http://embedded.local/healthz")
	if err != nil {
		t.Fatalf("embedded client call failed: %v", err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("want 200, got %d: %s", resp.StatusCode, string(body))
	}
	if !strings.Contains(string(body), "ok") && !strings.Contains(string(body), "health") {
		t.Fatalf("unexpected health body: %s", string(body))
	}

	if err := emb.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := emb.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if _, err := emb.Client().Get("http://embedded.local/healthz"); !errors.Is(err, http.ErrServerClosed) {
		t.Fatalf("post-Close request: got %v, want http.ErrServerClosed", err)
	}
}
