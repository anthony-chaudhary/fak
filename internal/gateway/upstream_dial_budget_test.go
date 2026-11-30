package gateway

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

// TestMessagesClosedListenerReturns502WithinBudget proves a dead upstream fails fast on the
// Anthropic front door. The upstream is an httptest listener that is closed before the
// request, so every dial is refused. The gateway may re-dial inside the bounded window
// (dialRetryWindow, 5s), but it must return 502 upstream_unreachable well under 10s, and
// must never fall into the multi-minute transient backoff.
func TestMessagesClosedListenerReturns502WithinBudget(t *testing.T) {
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	abi.RegisterAdjudicator(0, toolAdj{})

	upstream := httptest.NewServer(http.NotFoundHandler())
	base := upstream.URL + "/v1"
	upstream.Close()

	for _, stream := range []string{"false", "true"} {
		srv, err := New(Config{EngineID: "test", Model: "claude-test", BaseURL: base, Provider: "anthropic", APIKey: "k", VDSO: true})
		if err != nil {
			t.Fatal(err)
		}
		front := httptest.NewServer(srv.Handler())
		body := []byte(`{"model":"claude-test","max_tokens":16,"stream":` + stream + `,"messages":[{"role":"user","content":"hi"}]}`)
		start := time.Now()
		resp, err := http.Post(front.URL+"/v1/messages", "application/json", bytes.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		elapsed := time.Since(start)
		raw, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		front.Close()
		srv.Close()

		if elapsed >= 10*time.Second {
			t.Fatalf("stream=%s: closed upstream took %s, want < 10s (bounded dial window, no backoff stall)", stream, elapsed)
		}
		if stream == "false" {
			if resp.StatusCode != http.StatusBadGateway {
				t.Fatalf("stream=false: status = %d, want 502: %s", resp.StatusCode, raw)
			}
			var env struct {
				Error struct {
					Code string `json:"code"`
				} `json:"error"`
			}
			if err := json.Unmarshal(raw, &env); err != nil {
				t.Fatalf("decode error envelope: %v (%s)", err, raw)
			}
			if env.Error.Code != "upstream_unreachable" {
				t.Fatalf("error.code = %q, want upstream_unreachable: %s", env.Error.Code, raw)
			}
		}
	}
}
