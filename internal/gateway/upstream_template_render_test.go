package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
)

const llamaTemplateRole500 = `{"error":{"code":500,"message":"Error: Jinja Exception: Unexpected message role.","type":"server_error"}}`

func TestUpstreamErrorStatus_TemplateRenderIsTyped(t *testing.T) {
	status, code, msg := upstreamErrorStatus(&agent.UpstreamStatusError{Status: http.StatusInternalServerError, Body: llamaTemplateRole500})
	if status != http.StatusBadGateway || code != codeUpstreamTemplateRender {
		t.Fatalf("template 500 = (%d, %q), want (502, %q)", status, code, codeUpstreamTemplateRender)
	}
	if !strings.Contains(msg, "Unexpected message role") {
		t.Fatalf("message %q does not carry the Jinja reason", msg)
	}
	_, _, msg = upstreamErrorStatus(&agent.UpstreamStatusError{Status: 500,
		Body: `{"error":{"message":"Jinja Exception: bad role sk-ant-abcdefghijklmnopqrstuvwxyz0123"}}`})
	if strings.Contains(msg, "sk-ant-") {
		t.Fatalf("token-shaped run leaked: %q", msg)
	}
	if _, code, _ := upstreamErrorStatus(&agent.UpstreamStatusError{Status: 500, Body: `{"error":{"message":"Internal Server Error"}}`}); code != "" {
		t.Fatalf("generic 500 code = %q, want untyped", code)
	}
}

func TestChatTemplateRender500TypedOnBothPaths(t *testing.T) {
	for _, stream := range []bool{false, true} {
		name := "buffered"
		if stream {
			name = "stream"
		}
		t.Run(name, func(t *testing.T) {
			abi.ResetForTest()
			abi.RegisterRegionBackend(inlineBackend{})
			abi.RegisterEngine("test", echoEngine{})
			registerTestAdjudicator(t, 0, toolAdj{})

			var hits int32
			llama := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				atomic.AddInt32(&hits, 1)
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusInternalServerError)
				_, _ = io.WriteString(w, llamaTemplateRole500)
			}))
			t.Cleanup(llama.Close)

			srv, err := New(Config{EngineID: "test", Model: "m", BaseURL: llama.URL + "/v1", Provider: "openai", VDSO: true})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(srv.Close)
			ts := httptest.NewServer(srv.Handler())
			t.Cleanup(ts.Close)

			body, _ := json.Marshal(map[string]any{
				"model":    "m",
				"stream":   stream,
				"messages": []map[string]string{{"role": "narrator", "content": "once upon a time"}},
			})
			start := time.Now()
			resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", bytes.NewReader(body))
			if err != nil {
				t.Fatal(err)
			}
			defer resp.Body.Close()
			raw, _ := io.ReadAll(resp.Body)
			if elapsed := time.Since(start); elapsed > 2*time.Second {
				t.Fatalf("template 500 took %s — want fail-fast", elapsed)
			}
			if resp.StatusCode != http.StatusBadGateway {
				t.Fatalf("status = %d, want 502: %s", resp.StatusCode, raw)
			}
			var env struct {
				Error struct {
					Code    string `json:"code"`
					Message string `json:"message"`
				} `json:"error"`
			}
			if err := json.Unmarshal(raw, &env); err != nil {
				t.Fatalf("decode envelope: %v (%s)", err, raw)
			}
			if env.Error.Code != codeUpstreamTemplateRender || !strings.Contains(env.Error.Message, "Unexpected message role") {
				t.Fatalf("envelope = %s, want code %q carrying the Jinja reason", raw, codeUpstreamTemplateRender)
			}
			if got := atomic.LoadInt32(&hits); got != 1 {
				t.Fatalf("upstream attempts = %d, want exactly 1", got)
			}
		})
	}
}

func TestLiveLlamaBufferedTemplateRender500(t *testing.T) {
	base := os.Getenv("FAK_LIVE_LLAMA_URL")
	if base == "" {
		t.Skip("set FAK_LIVE_LLAMA_URL to a llama-server /v1 base to run the live buffered template-500 witness")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	_, err := agent.NewHTTPPlanner(base, os.Getenv("FAK_LIVE_LLAMA_MODEL"), "").
		Complete(ctx, []agent.Message{{Role: "narrator", Content: "once upon a time"}}, nil)
	var se *agent.UpstreamStatusError
	if !errors.As(err, &se) {
		t.Fatalf("err = %v, want an *UpstreamStatusError from the template render", err)
	}
	status, code, msg := upstreamErrorStatus(err)
	t.Logf("live buffered: upstream HTTP %d -> client (%d, %q, %q)", se.Status, status, code, msg)
	if code != codeUpstreamTemplateRender {
		t.Fatalf("code = %q, want %q (upstream body %q)", code, codeUpstreamTemplateRender, se.Body)
	}
}
