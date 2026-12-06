package gateway

import (
	"bufio"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/modelengine"
)

type countedLoopbackUpstream struct {
	server *httptest.Server
	calls  atomic.Int64
	mu     sync.Mutex
	models []string
}

func newCountedLoopbackUpstream(t *testing.T) *countedLoopbackUpstream {
	t.Helper()
	u := &countedLoopbackUpstream{}
	u.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		u.calls.Add(1)
		var req struct {
			Model  string `json:"model"`
			Stream bool   `json:"stream"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		u.mu.Lock()
		u.models = append(u.models, req.Model)
		u.mu.Unlock()
		if req.Stream {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: {\"id\":\"up-stream\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"proxy-served\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"from-proxy\"},\"finish_reason\":null}]}\n\n")
			_, _ = io.WriteString(w, "data: {\"id\":\"up-stream\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"proxy-served\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2,\"total_tokens\":5}}\n\n")
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"up-buf","object":"chat.completion","created":1,"model":"proxy-served","choices":[{"index":0,"message":{"role":"assistant","content":"from-proxy"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}`)
	}))
	t.Cleanup(u.server.Close)
	return u
}

func newDualAliasSyntheticGateway(t *testing.T, localModelID string) (*Server, *httptest.Server, *countedLoopbackUpstream) {
	t.Helper()
	abi.RegisterEngine(modelengine.EngineID, modelengine.Default)
	t.Setenv("FAK_INKERNEL_RADIX", "off")
	t.Setenv("FAK_SEED", "9070")

	cfg := kvmmuSynthCfg()
	cfg.EOSTokenID = -1
	m := model.NewSynthetic(cfg)
	m.Quantize()
	tok := newByteLevelTokenizer(t)

	up := newCountedLoopbackUpstream(t)
	srv, err := New(Config{
		Model:         "api-default",
		BaseURL:       up.server.URL + "/v1",
		APIKey:        "test-key",
		Provider:      string(agent.ProviderOpenAI),
		InKernelModel: m,
		Tokenizer:     tok,
		LocalModelID:  localModelID,
	})
	if err != nil {
		t.Fatalf("gateway.New: %v", err)
	}
	t.Cleanup(srv.Close)

	gw := httptest.NewServer(srv.Handler())
	t.Cleanup(gw.Close)
	return srv, gw, up
}

func TestDualPlannerNativeCatalogAliasGatewayRouting(t *testing.T) {
	srv, gw, up := newDualAliasSyntheticGateway(t, "qwen38:27b-q4")
	reporter, ok := srv.planner.(agent.NativePhaseReporter)
	if !ok {
		t.Fatalf("dual planner %T does not implement NativePhaseReporter", srv.planner)
	}

	const wantTokens = 4
	localAliases := []string{
		"qwen38:27b-q4",
		"qwen38:27b",
		"Qwen38",
		"  qwen38:27b-q4_k_m  ",
		"qwen38:q4",
		"local",
	}

	for _, alias := range localAliases {
		t.Run("buffered/"+strings.TrimSpace(alias), func(t *testing.T) {
			before := up.calls.Load()
			zero := 0.0
			body, err := json.Marshal(ChatRequest{
				Model:       alias,
				Messages:    []agent.Message{{Role: agent.RoleUser, Content: "route check"}},
				MaxTokens:   wantTokens,
				Temperature: &zero,
				Fak:         &FakRequestExt{NativeInferenceReceipt: true},
			})
			if err != nil {
				t.Fatal(err)
			}
			httpResp, err := gw.Client().Post(gw.URL+"/v1/chat/completions", "application/json", strings.NewReader(string(body)))
			if err != nil {
				t.Fatalf("POST /v1/chat/completions: %v", err)
			}
			rawBody, _ := io.ReadAll(httpResp.Body)
			httpResp.Body.Close()

			if httpResp.StatusCode != http.StatusOK {
				t.Fatalf("status = %d, want 200; body=%s", httpResp.StatusCode, rawBody)
			}
			if got := up.calls.Load() - before; got != 0 {
				t.Fatalf("upstream calls = %d, want 0 for equivalent local alias %q", got, alias)
			}

			var chatResp ChatResponse
			if err := json.Unmarshal(rawBody, &chatResp); err != nil {
				t.Fatalf("decode response: %v (%s)", err, rawBody)
			}
			if chatResp.Fak == nil || chatResp.Fak.NativeInferenceReceipt == nil {
				t.Fatalf("missing request-bound native_inference_receipt: %s", rawBody)
			}
			receipt := chatResp.Fak.NativeInferenceReceipt
			if receipt.Engine != "inkernel" || receipt.Planner != "inkernel" || receipt.Owner != "fak" {
				t.Fatalf("receipt identity = %+v, want inkernel/fak", receipt)
			}
			if len(receipt.TokenIDs) != wantTokens || chatResp.Usage.CompletionTokens != wantTokens {
				t.Fatalf("token_ids=%d completion_tokens=%d, want %d", len(receipt.TokenIDs), chatResp.Usage.CompletionTokens, wantTokens)
			}

			traceID := strings.TrimSpace(httpResp.Header.Get(traceHeader))
			if traceID == "" {
				t.Fatal("missing response trace header")
			}
			obs, found := reporter.NativePhaseObservation(traceID)
			if !found || obs.TraceID != traceID || !obs.Completed || obs.FirstDraw == nil {
				t.Fatalf("NativePhaseObservation(%q) = (%+v, %v), want completed native execution bound to trace", traceID, obs, found)
			}
		})

		t.Run("stream/"+strings.TrimSpace(alias), func(t *testing.T) {
			before := up.calls.Load()
			body, err := json.Marshal(map[string]any{
				"model":          alias,
				"stream":         true,
				"stream_options": map[string]bool{"include_usage": true},
				"messages":       []map[string]string{{"role": "user", "content": "stream check"}},
				"max_tokens":     wantTokens,
				"temperature":    0,
			})
			if err != nil {
				t.Fatal(err)
			}
			httpResp, err := gw.Client().Post(gw.URL+"/v1/chat/completions", "application/json", strings.NewReader(string(body)))
			if err != nil {
				t.Fatalf("POST stream /v1/chat/completions: %v", err)
			}
			rawStream, _ := io.ReadAll(httpResp.Body)
			httpResp.Body.Close()

			if httpResp.StatusCode != http.StatusOK {
				t.Fatalf("status = %d, want 200; body=%s", httpResp.StatusCode, rawStream)
			}
			if got := up.calls.Load() - before; got != 0 {
				t.Fatalf("upstream calls = %d, want 0 for streamed local alias %q", got, alias)
			}

			sawDone, completionTokens := parseSSEUsageAndDone(t, rawStream)
			if !sawDone || completionTokens != wantTokens {
				t.Fatalf("sawDone=%v completionTokens=%d, want true/%d; stream=%s", sawDone, completionTokens, wantTokens, rawStream)
			}

			traceID := strings.TrimSpace(httpResp.Header.Get(traceHeader))
			if traceID == "" {
				t.Fatal("missing response trace header on stream")
			}
			obs, found := reporter.NativePhaseObservation(traceID)
			if !found || obs.TraceID != traceID || !obs.Completed || obs.FirstDraw == nil {
				t.Fatalf("stream NativePhaseObservation(%q) = (%+v, %v), want completed native execution bound to trace", traceID, obs, found)
			}
		})
	}

	proxyCases := []struct {
		name  string
		model string
	}{
		{name: "omitted", model: ""},
		{name: "proxy-default", model: "api-default"},
		{name: "unknown", model: "gpt-77"},
		{name: "unlisted-family-variant", model: "qwen38:70b"},
		{name: "different-quant-q2k", model: "qwen38:27b-q2k"},
		{name: "different-artifact-fp8", model: "qwen38:27b-fp8"},
	}

	for _, tc := range proxyCases {
		for _, stream := range []bool{false, true} {
			mode := "buffered"
			if stream {
				mode = "stream"
			}
			t.Run("proxy/"+mode+"/"+tc.name, func(t *testing.T) {
				before := up.calls.Load()
				reqPayload := map[string]any{
					"messages": []map[string]string{{"role": "user", "content": "proxy check"}},
					"stream":   stream,
				}
				if tc.model != "" {
					reqPayload["model"] = tc.model
				}
				body, err := json.Marshal(reqPayload)
				if err != nil {
					t.Fatal(err)
				}
				httpResp, err := gw.Client().Post(gw.URL+"/v1/chat/completions", "application/json", strings.NewReader(string(body)))
				if err != nil {
					t.Fatalf("POST /v1/chat/completions: %v", err)
				}
				rawBody, _ := io.ReadAll(httpResp.Body)
				httpResp.Body.Close()

				if httpResp.StatusCode != http.StatusOK {
					t.Fatalf("status = %d, want 200; body=%s", httpResp.StatusCode, rawBody)
				}
				if got := up.calls.Load() - before; got != 1 {
					t.Fatalf("upstream calls = %d, want 1 for proxy model %q (stream=%v)", got, tc.model, stream)
				}
				traceID := strings.TrimSpace(httpResp.Header.Get(traceHeader))
				if traceID != "" {
					if _, found := reporter.NativePhaseObservation(traceID); found {
						t.Fatalf("proxy request %q unexpectedly recorded native phase observation for trace %q", tc.model, traceID)
					}
				}
			})
		}
	}
}

func TestDualPlannerAliasExpansionControls(t *testing.T) {
	t.Run("generic planner does not expand catalog aliases", func(t *testing.T) {
		proxy := &dualSide{id: "api-default"}
		local := &dualSide{id: "qwen38:27b-q4"}
		d, err := NewDualPlanner(proxy, local, "qwen38:27b-q4")
		if err != nil {
			t.Fatal(err)
		}
		if !d.RoutesLocal("qwen38:27b-q4") || !d.RoutesLocal("local") {
			t.Fatal("literal configured id and local alias must still route local")
		}
		for _, alias := range []string{"qwen38:27b", "qwen38", "qwen38:q4"} {
			if d.RoutesLocal(alias) {
				t.Fatalf("generic non-InKernelPlanner unexpectedly expanded %q", alias)
			}
		}
	})

	t.Run("custom local label does not expand catalog aliases", func(t *testing.T) {
		_, gw, up := newDualAliasSyntheticGateway(t, "custom-local-slot")
		before := up.calls.Load()
		httpResp, err := gw.Client().Post(
			gw.URL+"/v1/chat/completions",
			"application/json",
			strings.NewReader(`{"model":"qwen38:27b","messages":[{"role":"user","content":"hi"}]}`),
		)
		if err != nil {
			t.Fatal(err)
		}
		_, _ = io.ReadAll(httpResp.Body)
		httpResp.Body.Close()
		if httpResp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d, want 200", httpResp.StatusCode)
		}
		if got := up.calls.Load() - before; got != 1 {
			t.Fatalf("upstream calls = %d, want 1 when configured LocalModelID is custom label", got)
		}
	})

	t.Run("catalog localID argument does not expand when InKernelPlanner Model differs", func(t *testing.T) {
		proxy := &dualSide{id: "api-default"}
		ik := agent.NewInKernelPlanner(&model.Model{}, newByteLevelTokenizer(t), "custom-native-model", false, nil, false)
		d, err := NewDualPlanner(proxy, ik, "qwen38:27b-q4")
		if err != nil {
			t.Fatal(err)
		}
		if !d.RoutesLocal("qwen38:27b-q4") || !d.RoutesLocal("custom-native-model") || !d.RoutesLocal("local") {
			t.Fatal("explicit localID, ik.Model(), and literal local must route local")
		}
		if d.RoutesLocal("qwen38:27b") || d.RoutesLocal("qwen38") {
			t.Fatal("unrelated custom ik.Model() must not expand catalog aliases from localID")
		}
	})

	t.Run("typed nil InKernelPlanner is rejected", func(t *testing.T) {
		var nilIK *agent.InKernelPlanner
		if _, err := NewDualPlanner(&dualSide{id: "api"}, nilIK, "qwen38:27b-q4"); err == nil {
			t.Fatal("expected error for typed-nil *agent.InKernelPlanner")
		}
	})
}

func parseSSEUsageAndDone(t *testing.T, raw []byte) (bool, int) {
	t.Helper()
	scanner := bufio.NewScanner(strings.NewReader(string(raw)))
	sawDone := false
	completionTokens := 0
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if payload == "[DONE]" {
			sawDone = true
			continue
		}
		var chunk ChatStreamResponse
		if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
			t.Fatalf("unmarshal SSE chunk %q: %v", payload, err)
		}
		if chunk.Usage != nil && chunk.Usage.CompletionTokens > 0 {
			completionTokens = chunk.Usage.CompletionTokens
		}
	}
	if err := scanner.Err(); err != nil {
		t.Fatalf("scan SSE: %v", err)
	}
	return sawDone, completionTokens
}
