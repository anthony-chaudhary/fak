package gateway

import (
	"bufio"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/modelengine"
)

func TestConfiguredInKernelPlannerEnablesSelectedMetalMTP(t *testing.T) {
	t.Setenv("FAK_SPECULATIVE", " mtp ")
	planner := newInKernelChatPlanner(Config{
		InKernelModel: model.NewSynthetic(model.Config{
			ModelType:  "qwen3_5_text",
			LayerTypes: []string{"linear_attention", "full_attention"},
		}),
		Metal: true,
	}, "qwen38-metal-mtp", t.Logf)
	inKernel := planner.(*agent.InKernelPlanner)
	if inKernel.MetalMTPCoordinator() == nil {
		t.Fatal("FAK_SPECULATIVE=mtp did not enable the Metal MTP coordinator")
	}
	t.Cleanup(inKernel.DisableMetalMTP)
}

func TestConfiguredInKernelPlannerLeavesIneligiblePathsUnchanged(t *testing.T) {
	hybrid := func() *model.Model {
		return model.NewSynthetic(model.Config{
			ModelType:  "qwen3_5_text",
			LayerTypes: []string{"linear_attention", "full_attention"},
		})
	}
	tests := []struct {
		name    string
		selectM string
		cfg     Config
	}{
		{name: "unselected", selectM: "", cfg: Config{InKernelModel: hybrid(), Metal: true}},
		{name: "non-metal", selectM: "mtp", cfg: Config{InKernelModel: hybrid()}},
		{name: "device-backend-is-not-metal-session", selectM: "mtp", cfg: Config{InKernelModel: hybrid(), Metal: true, Backend: compute.Default()}},
		{name: "non-hybrid", selectM: "mtp", cfg: Config{InKernelModel: model.NewSynthetic(model.Config{
			ModelType:        "qwen3_5_text",
			LayerTypes:       []string{"full_attention"},
			HiddenSize:       64,
			IntermediateSize: 128,
			VocabSize:        32,
			NumHeads:         4,
			NumKVHeads:       2,
			HeadDim:          16,
			NumLayers:        1,
		}), Metal: true}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("FAK_SPECULATIVE", tt.selectM)
			planner := newInKernelChatPlanner(tt.cfg, "ineligible", t.Logf)
			if got := planner.(*agent.InKernelPlanner).MetalMTPCoordinator(); got != nil {
				t.Fatalf("ineligible path installed Metal MTP coordinator: %#v", got)
			}
		})
	}
}

func TestChatCompletionsMetalMTPSpeculativeHeaderAndDispatch(t *testing.T) {
	if !model.Qwen35MetalGDNPreprojectedSequenceAvailable() {
		t.Skip("Metal hybrid prefill requires darwin/arm64 with cgo")
	}
	abi.RegisterEngine(modelengine.EngineID, modelengine.Default)
	t.Setenv("FAK_INKERNEL_RADIX", "off")
	t.Setenv("FAK_INKERNEL_MAX_TOKENS", "4")

	cfg := gatewayQwen35MetalReceiptConfig()
	cfg.MTPNumHiddenLayers = 1
	m := model.NewSynthetic(cfg)
	m.Quantize()

	srv, err := New(Config{
		InKernelModel: m,
		Tokenizer:     newByteLevelTokenizer(t),
		Model:         "qwen38-metal",
		Metal:         true,
		MetalMTP:      true,
	})
	if err != nil {
		t.Fatalf("New failed: %v", err)
	}

	coord := srv.MetalMTPCoordinator()
	if coord == nil {
		t.Fatal("expected non-nil MetalMTPCoordinator on server")
	}
	// MetalMTP config constructs the coordinator but intentionally remains
	// evidence-gated. This execution witness takes the explicit operator route so
	// the request is admitted and can prove actual draft generation.
	srv.SetMetalMTPCoordinator(coord)

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	payload := `{"model":"qwen38-metal","messages":[{"role":"user","content":"HI"}],"temperature":0}`
	resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(payload))
	if err != nil {
		t.Fatalf("POST /v1/chat/completions: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		t.Fatalf("status = %d, want 200; body = %s", resp.StatusCode, string(body))
	}

	if got := resp.Header.Get(HeaderSpeculative); got != SpeculativeMTPMetal {
		t.Fatalf("header %s = %q, want %q", HeaderSpeculative, got, SpeculativeMTPMetal)
	}
	if got := resp.Header.Get("x-fak-speculative"); got != "mtp-metal" {
		t.Fatalf("header x-fak-speculative = %q, want %q", got, "mtp-metal")
	}

	var chatResp ChatResponse
	if err := json.NewDecoder(resp.Body).Decode(&chatResp); err != nil {
		t.Fatalf("failed to decode response JSON: %v", err)
	}
	if len(chatResp.Choices) == 0 {
		t.Fatal("expected at least one choice in chat response")
	}

	stats := coord.Stats()
	if stats.TotalGenerated == 0 {
		t.Fatal("expected MetalMTPCoordinator TotalGenerated > 0 after completions dispatch")
	}
}

func TestChatCompletionsMetalMTPStreamingHeaderAndDispatch(t *testing.T) {
	if !model.Qwen35MetalGDNPreprojectedSequenceAvailable() {
		t.Skip("Metal hybrid prefill requires darwin/arm64 with cgo")
	}
	abi.RegisterEngine(modelengine.EngineID, modelengine.Default)
	t.Setenv("FAK_INKERNEL_RADIX", "off")
	t.Setenv("FAK_INKERNEL_MAX_TOKENS", "4")

	cfg := gatewayQwen35MetalReceiptConfig()
	cfg.MTPNumHiddenLayers = 1
	m := model.NewSynthetic(cfg)
	m.Quantize()

	srv, err := New(Config{
		InKernelModel: m,
		Tokenizer:     newByteLevelTokenizer(t),
		Model:         "qwen38-metal",
		Metal:         true,
		MetalMTP:      true,
	})
	if err != nil {
		t.Fatalf("New failed: %v", err)
	}
	coord := srv.MetalMTPCoordinator()
	if coord == nil {
		t.Fatal("expected non-nil MetalMTPCoordinator on server")
	}
	srv.SetMetalMTPCoordinator(coord)

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	payload := `{"model":"qwen38-metal","messages":[{"role":"user","content":"HI"}],"temperature":0,"stream":true}`
	req, err := http.NewRequest(http.MethodPost, ts.URL+"/v1/chat/completions", strings.NewReader(payload))
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")

	client := &http.Client{}
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("POST /v1/chat/completions stream: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		t.Fatalf("status = %d, want 200; body = %s", resp.StatusCode, string(body))
	}

	if got := resp.Header.Get(HeaderSpeculative); got != SpeculativeMTPMetal {
		t.Fatalf("stream header %s = %q, want %q", HeaderSpeculative, got, SpeculativeMTPMetal)
	}

	scanner := bufio.NewScanner(resp.Body)
	var chunks []string
	sawDone := false
	for scanner.Scan() {
		line := scanner.Text()
		if strings.HasPrefix(line, "data: ") {
			data := strings.TrimPrefix(line, "data: ")
			if strings.TrimSpace(data) == "[DONE]" {
				sawDone = true
				break
			}
			chunks = append(chunks, data)
		}
	}
	if err := scanner.Err(); err != nil {
		t.Fatalf("reading stream: %v", err)
	}
	if !sawDone {
		t.Fatal("stream did not end with [DONE]")
	}
	if len(chunks) == 0 {
		t.Fatal("expected stream chunks before [DONE]")
	}
	if stats := coord.Stats(); stats.TotalGenerated == 0 {
		t.Fatal("expected MetalMTPCoordinator TotalGenerated > 0 after streaming completions dispatch")
	}
}

func TestChatCompletionsWithoutMetalMTPDoesNotEmitHeader(t *testing.T) {
	abi.RegisterEngine(modelengine.EngineID, modelengine.Default)
	t.Setenv("FAK_INKERNEL_RADIX", "off")
	t.Setenv("FAK_INKERNEL_MAX_TOKENS", "2")

	cfg := gatewayQwen35MetalReceiptConfig()
	m := model.NewSynthetic(cfg)
	m.Quantize()

	srv, err := New(Config{
		InKernelModel:   m,
		Tokenizer:       newByteLevelTokenizer(t),
		Model:           "non-mtp-model",
		Metal:           false,
		DisableMetalMTP: true,
	})
	if err != nil {
		t.Fatalf("New failed: %v", err)
	}

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	payload := `{"model":"non-mtp-model","messages":[{"role":"user","content":"hi"}],"temperature":0}`
	resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(payload))
	if err != nil {
		t.Fatalf("POST /v1/chat/completions: %v", err)
	}
	defer resp.Body.Close()

	if got := resp.Header.Get(HeaderSpeculative); got != "" {
		t.Fatalf("expected empty header %s, got %q", HeaderSpeculative, got)
	}
}

func TestDualPlannerMetalMTPHeaderRouting(t *testing.T) {
	t.Setenv("FAK_INKERNEL_RADIX", "off")
	t.Setenv("FAK_INKERNEL_MAX_TOKENS", "4")

	m := model.NewSyntheticQwen38MTP()
	m.Quantize()

	localPlanner := agent.NewInKernelPlanner(m, newByteLevelTokenizer(t), "local", false, nil, false)
	coord, err := model.NewMetalMTPCoordinator(nil, model.DefaultMetalMTPConfig())
	if err != nil {
		t.Fatalf("NewMetalMTPCoordinator: %v", err)
	}
	localPlanner.SetMetalMTPCoordinator(coord)

	proxyPlanner := agent.NewMockPlanner("remote-model")
	dual, err := NewDualPlanner(proxyPlanner, localPlanner, "local")
	if err != nil {
		t.Fatalf("NewDualPlanner: %v", err)
	}

	srv := &Server{
		model:   "remote-model",
		planner: dual,
	}

	if !srv.isMetalMTPActive("local") {
		t.Fatal("expected isMetalMTPActive('local') == true")
	}
	if srv.isMetalMTPActive("remote-model") {
		t.Fatal("expected isMetalMTPActive('remote-model') == false")
	}
}

func TestChatCompletionsResponsesWireParity(t *testing.T) {
	var captured []map[string]json.RawMessage
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]json.RawMessage
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Fatalf("decode upstream body: %v", err)
		}
		captured = append(captured, body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"chatcmpl-1","object":"chat.completion","model":"gpt-4o","choices":[{"index":0,"message":{"role":"assistant","content":"{\"ok\":true}"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}`))
	}))
	defer up.Close()

	srv := newTestServerWithConfig(t, Config{
		EngineID: "test",
		Model:    "o3-mini",
		BaseURL:  up.URL + "/v1",
		Provider: string(agent.ProviderOpenAI),
	})
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	chatPayload := `{"model":"o3-mini","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}],"tool_choice":"required","response_format":{"type":"json_schema","json_schema":{"name":"out","schema":{"type":"object","properties":{}}}},"reasoning_effort":"high"}`
	resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(chatPayload))
	if err != nil {
		t.Fatalf("POST /v1/chat/completions: %v", err)
	}
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		t.Fatalf("chat status = %d, want 200: %s", resp.StatusCode, b)
	}
	resp.Body.Close()

	responsesPayload := `{"model":"o3-mini","input":"hi","tools":[{"type":"function","name":"lookup","parameters":{"type":"object"}}],"tool_choice":"required","text":{"format":{"type":"json_schema","name":"out","schema":{"type":"object","properties":{}}}},"reasoning":{"effort":"high"}}`
	resp2, err := http.Post(ts.URL+"/v1/responses", "application/json", strings.NewReader(responsesPayload))
	if err != nil {
		t.Fatalf("POST /v1/responses: %v", err)
	}
	resp2.Body.Close()
	if resp2.StatusCode != http.StatusOK {
		t.Fatalf("responses status = %d, want 200", resp2.StatusCode)
	}

	if len(captured) != 2 {
		t.Fatalf("captured %d upstream calls, want 2", len(captured))
	}
	for i, body := range captured {
		if string(body["tool_choice"]) != `"required"` {
			t.Fatalf("call %d tool_choice = %s, want \"required\"", i, body["tool_choice"])
		}
		if len(body["response_format"]) == 0 {
			t.Fatalf("call %d missing response_format", i)
		}
		if string(body["reasoning_effort"]) != `"high"` {
			t.Fatalf("call %d reasoning_effort = %s, want \"high\"", i, body["reasoning_effort"])
		}
		for _, leaked := range []string{"text", "reasoning", "fak", "input"} {
			if _, ok := body[leaked]; ok {
				t.Fatalf("call %d leaked schema key %q: %s", i, leaked, body[leaked])
			}
		}
	}
}
