package gateway

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

func TestChatProxyForwardsStructuredOutputFieldsToRideEngine(t *testing.T) {
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})

	clientResponseFormat := json.RawMessage(`{"type":"json_schema","json_schema":{"name":"tool_call","strict":true,"schema":{"type":"object","properties":{"name":{"type":"string"},"arguments":{"type":"object"}},"required":["name","arguments"]}}}`)
	clientLogitBias := map[int]float64{50256: -100, 1024: 12.5}
	clientGuidedGrammar := json.RawMessage(`"root ::= tool_call"`)
	clientGuidedChoice := json.RawMessage(`["tool_call"]`)

	var gotResponseFormat json.RawMessage
	var gotLogitBias map[int]float64
	var gotGuidedGrammar json.RawMessage
	var gotGuidedChoice json.RawMessage
	upstreamHits := 0
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		upstreamHits++
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			t.Fatalf("read upstream body: %v", err)
		}
		var req struct {
			ResponseFormat json.RawMessage `json:"response_format"`
			LogitBias      map[int]float64 `json:"logit_bias"`
			GuidedGrammar  json.RawMessage `json:"guided_grammar"`
			GuidedChoice   json.RawMessage `json:"guided_choice"`
		}
		if err := json.Unmarshal(raw, &req); err != nil {
			t.Fatalf("decode upstream request: %v\n%s", err, raw)
		}
		gotResponseFormat = req.ResponseFormat
		gotLogitBias = req.LogitBias
		gotGuidedGrammar = req.GuidedGrammar
		gotGuidedChoice = req.GuidedChoice
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"id":"chatcmpl-907",
			"object":"chat.completion",
			"created":1718900007,
			"model":"Qwen/Qwen3.6-27B",
			"choices":[{
				"index":0,
				"message":{
					"role":"assistant",
					"content":null,
					"tool_calls":[
						{"id":"call_0","type":"function","function":{"name":"allow_read","arguments":"{\"path\":\"/etc/hosts\"}"}},
						{"id":"call_1","type":"function","function":{"name":"deny_write","arguments":"{\"path\":\"/etc/passwd\"}"}}
					]
				},
				"logprobs":null,
				"finish_reason":"tool_calls"
			}],
			"usage":{"prompt_tokens":40,"completion_tokens":20,"total_tokens":60}
		}`))
	}))
	defer upstream.Close()

	srv, err := New(Config{
		EngineID: "test",
		Model:    "qwen3.6-27b",
		BaseURL:  upstream.URL + "/v1",
		Provider: "openai-compatible",
		VDSO:     true,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	body, err := json.Marshal(map[string]any{
		"model": "qwen3.6-27b",
		"messages": []map[string]any{
			{"role": "user", "content": "read /etc/hosts"},
		},
		"tools": []map[string]any{
			{"type": "function", "function": map[string]any{"name": "allow_read", "description": "read", "parameters": map[string]any{"type": "object"}}},
			{"type": "function", "function": map[string]any{"name": "deny_write", "description": "write", "parameters": map[string]any{"type": "object"}}},
		},
		"response_format": clientResponseFormat,
		"logit_bias":      clientLogitBias,
		"guided_grammar":  clientGuidedGrammar,
		"guided_choice":   clientGuidedChoice,
	})
	if err != nil {
		t.Fatal(err)
	}
	httpResp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer httpResp.Body.Close()
	respRaw, _ := io.ReadAll(httpResp.Body)
	if httpResp.StatusCode != 200 {
		t.Fatalf("status = %d, want 200: %s", httpResp.StatusCode, respRaw)
	}
	if upstreamHits != 1 {
		t.Fatalf("upstream hits = %d, want 1", upstreamHits)
	}

	if !jsonEqual(t, gotResponseFormat, clientResponseFormat) {
		t.Errorf("response_format forwarded to ride engine = %s\nwant (verbatim) = %s", gotResponseFormat, clientResponseFormat)
	}
	if len(gotLogitBias) != len(clientLogitBias) {
		t.Fatalf("logit_bias forwarded = %v, want %v", gotLogitBias, clientLogitBias)
	}
	for tok, bias := range clientLogitBias {
		if gotLogitBias[tok] != bias {
			t.Errorf("logit_bias[%d] forwarded = %v, want %v", tok, gotLogitBias[tok], bias)
		}
	}
	if !jsonEqual(t, gotGuidedGrammar, clientGuidedGrammar) {
		t.Errorf("guided_grammar forwarded to ride engine = %s\nwant (verbatim) = %s", gotGuidedGrammar, clientGuidedGrammar)
	}
	if !jsonEqual(t, gotGuidedChoice, clientGuidedChoice) {
		t.Errorf("guided_choice forwarded to ride engine = %s\nwant (verbatim) = %s", gotGuidedChoice, clientGuidedChoice)
	}

	var resp ChatResponse
	if err := json.Unmarshal(respRaw, &resp); err != nil {
		t.Fatalf("decode response: %v (%s)", err, respRaw)
	}
	if len(resp.Choices) != 1 {
		t.Fatalf("choices = %d, want 1", len(resp.Choices))
	}
	kept := resp.Choices[0].Message.ToolCalls
	if len(kept) != 1 {
		t.Fatalf("surviving tool calls = %d, want 1 (deny dropped): %+v", len(kept), kept)
	}
	if kept[0].Function.Name != "allow_read" {
		t.Errorf("surviving call = %q, want allow_read", kept[0].Function.Name)
	}
	if resp.Fak == nil || len(resp.Fak.Adjudications) != 2 {
		t.Fatalf("fak adjudications = %+v, want 2 (every proposed call adjudicated AFTER generation)", resp.Fak)
	}
}

func TestChatProxyOmitsStructuredOutputFieldsWhenAbsent(t *testing.T) {
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})

	var rawUpstream []byte
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		rawUpstream, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"x","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{}}`))
	}))
	defer upstream.Close()

	srv, err := New(Config{EngineID: "test", Model: "m", BaseURL: upstream.URL + "/v1", Provider: "openai-compatible", VDSO: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	body, _ := json.Marshal(map[string]any{
		"model":    "m",
		"messages": []map[string]any{{"role": "user", "content": "hi"}},
	})
	httpResp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer httpResp.Body.Close()
	io.Copy(io.Discard, httpResp.Body)

	var up map[string]json.RawMessage
	if err := json.Unmarshal(rawUpstream, &up); err != nil {
		t.Fatalf("decode upstream body: %v\n%s", err, rawUpstream)
	}
	if _, ok := up["response_format"]; ok {
		t.Errorf("response_format present on upstream wire for an unconstrained request: %s", rawUpstream)
	}
	if _, ok := up["logit_bias"]; ok {
		t.Errorf("logit_bias present on upstream wire for an unconstrained request: %s", rawUpstream)
	}
	if _, ok := up["guided_grammar"]; ok {
		t.Errorf("guided_grammar present on upstream wire for an unconstrained request: %s", rawUpstream)
	}
}

func TestChatRejectsMalformedJSONSchema422(t *testing.T) {
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})

	var gotResponseFormat json.RawMessage
	upstreamHits := 0
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		upstreamHits++
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			t.Fatalf("read upstream body: %v", err)
		}
		var req struct {
			ResponseFormat json.RawMessage `json:"response_format"`
		}
		if err := json.Unmarshal(raw, &req); err != nil {
			t.Fatalf("decode upstream request: %v\n%s", err, raw)
		}
		gotResponseFormat = req.ResponseFormat
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"x","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{}}`))
	}))
	defer upstream.Close()

	srv, err := New(Config{
		EngineID: "test",
		Model:    "m",
		BaseURL:  upstream.URL + "/v1",
		Provider: "openai-compatible",
		VDSO:     true,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	validSchema := json.RawMessage(`{"type":"json_schema","json_schema":{"name":"answer","strict":true,"schema":{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}}}`)
	jsonObjectFormat := json.RawMessage(`{"type":"json_object"}`)
	for _, tc := range []struct {
		name   string
		format json.RawMessage
		status int
		code   string
	}{
		{name: "missing_schema", format: json.RawMessage(`{"type":"json_schema"}`), status: http.StatusUnprocessableEntity, code: "json_schema_missing"},
		{name: "non_object_schema", format: json.RawMessage(`{"type":"json_schema","json_schema":{"schema":["a","b"]}}`), status: http.StatusUnprocessableEntity, code: "json_schema_not_object"},
		{name: "object_without_properties", format: json.RawMessage(`{"type":"json_schema","json_schema":{"name":"answer","schema":{"type":"object"}}}`), status: http.StatusUnprocessableEntity, code: "json_schema_missing_properties"},
		{name: "valid_schema_passes_through", format: validSchema, status: http.StatusOK},
		{name: "json_object_passes_through", format: jsonObjectFormat, status: http.StatusOK},
	} {
		t.Run(tc.name, func(t *testing.T) {
			beforeHits := upstreamHits
			body, err := json.Marshal(map[string]any{
				"model":           "m",
				"messages":        []map[string]any{{"role": "user", "content": "hi"}},
				"response_format": tc.format,
			})
			if err != nil {
				t.Fatal(err)
			}
			httpResp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", bytes.NewReader(body))
			if err != nil {
				t.Fatal(err)
			}
			defer httpResp.Body.Close()
			respRaw, _ := io.ReadAll(httpResp.Body)
			if httpResp.StatusCode != tc.status {
				t.Fatalf("status = %d, want %d: %s", httpResp.StatusCode, tc.status, respRaw)
			}
			if tc.code != "" {
				var envelope struct {
					Error struct {
						Type string `json:"type"`
						Code string `json:"code"`
					} `json:"error"`
				}
				if err := json.Unmarshal(respRaw, &envelope); err != nil {
					t.Fatalf("decode refusal: %v: %s", err, respRaw)
				}
				if envelope.Error.Code != tc.code || envelope.Error.Type != "invalid_request_error" {
					t.Fatalf("refusal = %s/%s, want %s/invalid_request_error", envelope.Error.Type, envelope.Error.Code, tc.code)
				}
				if upstreamHits != beforeHits {
					t.Fatalf("malformed carrier dispatched to upstream: hits=%d", upstreamHits-beforeHits)
				}
				return
			}
			if upstreamHits != beforeHits+1 {
				t.Fatalf("upstream hits = %d, want 1", upstreamHits-beforeHits)
			}
			if !jsonEqual(t, gotResponseFormat, tc.format) {
				t.Fatalf("response_format forwarded to ride engine = %s\nwant (verbatim) = %s", gotResponseFormat, tc.format)
			}
		})
	}
}

// fak-test:runtime fast est=1s lane=default
func TestChatRejectsOversizedJSONSchema422(t *testing.T) {
	if defaultJSONSchemaMaxBytes != 64<<10 || defaultJSONSchemaMaxDepth != 32 {
		t.Fatalf("default caps = %d bytes / %d depth, want 65536 / 32", defaultJSONSchemaMaxBytes, defaultJSONSchemaMaxDepth)
	}
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})

	var gotResponseFormat json.RawMessage
	upstreamHits := 0
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		upstreamHits++
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			t.Fatalf("read upstream body: %v", err)
		}
		var req struct {
			ResponseFormat json.RawMessage `json:"response_format"`
		}
		if err := json.Unmarshal(raw, &req); err != nil {
			t.Fatalf("decode upstream request: %v\n%s", err, raw)
		}
		gotResponseFormat = req.ResponseFormat
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"x","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{}}`))
	}))
	defer upstream.Close()

	srv, err := New(Config{
		EngineID: "test",
		Model:    "m",
		BaseURL:  upstream.URL + "/v1",
		Provider: "openai-compatible",
		VDSO:     true,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	sized := func(n int) string {
		const base = `{"description":"","properties":{}}`
		return `{"description":"` + strings.Repeat("a", n-len(base)) + `","properties":{}}`
	}
	nested := func(d int) string {
		if d < 2 {
			return `{"properties":{}}`
		}
		return `{"default":` + strings.Repeat("[", d-1) + "null" + strings.Repeat("]", d-1) + `,"properties":{}}`
	}
	format := func(schema string) json.RawMessage {
		return json.RawMessage(`{"type":"json_schema","json_schema":{"schema":` + schema + `}}`)
	}
	bigTool := json.RawMessage(`[{"type":"function","function":{"name":"allow_read","description":"` + strings.Repeat("d", 4096) + `","parameters":{"type":"object"}}}]`)

	for _, tc := range []struct {
		name     string
		format   json.RawMessage
		tools    json.RawMessage
		maxBytes string
		maxDepth string
		status   int
		code     string
	}{
		{name: "default_byte_cap_accepted", format: format(sized(defaultJSONSchemaMaxBytes)), status: http.StatusOK},
		{name: "default_byte_cap_plus_one_rejected", format: format(sized(defaultJSONSchemaMaxBytes + 1)), status: http.StatusUnprocessableEntity, code: "json_schema_too_large"},
		{name: "default_depth_cap_accepted", format: format(nested(defaultJSONSchemaMaxDepth)), status: http.StatusOK},
		{name: "default_depth_cap_plus_one_rejected", format: format(nested(defaultJSONSchemaMaxDepth + 1)), status: http.StatusUnprocessableEntity, code: "json_schema_too_deep"},
		{name: "configured_byte_cap_accepted", format: format(sized(64)), maxBytes: "64", status: http.StatusOK},
		{name: "configured_byte_cap_plus_one_rejected", format: format(sized(65)), maxBytes: "64", status: http.StatusUnprocessableEntity, code: "json_schema_too_large"},
		{name: "configured_depth_cap_accepted", format: format(nested(3)), maxDepth: "3", status: http.StatusOK},
		{name: "configured_depth_cap_plus_one_rejected", format: format(nested(4)), maxDepth: "3", status: http.StatusUnprocessableEntity, code: "json_schema_too_deep"},
		{name: "tools_outside_schema_caps", format: format(sized(34)), tools: bigTool, maxBytes: "64", maxDepth: "2", status: http.StatusOK},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if tc.maxBytes != "" {
				t.Setenv("FAK_GATEWAY_JSON_SCHEMA_MAX_BYTES", tc.maxBytes)
			}
			if tc.maxDepth != "" {
				t.Setenv("FAK_GATEWAY_JSON_SCHEMA_MAX_DEPTH", tc.maxDepth)
			}
			beforeHits := upstreamHits
			request := map[string]any{
				"model":           "m",
				"messages":        []map[string]any{{"role": "user", "content": "hi"}},
				"response_format": json.RawMessage(tc.format),
			}
			if tc.tools != nil {
				request["tools"] = tc.tools
			}
			body, err := json.Marshal(request)
			if err != nil {
				t.Fatal(err)
			}
			httpResp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", bytes.NewReader(body))
			if err != nil {
				t.Fatal(err)
			}
			defer httpResp.Body.Close()
			respRaw, _ := io.ReadAll(httpResp.Body)
			if httpResp.StatusCode != tc.status {
				t.Fatalf("status = %d, want %d: %s", httpResp.StatusCode, tc.status, respRaw)
			}
			if tc.code != "" {
				var envelope struct {
					Error struct {
						Type string `json:"type"`
						Code string `json:"code"`
					} `json:"error"`
				}
				if err := json.Unmarshal(respRaw, &envelope); err != nil {
					t.Fatalf("decode refusal: %v: %s", err, respRaw)
				}
				if envelope.Error.Code != tc.code || envelope.Error.Type != "invalid_request_error" {
					t.Fatalf("refusal = %s/%s, want %s/invalid_request_error", envelope.Error.Type, envelope.Error.Code, tc.code)
				}
				if upstreamHits != beforeHits {
					t.Fatalf("oversized carrier dispatched to upstream: hits=%d", upstreamHits-beforeHits)
				}
				return
			}
			if upstreamHits != beforeHits+1 {
				t.Fatalf("upstream hits = %d, want 1", upstreamHits-beforeHits)
			}
			if !jsonEqual(t, gotResponseFormat, tc.format) {
				t.Fatalf("response_format forwarded to ride engine = %s\nwant (verbatim) = %s", gotResponseFormat, tc.format)
			}
		})
	}
}

func jsonEqual(t *testing.T, a, b json.RawMessage) bool {
	t.Helper()
	var av, bv any
	if err := json.Unmarshal(a, &av); err != nil {
		t.Fatalf("unmarshal a: %v (%s)", err, a)
	}
	if err := json.Unmarshal(b, &bv); err != nil {
		t.Fatalf("unmarshal b: %v (%s)", err, b)
	}
	na, _ := json.Marshal(av)
	nb, _ := json.Marshal(bv)
	return bytes.Equal(na, nb)
}
