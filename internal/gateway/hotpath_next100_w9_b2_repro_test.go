package gateway

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/macobs"
	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/modelroute"
	"github.com/anthony-chaudhary/fak/internal/modelroute/inputtrigger"
	"github.com/anthony-chaudhary/fak/internal/researcharm"
)

func assertChatSSEErrorStream(t *testing.T, raw, wantMsg string) {
	t.Helper()
	var lines []string
	for _, line := range strings.Split(raw, "\n") {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			continue
		}
		if !strings.HasPrefix(trimmed, "data: ") {
			t.Fatalf("SSE stream contains unframed line %q in:\n%s", trimmed, raw)
		}
		lines = append(lines, trimmed)
	}
	if len(lines) < 2 {
		t.Fatalf("expected at least 2 SSE data lines, got %d:\n%s", len(lines), raw)
	}
	if lines[len(lines)-1] != "data: [DONE]" {
		t.Fatalf("last SSE line = %q, want data: [DONE]\n%s", lines[len(lines)-1], raw)
	}
	var gotErr *struct {
		Message string `json:"message"`
		Type    string `json:"type"`
		Code    string `json:"code"`
	}
	for _, line := range lines {
		payload := strings.TrimPrefix(line, "data: ")
		if payload == "[DONE]" {
			continue
		}
		var env struct {
			Error *struct {
				Message string `json:"message"`
				Type    string `json:"type"`
				Code    string `json:"code"`
			} `json:"error"`
		}
		if err := json.Unmarshal([]byte(payload), &env); err != nil {
			t.Fatalf("SSE data payload %q is not valid JSON: %v", payload, err)
		}
		if env.Error != nil {
			gotErr = env.Error
		}
	}
	if gotErr == nil {
		t.Fatalf("SSE stream missing error frame:\n%s", raw)
	}
	if gotErr.Code != "bad_gateway" || gotErr.Type != "server_error" || gotErr.Message != wantMsg {
		t.Fatalf("SSE error = %+v, want code=bad_gateway type=server_error message=%q", *gotErr, wantMsg)
	}
}

func TestHotPathNext100Bug83_ChatCompletionsReleasesMemoryGovernorSlotOnAdmitFailure(t *testing.T) {
	srv := newTestServer(t)
	srv.planner = stubPlanner{comp: &agent.Completion{
		Message:      agent.Message{Role: agent.RoleAssistant, Content: "ok"},
		FinishReason: "stop",
		Usage:        agent.Usage{PromptTokens: 2, CompletionTokens: 1, TotalTokens: 3},
	}}
	gov := macobs.NewMemoryGovernor(
		macobs.HardwareTelemetry{},
		macobs.HeadroomConfig{
			Layers:              1,
			KVHeads:             1,
			HeadDim:             1,
			KVBytesPerElement:   2,
			PrivateTailTokens:   100,
			SharedPrefixTokens:  100,
			RecurrentStateBytes: 100,
		},
		macobs.WithGovernorCeilingBytes(1000),
	)
	srv.SetMemoryGovernor(gov)

	coord := researcharm.NewCoordinator(1)
	srv.SetResearchArmCoordinator(coord)

	holdReq := httptest.NewRequest(http.MethodPost, "/manual", nil)
	holdReq.Header.Set("X-Fak-Project-Arm", "arm-sat")
	held, err := coord.Admit(context.Background(), holdReq, "/manual", "trace-held")
	if err != nil {
		t.Fatalf("hold arm slot: %v", err)
	}

	h := srv.Handler()
	reqBody := `{"model":"test-model","messages":[{"role":"user","content":"hi"}]}`

	req1 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(reqBody))
	req1.Header.Set("Content-Type", "application/json")
	req1.Header.Set("X-Fak-Project-Arm", "arm-sat")
	rec1 := httptest.NewRecorder()
	h.ServeHTTP(rec1, req1)
	if rec1.Code != http.StatusTooManyRequests {
		held.Done(0, nil)
		t.Fatalf("first request status = %d, want 429; body = %s", rec1.Code, rec1.Body.String())
	}
	if active := gov.ActiveCount(); active != 0 {
		held.Done(0, nil)
		t.Fatalf("MemoryGovernor ActiveCount after rejected request = %d, want 0", active)
	}

	held.Done(0, nil)

	req2 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(reqBody))
	req2.Header.Set("Content-Type", "application/json")
	req2.Header.Set("X-Fak-Project-Arm", "arm-sat")
	rec2 := httptest.NewRecorder()
	h.ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusOK {
		t.Fatalf("second request status = %d, want 200; body = %s", rec2.Code, rec2.Body.String())
	}
	if active := gov.ActiveCount(); active != 0 {
		t.Fatalf("MemoryGovernor ActiveCount after completed request = %d, want 0", active)
	}
}

func TestHotPathNext100Bug84_ChatConformanceFormatsSSEErrorWhenStreamOpen(t *testing.T) {
	t.Run("http_stream_input_trigger_mismatch", func(t *testing.T) {
		plan := modelroute.Plan{Members: []modelroute.Member{{Model: TurnIngressModel, Role: "primary"}}}
		manifest := &modelroute.Manifest{
			Version: modelroute.Version,
			Default: plan,
			Rules: []modelroute.Rule{
				{
					Name:  "request-user",
					Match: modelroute.Match{Aspect: modelroute.AspectRequest, InputTrigger: inputtrigger.UserMessage},
					Plan:  plan,
				},
			},
		}
		srv := newTestServer(t)
		srv.route = modelroute.NewLive(manifest)
		srv.planner = stubPlanner{comp: &agent.Completion{
			Message:      agent.Message{Role: agent.RoleAssistant, Content: "ok"},
			FinishReason: "stop",
			Model:        TurnIngressModel,
			Usage:        agent.Usage{PromptTokens: 1, CompletionTokens: 1, TotalTokens: 2},
			NativeInference: &model.NativeInferenceReceipt{
				Engine:         "llama.cpp",
				Model:          "fallback",
				FallbackActive: true,
			},
		}}

		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"Qwen3.8","stream":true,"messages":[{"role":"user","content":"hi"}]}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		srv.Handler().ServeHTTP(rec, req)

		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, want 200 (open SSE stream); body = %s", rec.Code, rec.Body.String())
		}
		assertChatSSEErrorStream(t, rec.Body.String(), "fak-native route execution identity mismatch")
		if ct := rec.Header().Get("Content-Type"); ct != "text/event-stream" {
			t.Fatalf("Content-Type = %q, want text/event-stream", ct)
		}
	})

	t.Run("validate_conformance_all_branches", func(t *testing.T) {
		cases := []struct {
			name                    string
			comp                    *agent.Completion
			receiptRequested        bool
			decodeTraceRequested    bool
			decodeTokenIDsRequested bool
			inputTriggerRoute       *InputTriggerRouteReceipt
			wantMsg                 string
		}{
			{
				name:             "missing_native_receipt",
				comp:             &agent.Completion{},
				receiptRequested: true,
				wantMsg:          "configured planner cannot produce a native inference receipt",
			},
			{
				name: "input_trigger_identity_mismatch",
				comp: &agent.Completion{
					NativeInference: &model.NativeInferenceReceipt{
						Engine: "llama.cpp",
						Model:  TurnIngressModel,
					},
				},
				inputTriggerRoute: &InputTriggerRouteReceipt{},
				wantMsg:           "fak-native route execution identity mismatch",
			},
			{
				name:                 "missing_decode_trace",
				comp:                 &agent.Completion{},
				decodeTraceRequested: true,
				wantMsg:              "fak-native planner did not produce a decode trace",
			},
			{
				name:                    "missing_decode_token_ids",
				comp:                    &agent.Completion{},
				decodeTokenIDsRequested: true,
				wantMsg:                 "fak-native planner did not produce native decode token IDs",
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				srv := newTestServer(t)
				rec := httptest.NewRecorder()
				stream := newChatStreamWriter(rec, "test-model", false)
				if err := stream.open(); err != nil {
					t.Fatalf("stream.open: %v", err)
				}
				ok := srv.validateChatCompletionConformance(
					rec,
					stream,
					tc.comp,
					tc.comp.Message,
					tc.receiptRequested,
					tc.decodeTraceRequested,
					tc.decodeTokenIDsRequested,
					tc.inputTriggerRoute,
				)
				if ok {
					t.Fatal("validateChatCompletionConformance = true, want false")
				}
				assertChatSSEErrorStream(t, rec.Body.String(), tc.wantMsg)
			})
		}
	})
}
