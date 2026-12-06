package enginekit

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

func testHTTPEngine(t *testing.T, tenantIsolation bool) Engine {
	t.Helper()
	cyber := CyberPolicy{
		Posture:        CyberDefaultOpen,
		SignedReceipts: true,
	}
	if tenantIsolation {
		cyber.LockedFloors = []string{"tenant_isolation"}
		cyber.TenantIsolation = true
	}
	eng, err := New("http-test-engine", "0.1.0").
		WithHardware(HardwareTarget{Backend: "cuda", Device: "workstation", VRAMGB: 16, Count: 1}).
		WithModel(ModelTarget{ID: "qwen3.8-8b", Family: "qwen3.8", Format: "gguf", ContextWindow: 32768}).
		WithUseCase(UseCaseProfile{Audience: "local-dev", UseCase: "http-serving"}).
		WithCyber(cyber).
		Build()
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	return eng
}

func TestHTTPHandlerHealthModelsAndSpec(t *testing.T) {
	eng := testHTTPEngine(t, false)
	h := NewHTTPHandler(NewRunner(eng, Hooks{}))

	t.Run("healthz", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodGet, "/healthz", nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, want 200", rec.Code)
		}
		if rec.Header().Get("X-Fak-Engine-ID") != "http-test-engine" || rec.Header().Get("X-Fak-Spec-Digest") != eng.SpecDigest() || rec.Header().Get("X-Fak-Engine-Generation") != "1" {
			t.Fatalf("missing engine headers: %v", rec.Header())
		}
		var body map[string]any
		if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
			t.Fatalf("decode healthz: %v", err)
		}
		if ok, _ := body["ok"].(bool); !ok {
			t.Fatalf("expected ok=true, got %v", body)
		}
	})

	t.Run("models", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, want 200", rec.Code)
		}
		var body struct {
			Object string `json:"object"`
			Data   []struct {
				ID string `json:"id"`
			} `json:"data"`
		}
		if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
			t.Fatalf("decode models: %v", err)
		}
		if body.Object != "list" || len(body.Data) != 1 || body.Data[0].ID != "qwen3.8-8b" {
			t.Fatalf("unexpected models payload: %+v", body)
		}
	})

	t.Run("spec", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodGet, "/v1/engine/spec", nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, want 200", rec.Code)
		}
		var body map[string]any
		if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
			t.Fatalf("decode spec: %v", err)
		}
		if body["spec_digest"] != eng.SpecDigest() {
			t.Fatalf("spec_digest = %v, want %s", body["spec_digest"], eng.SpecDigest())
		}
	})
}

func TestHTTPHandlerChatCompletions(t *testing.T) {
	eng := testHTTPEngine(t, false)
	h := NewHTTPHandler(NewRunner(eng, Hooks{
		DecodeStep: func(_ context.Context, _ EngineSpec, req TurnRequest, _ ScheduleDecision, _ ControlState) (DecodeResult, error) {
			return DecodeResult{
				Tokens:      3,
				Text:        "hook:" + req.Prompt,
				TauMsPerTok: 5.0,
				TTFTMs:      10.0,
				KVPressure:  0.1,
			}, nil
		},
	}))

	payload := []byte(`{"model":"qwen3.8-8b","messages":[{"role":"user","content":"hello fak"}],"max_tokens":16}`)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(payload))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", rec.Code, rec.Body.String())
	}
	if rec.Header().Get("X-Fak-Cyber-Decision") != "allow" || rec.Header().Get("X-Fak-Receipt-Digest") == "" || rec.Header().Get("X-Fak-Engine-Generation") != "1" {
		t.Fatalf("missing cyber/receipt/generation headers: %v", rec.Header())
	}
	var resp chatCompletionResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if resp.Object != "chat.completion" || len(resp.Choices) != 1 || resp.Choices[0].Message.Content != "hook:hello fak" {
		t.Fatalf("unexpected response: %+v", resp)
	}
	if !resp.FakReceipt.Signed || resp.FakReceipt.ReceiptDigest == "" {
		t.Fatalf("expected signed receipt, got %+v", resp.FakReceipt)
	}
}

func TestHTTPHandlerFailClosedAndErrors(t *testing.T) {
	t.Run("tenant_isolation_denies_missing_tenant", func(t *testing.T) {
		eng := testHTTPEngine(t, true)
		h := NewHTTPHandler(NewRunner(eng, Hooks{}))
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(`{"messages":[{"role":"user","content":"hi"}]}`))
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusForbidden {
			t.Fatalf("status = %d, want 403, body = %s", rec.Code, rec.Body.String())
		}
		if rec.Header().Get("X-Fak-Cyber-Decision") != "deny" {
			t.Fatalf("expected X-Fak-Cyber-Decision=deny, got %q", rec.Header().Get("X-Fak-Cyber-Decision"))
		}

		reqWithTenant := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(`{"messages":[{"role":"user","content":"hi"}]}`))
		reqWithTenant.Header.Set("X-Fak-Tenant-ID", "tenant-a")
		recOK := httptest.NewRecorder()
		h.ServeHTTP(recOK, reqWithTenant)
		if recOK.Code != http.StatusOK {
			t.Fatalf("status with tenant = %d, want 200, body = %s", recOK.Code, recOK.Body.String())
		}
	})

	t.Run("scheduler_reject_returns_429", func(t *testing.T) {
		eng := testHTTPEngine(t, false)
		h := NewHTTPHandler(NewRunner(eng, Hooks{
			Schedule: func(_ context.Context, _ EngineSpec, _ TurnRequest, _ ControlState) (ScheduleDecision, error) {
				return ScheduleDecision{Admitted: false, Reason: "queue full"}, nil
			},
		}))
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(`{"messages":[{"role":"user","content":"hi"}]}`))
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusTooManyRequests {
			t.Fatalf("status = %d, want 429", rec.Code)
		}
	})

	t.Run("invalid_json_and_empty_messages_return_400", func(t *testing.T) {
		eng := testHTTPEngine(t, false)
		h := NewHTTPHandler(NewRunner(eng, Hooks{}))
		for _, body := range []string{`{bad`, `{"messages":[]}`} {
			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(body))
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, req)
			if rec.Code != http.StatusBadRequest {
				t.Fatalf("body %s -> status %d, want 400", body, rec.Code)
			}
		}
	})
}

func TestHTTPHandlerComponentRoutes(t *testing.T) {
	eng := testHTTPEngine(t, true)
	r := NewRunner(eng, Hooks{})
	h := NewHTTPHandler(r)

	t.Run("get_components", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodGet, "/v1/engine/components", nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, want 200", rec.Code)
		}
		if rec.Header().Get("X-Fak-Engine-Generation") != "1" {
			t.Fatalf("X-Fak-Engine-Generation = %q, want 1", rec.Header().Get("X-Fak-Engine-Generation"))
		}
		var inv ComponentInventory
		if err := json.Unmarshal(rec.Body.Bytes(), &inv); err != nil {
			t.Fatalf("decode inventory: %v", err)
		}
		if inv.EngineID != "http-test-engine" || inv.Generation != 1 {
			t.Fatalf("unexpected inventory: %+v", inv)
		}
	})

	t.Run("reload_and_rollback", func(t *testing.T) {
		reloadBody := `{"component_id":"sched-1","plane":"scheduler","config":{"policy":"fifo"}}`
		req := httptest.NewRequest(http.MethodPost, "/v1/engine/components/reload", bytes.NewBufferString(reloadBody))
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("reload status = %d, body = %s", rec.Code, rec.Body.String())
		}
		if rec.Header().Get("X-Fak-Engine-Generation") != "2" {
			t.Fatalf("X-Fak-Engine-Generation = %q, want 2", rec.Header().Get("X-Fak-Engine-Generation"))
		}

		rbReq := httptest.NewRequest(http.MethodPost, "/v1/engine/components/rollback", bytes.NewBufferString(`{}`))
		rbRec := httptest.NewRecorder()
		h.ServeHTTP(rbRec, rbReq)
		if rbRec.Code != http.StatusOK {
			t.Fatalf("rollback status = %d, body = %s", rbRec.Code, rbRec.Body.String())
		}
		if rbRec.Header().Get("X-Fak-Engine-Generation") != "1" {
			t.Fatalf("X-Fak-Engine-Generation = %q, want 1", rbRec.Header().Get("X-Fak-Engine-Generation"))
		}
	})

	t.Run("reload_policy_violation_returns_403_and_invalid_returns_400", func(t *testing.T) {
		denyBody := `{"component_id":"cyber-1","plane":"cyber","config":{"tenant_isolation":"false"}}`
		req := httptest.NewRequest(http.MethodPost, "/v1/engine/components/reload", bytes.NewBufferString(denyBody))
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusForbidden {
			t.Fatalf("policy violation status = %d, want 403, body = %s", rec.Code, rec.Body.String())
		}

		badReq := httptest.NewRequest(http.MethodPost, "/v1/engine/components/reload", bytes.NewBufferString(`{"component_id":"","plane":"scheduler"}`))
		badRec := httptest.NewRecorder()
		h.ServeHTTP(badRec, badReq)
		if badRec.Code != http.StatusBadRequest {
			t.Fatalf("invalid reload status = %d, want 400, body = %s", badRec.Code, badRec.Body.String())
		}
	})

	t.Run("reload_batch", func(t *testing.T) {
		batchBody := `{"candidates":[{"component_id":"sched-1","plane":"scheduler","config":{"policy":"fifo"}},{"component_id":"sched-1","plane":"scheduler","config":{"policy":"sjf"}}],"select_best":true,"continue_on_error":true}`
		req := httptest.NewRequest(http.MethodPost, "/v1/engine/components/reload/batch", bytes.NewBufferString(batchBody))
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("reload batch status = %d, body = %s", rec.Code, rec.Body.String())
		}
		var report HotReloadBatchReport
		if err := json.Unmarshal(rec.Body.Bytes(), &report); err != nil {
			t.Fatalf("decode batch report: %v", err)
		}
		if len(report.Results) != 2 {
			t.Fatalf("len(Results) = %d, want 2", len(report.Results))
		}
	})
}
