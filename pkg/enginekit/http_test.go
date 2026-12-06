package enginekit

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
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

func TestHTTPHandlerSchema(t *testing.T) {
	eng := testHTTPEngine(t, true)
	r := NewRunner(eng, Hooks{})
	h := NewHTTPHandler(r)

	req := httptest.NewRequest(http.MethodGet, "/v1/engine/schema", nil)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200, body = %s", rec.Code, rec.Body.String())
	}
	if rec.Header().Get("X-Fak-Engine-ID") != "http-test-engine" || rec.Header().Get("X-Fak-Spec-Digest") != eng.SpecDigest() {
		t.Fatalf("missing engine headers: %v", rec.Header())
	}

	var schema EngineSchema
	if err := json.Unmarshal(rec.Body.Bytes(), &schema); err != nil {
		t.Fatalf("decode schema: %v", err)
	}
	if schema.ContractVersion != ContractVersion || schema.EngineID != "http-test-engine" || schema.Generation != 1 {
		t.Fatalf("unexpected schema header fields: %+v", schema)
	}
	if len(schema.Planes) != len(SupportedPlanes()) {
		t.Fatalf("planes = %d, want %d", len(schema.Planes), len(SupportedPlanes()))
	}
	if len(schema.MCPTools) != 9 {
		t.Fatalf("mcp_tools = %d, want 9", len(schema.MCPTools))
	}
	paths := make(map[string]bool, len(schema.Endpoints))
	for _, ep := range schema.Endpoints {
		paths[ep.Method+" "+ep.Path] = true
	}
	for _, want := range []string{"GET /v1/engine/schema", "GET /v1/engine/events", "POST /v1/engine/mcp"} {
		if !paths[want] {
			t.Fatalf("missing endpoint %q in schema", want)
		}
	}
}

func TestHTTPHandlerEventsSnapshotAndSSE(t *testing.T) {
	eng := testHTTPEngine(t, true)
	r := NewRunner(eng, Hooks{})
	srv := httptest.NewServer(NewHTTPHandler(r))
	defer srv.Close()
	client := srv.Client()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	sseReq, err := http.NewRequestWithContext(ctx, http.MethodGet, srv.URL+"/v1/engine/events?stream=1", nil)
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}
	sseResp, err := client.Do(sseReq)
	if err != nil {
		t.Fatalf("GET events stream: %v", err)
	}
	defer sseResp.Body.Close()
	if sseResp.StatusCode != http.StatusOK {
		t.Fatalf("sse status = %d, want 200", sseResp.StatusCode)
	}
	if ct := sseResp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
		t.Fatalf("Content-Type = %q, want text/event-stream", ct)
	}

	evCh := make(chan EngineEvent, 16)
	go func() {
		scanner := bufio.NewScanner(sseResp.Body)
		for scanner.Scan() {
			line := scanner.Text()
			if !strings.HasPrefix(line, "data: ") {
				continue
			}
			var ev EngineEvent
			if json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &ev) == nil {
				evCh <- ev
			}
		}
	}()

	reloadResp, err := client.Post(srv.URL+"/v1/engine/components/reload", "application/json", bytes.NewBufferString(`{"component_id":"sched-1","plane":"scheduler","config":{"policy":"fifo"}}`))
	if err != nil {
		t.Fatalf("POST reload: %v", err)
	}
	reloadResp.Body.Close()
	if reloadResp.StatusCode != http.StatusOK {
		t.Fatalf("reload status = %d, want 200", reloadResp.StatusCode)
	}

	rbResp, err := client.Post(srv.URL+"/v1/engine/components/rollback", "application/json", bytes.NewBufferString(`{}`))
	if err != nil {
		t.Fatalf("POST rollback: %v", err)
	}
	rbResp.Body.Close()
	if rbResp.StatusCode != http.StatusOK {
		t.Fatalf("rollback status = %d, want 200", rbResp.StatusCode)
	}

	polResp, err := client.Post(srv.URL+"/v1/engine/rsi/policy", "application/json", bytes.NewBufferString(`{"version":"v1","hypothesis":"batch-2","control_overrides":{"batch_size":2,"draft_depth":1,"kv_tier":"fp16","max_concurrency":2}}`))
	if err != nil {
		t.Fatalf("POST policy: %v", err)
	}
	polResp.Body.Close()
	if polResp.StatusCode != http.StatusOK {
		t.Fatalf("policy status = %d, want 200", polResp.StatusCode)
	}

	revResp, err := client.Post(srv.URL+"/v1/engine/rsi/revert", "application/json", bytes.NewBufferString(`{}`))
	if err != nil {
		t.Fatalf("POST revert: %v", err)
	}
	revResp.Body.Close()
	if revResp.StatusCode != http.StatusOK {
		t.Fatalf("revert status = %d, want 200", revResp.StatusCode)
	}

	wantTypes := []string{EventTypeReload, EventTypeRollback, EventTypePolicyTransition, EventTypePolicyTransition}
	got := make([]EngineEvent, 0, len(wantTypes))
	deadline := time.After(3 * time.Second)
	for len(got) < len(wantTypes) {
		select {
		case ev := <-evCh:
			got = append(got, ev)
		case <-deadline:
			t.Fatalf("timed out waiting for SSE events, got %d (%+v)", len(got), got)
		}
	}
	for i, want := range wantTypes {
		if got[i].Type != want {
			t.Fatalf("event[%d].Type = %q, want %q", i, got[i].Type, want)
		}
	}

	snapResp, err := client.Get(srv.URL + "/v1/engine/events")
	if err != nil {
		t.Fatalf("GET events snapshot: %v", err)
	}
	defer snapResp.Body.Close()
	if snapResp.StatusCode != http.StatusOK {
		t.Fatalf("snapshot status = %d, want 200", snapResp.StatusCode)
	}
	var snap EngineEventsSnapshot
	if err := json.NewDecoder(snapResp.Body).Decode(&snap); err != nil {
		t.Fatalf("decode snapshot: %v", err)
	}
	if len(snap.Events) < 4 {
		t.Fatalf("snapshot events = %d, want >= 4", len(snap.Events))
	}
}

func TestHTTPHandlerUsageEndpoint(t *testing.T) {
	eng, err := New("http-usage-engine", "0.1.0").
		WithHardware(HardwareTarget{
			Backend:  "cuda",
			Device:   "workstation",
			VRAMGB:   16,
			Count:    1,
			Metadata: map[string]string{"cost_per_hour_usd": "1.80"},
		}).
		WithModel(ModelTarget{ID: "qwen3.8-8b", Family: "qwen3.8", Format: "gguf", ContextWindow: 32768}).
		WithComponent(Component{
			ID:    "usage-comp",
			Plane: PlaneDecoding,
			Commercial: &ComponentCommercial{
				Tier:           TierMetered,
				UnitBasis:      "turns",
				RatePerUnitUSD: 0.01,
			},
		}).
		Build()
	if err != nil {
		t.Fatalf("Build: %v", err)
	}

	r := NewRunner(eng, Hooks{})
	if _, err := r.ExecuteTurn(context.Background(), TurnRequest{
		SessionID: "u-1",
		TenantID:  "t-1",
		Prompt:    "ping",
		MaxTokens: 8,
	}); err != nil {
		t.Fatalf("ExecuteTurn: %v", err)
	}

	h := NewHTTPHandler(r)
	req := httptest.NewRequest(http.MethodGet, "/v1/engine/usage", nil)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200, body = %s", rec.Code, rec.Body.String())
	}
	if rec.Header().Get("X-Fak-Engine-ID") != "http-usage-engine" || rec.Header().Get("X-Fak-Spec-Digest") != eng.SpecDigest() {
		t.Fatalf("missing engine headers: %v", rec.Header())
	}

	var usage MeteringSnapshot
	if err := json.Unmarshal(rec.Body.Bytes(), &usage); err != nil {
		t.Fatalf("decode usage: %v", err)
	}
	if usage.TotalTurns != 1 || usage.TotalTokens != 8 || usage.HostHourlyRateUSD != 1.80 {
		t.Fatalf("unexpected usage snapshot: %+v", usage)
	}
	if usage.TierBreakdown[TierMetered].CostUSD != 0.01 {
		t.Fatalf("metered tier cost = %v, want 0.01", usage.TierBreakdown[TierMetered].CostUSD)
	}

	badMethodReq := httptest.NewRequest(http.MethodPost, "/v1/engine/usage", nil)
	badMethodRec := httptest.NewRecorder()
	h.ServeHTTP(badMethodRec, badMethodReq)
	if badMethodRec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("POST status = %d, want 405", badMethodRec.Code)
	}

	nilHandler := NewHTTPHandler(nil)
	nilReq := httptest.NewRequest(http.MethodGet, "/v1/engine/usage", nil)
	nilRec := httptest.NewRecorder()
	nilHandler.ServeHTTP(nilRec, nilReq)
	if nilRec.Code != http.StatusServiceUnavailable {
		t.Fatalf("nil runner status = %d, want 503", nilRec.Code)
	}
}
