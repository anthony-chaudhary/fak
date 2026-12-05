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
		if rec.Header().Get("X-Fak-Engine-ID") != "http-test-engine" || rec.Header().Get("X-Fak-Spec-Digest") != eng.SpecDigest() {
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
	if rec.Header().Get("X-Fak-Cyber-Decision") != "allow" || rec.Header().Get("X-Fak-Receipt-Digest") == "" {
		t.Fatalf("missing cyber/receipt headers: %v", rec.Header())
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

func TestHTTPHandlerStreamingUsageMetricsAndDisconnect(t *testing.T) {
	t.Run("sse_streaming", func(t *testing.T) {
		eng := testHTTPEngine(t, false)
		h := NewHTTPHandler(NewRunner(eng, Hooks{
			DecodeStream: func(_ context.Context, _ EngineSpec, _ TurnRequest, _ ScheduleDecision, _ ControlState, onChunk func(StreamChunk) error) (DecodeResult, error) {
				for i, tok := range []string{"hello ", "world"} {
					if err := onChunk(StreamChunk{
						Text:    tok,
						TokenID: i + 1,
						Done:    i == 1,
					}); err != nil {
						return DecodeResult{}, err
					}
				}
				return DecodeResult{
					Tokens:      2,
					Text:        "hello world",
					TauMsPerTok: 4.0,
					TTFTMs:      12.0,
					KVHitRate:   0.75,
				}, nil
			},
		}))

		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(`{"model":"qwen3.8-8b","stream":true,"messages":[{"role":"user","content":"hi"}]}`))
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, body = %s", rec.Code, rec.Body.String())
		}
		if ct := rec.Header().Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
			t.Fatalf("Content-Type = %q, want text/event-stream", ct)
		}

		var chunks []string
		sawDone := false
		scanner := bufio.NewScanner(rec.Body)
		for scanner.Scan() {
			line := scanner.Text()
			if !strings.HasPrefix(line, "data: ") {
				continue
			}
			data := strings.TrimPrefix(line, "data: ")
			if data == "[DONE]" {
				sawDone = true
				continue
			}
			var chunk chatCompletionChunk
			if err := json.Unmarshal([]byte(data), &chunk); err != nil {
				t.Fatalf("unmarshal chunk %q: %v", data, err)
			}
			if chunk.Object != "chat.completion.chunk" || len(chunk.Choices) != 1 {
				t.Fatalf("unexpected chunk: %+v", chunk)
			}
			chunks = append(chunks, chunk.Choices[0].Delta.Content)
		}
		if err := scanner.Err(); err != nil {
			t.Fatalf("scan SSE: %v", err)
		}
		if !sawDone {
			t.Fatalf("missing [DONE] marker in SSE stream")
		}
		if strings.Join(chunks, "") != "hello world" || len(chunks) != 2 {
			t.Fatalf("chunks = %v, want [hello  world]", chunks)
		}
	})

	t.Run("disconnect_cancels_decode_stream", func(t *testing.T) {
		eng := testHTTPEngine(t, false)
		firstSent := make(chan struct{})
		ctxCancelled := make(chan struct{})
		h := NewHTTPHandler(NewRunner(eng, Hooks{
			DecodeStream: func(ctx context.Context, _ EngineSpec, _ TurnRequest, _ ScheduleDecision, _ ControlState, onChunk func(StreamChunk) error) (DecodeResult, error) {
				if err := onChunk(StreamChunk{Text: "first"}); err != nil {
					return DecodeResult{}, err
				}
				close(firstSent)
				<-ctx.Done()
				close(ctxCancelled)
				return DecodeResult{}, ctx.Err()
			},
		}))

		srv := httptest.NewServer(h)
		defer srv.Close()

		ctx, cancel := context.WithCancel(context.Background())
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, srv.URL+"/v1/chat/completions", bytes.NewBufferString(`{"stream":true,"messages":[{"role":"user","content":"hi"}]}`))
		if err != nil {
			t.Fatalf("NewRequest: %v", err)
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("Do: %v", err)
		}
		defer resp.Body.Close()

		select {
		case <-firstSent:
		case <-time.After(2 * time.Second):
			t.Fatal("timed out waiting for first chunk")
		}
		cancel()

		select {
		case <-ctxCancelled:
		case <-time.After(2 * time.Second):
			t.Fatal("DecodeStream context was not cancelled on client disconnect")
		}
	})

	t.Run("real_token_counts_and_metrics_endpoint", func(t *testing.T) {
		eng := testHTTPEngine(t, false)
		runner := NewRunner(eng, Hooks{
			CountTokens: func(s string) int {
				return len(s)
			},
			DecodeStep: func(_ context.Context, _ EngineSpec, _ TurnRequest, _ ScheduleDecision, _ ControlState) (DecodeResult, error) {
				return DecodeResult{
					Tokens:      7,
					Text:        "counted",
					TauMsPerTok: 5.0,
					TTFTMs:      15.0,
					KVHitRate:   0.8,
					VRAMBytes:   4096,
				}, nil
			},
		})
		h := NewHTTPHandler(runner)

		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(`{"messages":[{"role":"user","content":"abcdef"}]}`))
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, body = %s", rec.Code, rec.Body.String())
		}
		var resp chatCompletionResponse
		if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
			t.Fatalf("decode response: %v", err)
		}
		if resp.Usage.PromptTokens != 6 || resp.Usage.CompletionTokens != 7 || resp.Usage.TotalTokens != 13 {
			t.Fatalf("unexpected usage: %+v", resp.Usage)
		}

		mReq := httptest.NewRequest(http.MethodGet, "/v1/engine/metrics", nil)
		mRec := httptest.NewRecorder()
		h.ServeHTTP(mRec, mReq)
		if mRec.Code != http.StatusOK {
			t.Fatalf("metrics status = %d, body = %s", mRec.Code, mRec.Body.String())
		}
		var snap MetricsSnapshot
		if err := json.Unmarshal(mRec.Body.Bytes(), &snap); err != nil {
			t.Fatalf("decode metrics: %v", err)
		}
		if snap.TotalRequests != 1 || snap.TotalTokens != 7 || snap.VRAMBytes != 4096 {
			t.Fatalf("unexpected metrics snapshot: %+v", snap)
		}
		if snap.DecodeTokPerSec != 200.0 || snap.TTFTMs != 15.0 || snap.TPOTMs != 5.0 || snap.KVHitRate != 0.8 {
			t.Fatalf("unexpected timing/cache metrics: %+v", snap)
		}
		if snap.ActiveConcurrency != 0 {
			t.Fatalf("ActiveConcurrency = %d, want 0", snap.ActiveConcurrency)
		}
	})
}
