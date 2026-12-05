package runtime_test

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
	"github.com/anthony-chaudhary/fak/pkg/enginekit/runtime"
)

func TestOpenSyntheticAndServeChatCompletions(t *testing.T) {
	ctx := context.Background()
	rt, err := runtime.Open(ctx, runtime.Config{
		Backend:       runtime.BackendAuto,
		ContextWindow: 2048,
		MaxBatchSize:  4,
		KVBudgetMB:    64,
	})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer func() {
		if err := rt.Close(); err != nil {
			t.Fatalf("Close: %v", err)
		}
	}()

	if !rt.IsSynthetic() {
		t.Fatalf("IsSynthetic = false, want true when no model path is provided")
	}
	if rt.Backend() == "" || rt.Backend() == runtime.BackendAuto {
		t.Fatalf("Backend() = %q, want resolved backend", rt.Backend())
	}

	eng, err := enginekit.New("in-process-test", "0.1.0").
		WithHardware(enginekit.HardwareTarget{Backend: string(rt.Backend()), Count: 1}).
		WithModel(enginekit.ModelTarget{ID: "smollm2-synthetic", ContextWindow: 2048}).
		WithUseCase(enginekit.UseCaseProfile{Audience: "local-dev", UseCase: "in-process-serving"}).
		WithCyber(enginekit.CyberPolicy{Posture: enginekit.CyberDefaultOpen, SignedReceipts: true}).
		Build()
	if err != nil {
		t.Fatalf("enginekit.Build: %v", err)
	}

	runner := enginekit.NewRunner(eng, rt.Hooks())
	handler := enginekit.NewHTTPHandler(runner)

	reqBody := []byte(`{"model":"smollm2-synthetic","messages":[{"role":"user","content":"hello in-process fak"}],"max_tokens":16}`)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(reqBody))
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("POST /v1/chat/completions status = %d, body = %s", rec.Code, rec.Body.String())
	}

	var resp struct {
		Object  string `json:"object"`
		Choices []struct {
			Message struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
		Usage struct {
			CompletionTokens int `json:"completion_tokens"`
			TotalTokens      int `json:"total_tokens"`
		} `json:"usage"`
		FakReceipt enginekit.TurnReceipt `json:"fak_receipt"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if resp.Object != "chat.completion" {
		t.Fatalf("object = %q, want chat.completion", resp.Object)
	}
	if len(resp.Choices) != 1 || strings.TrimSpace(resp.Choices[0].Message.Content) == "" {
		t.Fatalf("expected non-empty generated message content, got %+v", resp.Choices)
	}
	if resp.Usage.CompletionTokens <= 0 || resp.FakReceipt.Decode.Tokens <= 0 {
		t.Fatalf("expected positive generated token count, usage=%+v decode=%+v", resp.Usage, resp.FakReceipt.Decode)
	}
	if !resp.FakReceipt.Signed || resp.FakReceipt.ReceiptDigest == "" {
		t.Fatalf("expected signed receipt, got %+v", resp.FakReceipt)
	}
}

func TestOpenCPUAndCloseRejectsDecode(t *testing.T) {
	rt, err := runtime.Open(context.Background(), runtime.Config{Backend: runtime.BackendCPU})
	if err != nil {
		t.Fatalf("Open CPU: %v", err)
	}
	if rt.Backend() != runtime.BackendCPU {
		t.Fatalf("Backend() = %q, want %q", rt.Backend(), runtime.BackendCPU)
	}
	if err := rt.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	hooks := rt.Hooks()
	sched, err := hooks.Schedule(context.Background(), enginekit.EngineSpec{}, enginekit.TurnRequest{}, enginekit.ControlState{})
	if err != nil {
		t.Fatalf("Schedule after Close: %v", err)
	}
	if sched.Admitted {
		t.Fatalf("expected Schedule to deny after Close")
	}
	if _, err := hooks.DecodeStep(context.Background(), enginekit.EngineSpec{}, enginekit.TurnRequest{Prompt: "hi"}, sched, enginekit.ControlState{}); err == nil {
		t.Fatalf("expected DecodeStep error after Close")
	}
}
