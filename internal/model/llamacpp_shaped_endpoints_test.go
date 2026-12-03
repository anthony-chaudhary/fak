package model

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

type stubLlamaCppBackend struct{}

func (stubLlamaCppBackend) Props(context.Context) (LlamaCppProps, error) {
	return LlamaCppProps{
		TotalSlots: 4,
		ModelPath:  "qwen3.8-30b.gguf",
		BuildInfo:  "fak/dev",
		DefaultGenerationSettings: LlamaCppGenSettings{
			NCtx:        8192,
			NPredict:    512,
			Temperature: 0.7,
		},
	}, nil
}

func (stubLlamaCppBackend) Slots(context.Context) ([]LlamaCppSlot, error) {
	return []LlamaCppSlot{
		{ID: 0, NCtx: 8192, IsProcessing: true, NPromptTokens: 120, NPromptTokensProcessed: 120, NPromptTokensCache: 96},
	}, nil
}

func (stubLlamaCppBackend) Tokenize(_ context.Context, req TokenizeRequest) (TokenizeResponse, error) {
	tokens := make([]int32, len(req.Content))
	for i := range req.Content {
		tokens[i] = int32(req.Content[i])
	}
	return TokenizeResponse{Tokens: tokens}, nil
}

func (stubLlamaCppBackend) Detokenize(_ context.Context, req DetokenizeRequest) (DetokenizeResponse, error) {
	buf := make([]byte, len(req.Tokens))
	for i, tok := range req.Tokens {
		buf[i] = byte(tok)
	}
	return DetokenizeResponse{Content: string(buf)}, nil
}

func TestLlamaCppShapedEndpointsContract(t *testing.T) {
	h := NewLlamaCppRouter(stubLlamaCppBackend{})

	// GET /props
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/props", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /props status = %d, want 200", rec.Code)
	}
	var props LlamaCppProps
	if err := json.Unmarshal(rec.Body.Bytes(), &props); err != nil {
		t.Fatalf("unmarshal /props: %v", err)
	}
	if props.TotalSlots != 4 || props.DefaultGenerationSettings.NCtx != 8192 {
		t.Fatalf("unexpected props: %+v", props)
	}

	// GET /slots
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/slots", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /slots status = %d, want 200", rec.Code)
	}
	var slots []LlamaCppSlot
	if err := json.Unmarshal(rec.Body.Bytes(), &slots); err != nil {
		t.Fatalf("unmarshal /slots: %v", err)
	}
	if len(slots) != 1 || slots[0].NPromptTokensCache != 96 {
		t.Fatalf("unexpected slots: %+v", slots)
	}

	// POST /tokenize -> POST /detokenize roundtrip
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/tokenize", bytes.NewBufferString(`{"content":"fak"}`)))
	if rec.Code != http.StatusOK {
		t.Fatalf("POST /tokenize status = %d, want 200", rec.Code)
	}
	var tokResp TokenizeResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &tokResp); err != nil {
		t.Fatalf("unmarshal /tokenize: %v", err)
	}
	if len(tokResp.Tokens) != 3 {
		t.Fatalf("unexpected tokens: %+v", tokResp)
	}

	detokBody, _ := json.Marshal(DetokenizeRequest{Tokens: tokResp.Tokens})
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/detokenize", bytes.NewReader(detokBody)))
	if rec.Code != http.StatusOK {
		t.Fatalf("POST /detokenize status = %d, want 200", rec.Code)
	}
	var detokResp DetokenizeResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &detokResp); err != nil {
		t.Fatalf("unmarshal /detokenize: %v", err)
	}
	if detokResp.Content != "fak" {
		t.Fatalf("detokenize content = %q, want %q", detokResp.Content, "fak")
	}

	// Method / JSON validation
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/props", nil))
	if rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("POST /props status = %d, want 405", rec.Code)
	}
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/tokenize", bytes.NewBufferString(`{bad`)))
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("bad JSON /tokenize status = %d, want 400", rec.Code)
	}
}
