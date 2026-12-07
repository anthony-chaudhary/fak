package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/engine"
)

// fak-test:runtime fast est=50ms lane=default
// fak-test:justify verifies Tinker/Serverless Loops HTTP endpoints (/v1/fak/sample, /v1/fak/adapter/swap, /pause, /resume) fail closed on stale CAS and unsafe pickle
func TestServeLoopsHTTPPrimitives(t *testing.T) {
	cp := engine.NewLoopsControlPlane("rev-0", nil, nil)
	next := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"ok":true}`))
	})
	ts := httptest.NewServer(ServeLoopsHandler(next, cp))
	defer ts.Close()

	sampleRes, err := http.Post(ts.URL+"/v1/fak/sample", "application/json", bytes.NewBufferString(`{"prompt":"hi","max_tokens":2}`))
	if err != nil {
		t.Fatalf("POST /v1/fak/sample: %v", err)
	}
	var sampleOut engine.SampleResponse
	if err := json.NewDecoder(sampleRes.Body).Decode(&sampleOut); err != nil {
		t.Fatalf("decode sample: %v", err)
	}
	sampleRes.Body.Close()
	if sampleRes.StatusCode != http.StatusOK || sampleOut.WeightsRev != "rev-0" || len(sampleOut.Logprobs) != 2 {
		t.Fatalf("sample = (%d, %+v), want 200 rev-0 with 2 logprobs", sampleRes.StatusCode, sampleOut)
	}

	staleRes, err := http.Post(ts.URL+"/v1/fak/adapter/swap", "application/json", bytes.NewBufferString(`{"expected_weights_rev":"wrong","adapter_id":"a1","adapter_path":"a.safetensors"}`))
	if err != nil {
		t.Fatalf("POST stale swap: %v", err)
	}
	staleRes.Body.Close()
	if staleRes.StatusCode != http.StatusConflict {
		t.Fatalf("stale swap status = %d, want 409", staleRes.StatusCode)
	}

	pickleRes, err := http.Post(ts.URL+"/v1/fak/adapter/swap", "application/json", bytes.NewBufferString(`{"expected_weights_rev":"rev-0","adapter_id":"bad","adapter_path":"bad.pkl"}`))
	if err != nil {
		t.Fatalf("POST pickle swap: %v", err)
	}
	pickleRes.Body.Close()
	if pickleRes.StatusCode != http.StatusBadRequest {
		t.Fatalf("pickle swap status = %d, want 400", pickleRes.StatusCode)
	}

	swapRes, err := http.Post(ts.URL+"/v1/fak/adapter/swap", "application/json", bytes.NewBufferString(`{"expected_weights_rev":"rev-0","adapter_id":"lora-1","adapter_path":"lora.safetensors"}`))
	if err != nil {
		t.Fatalf("POST valid swap: %v", err)
	}
	var swapOut engine.AdapterSwapReceipt
	if err := json.NewDecoder(swapRes.Body).Decode(&swapOut); err != nil {
		t.Fatalf("decode swap: %v", err)
	}
	swapRes.Body.Close()
	if swapRes.StatusCode != http.StatusOK || !swapOut.Swapped || swapOut.WeightsRev == "rev-0" {
		t.Fatalf("swap = (%d, %+v), want 200 swapped", swapRes.StatusCode, swapOut)
	}

	pauseRes, err := http.Post(ts.URL+"/pause", "application/json", nil)
	if err != nil {
		t.Fatalf("POST /pause: %v", err)
	}
	pauseRes.Body.Close()
	if pauseRes.StatusCode != http.StatusOK {
		t.Fatalf("pause status = %d, want 200", pauseRes.StatusCode)
	}

	pausedSample, err := http.Post(ts.URL+"/v1/fak/sample", "application/json", bytes.NewBufferString(`{"prompt":"hi"}`))
	if err != nil {
		t.Fatalf("POST paused sample: %v", err)
	}
	pausedSample.Body.Close()
	if pausedSample.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("paused sample status = %d, want 503", pausedSample.StatusCode)
	}

	pausedChat, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", bytes.NewBufferString(`{}`))
	if err != nil {
		t.Fatalf("POST paused chat: %v", err)
	}
	pausedChat.Body.Close()
	if pausedChat.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("paused chat status = %d, want 503", pausedChat.StatusCode)
	}

	resumeRes, err := http.Post(ts.URL+"/resume", "application/json", nil)
	if err != nil {
		t.Fatalf("POST /resume: %v", err)
	}
	resumeRes.Body.Close()
	if resumeRes.StatusCode != http.StatusOK {
		t.Fatalf("resume status = %d, want 200", resumeRes.StatusCode)
	}

	resumedChat, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", bytes.NewBufferString(`{}`))
	if err != nil {
		t.Fatalf("POST resumed chat: %v", err)
	}
	resumedChat.Body.Close()
	if resumedChat.StatusCode != http.StatusOK {
		t.Fatalf("resumed chat status = %d, want 200", resumedChat.StatusCode)
	}
}
