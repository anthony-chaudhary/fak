package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/gateway"
)

type mockWitnessServer struct {
	mu               sync.Mutex
	active           bool
	gen              int
	launches         uint64
	liveDecode       uint64
	graphGen         uint64
	incrementDecode  bool
	corruptedApplied bool
}

func (m *mockWitnessServer) handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/fak/components", func(w http.ResponseWriter, r *http.Request) {
		m.mu.Lock()
		src := fmt.Sprintf("rmsnorm:gen=%d,active=%t,launches=%d,active_graph_generation=%d,nvrtc_compile_ms=1.200,live_decode_launches=%d",
			m.gen, m.active, m.launches, m.graphGen, m.liveDecode)
		m.mu.Unlock()
		resp := gateway.ComponentListResponse{
			Components: []gateway.ComponentReloadStatus{
				{
					ComponentID: "cuda-kernel",
					Plane:       "hardware",
					Configured:  true,
					Generation:  m.gen,
					Source:      src,
				},
			},
		}
		_ = json.NewEncoder(w).Encode(resp)
	})
	mux.HandleFunc("/v1/fak/components/reload", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			ComponentID string                       `json:"component_id"`
			Payload     compute.CUDAHotReloadRequest `json:"payload"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if strings.Contains(req.Payload.SourceCode, "CORRUPT") || strings.Contains(req.Payload.SourcePath, "bad") {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":"parity check failed"}`))
			return
		}
		m.mu.Lock()
		m.active = true
		m.gen++
		m.graphGen++
		gen := m.gen
		m.mu.Unlock()
		summary, _ := json.Marshal(compute.CUDAHotReloadReceipt{
			Op:         req.Payload.Op,
			Generation: gen,
			Status:     "applied",
			MaxAbsDiff: 0.0001,
		})
		_ = json.NewEncoder(w).Encode(gateway.ComponentReloadResult{
			ComponentID: "cuda-kernel",
			Plane:       "hardware",
			Generation:  gen,
			Reloaded:    true,
			Summary:     string(summary),
		})
	})
	mux.HandleFunc("/v1/fak/components/rollback", func(w http.ResponseWriter, r *http.Request) {
		m.mu.Lock()
		m.active = false
		m.gen = 0
		m.graphGen++
		m.mu.Unlock()
		_ = json.NewEncoder(w).Encode(gateway.ComponentReloadResult{
			ComponentID: "cuda-kernel",
			Plane:       "hardware",
			Generation:  0,
			RolledBack:  true,
		})
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		m.mu.Lock()
		if m.active {
			m.launches++
			if m.incrementDecode {
				m.liveDecode++
			}
		}
		m.mu.Unlock()
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{
				{"message": map[string]string{"content": "deterministic witness output"}},
			},
			"usage": map[string]int{"completion_tokens": 3},
		})
	})
	return mux
}

func TestRunEngineWitnessPassAndFailClosed(t *testing.T) {
	tmp := t.TempDir()
	goodFile := filepath.Join(tmp, "good.cu")
	badFile := filepath.Join(tmp, "bad.cu")
	if err := os.WriteFile(goodFile, []byte(`__global__ void k_good() {}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(badFile, []byte(`__global__ void k_bad() { /* CORRUPT */ }`), 0o644); err != nil {
		t.Fatal(err)
	}

	t.Run("pass with live_decode_launches > 0", func(t *testing.T) {
		srv := &mockWitnessServer{incrementDecode: true}
		ts := httptest.NewServer(srv.handler())
		defer ts.Close()

		var out, errBuf bytes.Buffer
		code := runEngineWitness(&out, &errBuf, []string{
			"--url", ts.URL,
			"--op", "rmsnorm",
			"--model-family", "inkling2",
			"--good", goodFile,
			"--bad", badFile,
			"--concurrency", "2",
			"--max-tokens", "8",
			"--gpu-arch", "sm_120",
			"--physical-gpu",
			"--json",
		})
		if code != 0 {
			t.Fatalf("expected exit 0, got %d (stderr=%s stdout=%s)", code, errBuf.String(), out.String())
		}
		var rec compute.HotReloadHWWitnessReceipt
		if err := json.Unmarshal(out.Bytes(), &rec); err != nil {
			t.Fatalf("decode json: %v", err)
		}
		if rec.EvidenceClass != compute.WitnessEvidenceHWWitnessed {
			t.Fatalf("evidence_class=%q, want %q", rec.EvidenceClass, compute.WitnessEvidenceHWWitnessed)
		}
		if rec.LiveDecodeLaunches.LiveDecodeLaunches == 0 {
			t.Fatal("expected live_decode_launches > 0")
		}
	})

	t.Run("fail-closed when live_decode_launches == 0", func(t *testing.T) {
		srv := &mockWitnessServer{incrementDecode: false}
		ts := httptest.NewServer(srv.handler())
		defer ts.Close()

		var out, errBuf bytes.Buffer
		code := runEngineWitness(&out, &errBuf, []string{
			"--url", ts.URL,
			"--op", "rmsnorm",
			"--model-family", "inkling2",
			"--good", goodFile,
			"--bad", badFile,
			"--json",
		})
		if code != 1 {
			t.Fatalf("expected exit 1, got %d (stdout=%s)", code, out.String())
		}
		if !strings.Contains(errBuf.String(), "live_decode_launches == 0") {
			t.Fatalf("expected live_decode_launches == 0 error, got %q", errBuf.String())
		}
		var rec compute.HotReloadHWWitnessReceipt
		if err := json.Unmarshal(out.Bytes(), &rec); err != nil {
			t.Fatalf("decode json: %v", err)
		}
		if rec.EvidenceClass != compute.WitnessEvidenceIncomplete {
			t.Fatalf("evidence_class=%q, want %q", rec.EvidenceClass, compute.WitnessEvidenceIncomplete)
		}
	})
}
