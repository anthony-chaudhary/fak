package swarmedit

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

// fak-test:runtime fast est=2s
func TestSwarmEditEval64Files(t *testing.T) {
	rec, err := Run(context.Background(), Config{
		Concurrency: 64,
		Model:       "qwen3.8",
		Harness:     "fak",
	})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if !rec.BaselineTestFailed {
		t.Fatalf("expected baseline go test to fail")
	}
	if !rec.PostEditTestPassed {
		t.Fatalf("expected post-edit go test to pass; errors=%v", rec.Errors)
	}
	if rec.EditsAttempted != 64 || rec.EditsPassed != 64 || rec.OneLineDiffPassed != 64 {
		t.Fatalf("edits attempted=%d passed=%d oneLine=%d, want 64/64/64",
			rec.EditsAttempted, rec.EditsPassed, rec.OneLineDiffPassed)
	}
	if rec.PassRate != 1.0 {
		t.Fatalf("pass_rate = %v, want 1.0", rec.PassRate)
	}
	if rec.CascadeVRAMMiB >= rec.BaselineVRAMMiB || rec.VRAMReductionX <= 1.0 {
		t.Fatalf("expected cascade VRAM (%v) < baseline (%v), ratio=%v",
			rec.CascadeVRAMMiB, rec.BaselineVRAMMiB, rec.VRAMReductionX)
	}
	if rec.TokPerSec <= 0 || rec.ThroughputSpeedupX <= 1.0 {
		t.Fatalf("expected positive tok/s (%v) and speedup > 1 (%v)",
			rec.TokPerSec, rec.ThroughputSpeedupX)
	}
	raw, err := json.Marshal(rec)
	if err != nil {
		t.Fatalf("marshal receipt: %v", err)
	}
	var roundTrip Receipt
	if err := json.Unmarshal(raw, &roundTrip); err != nil {
		t.Fatalf("unmarshal receipt: %v", err)
	}
	if roundTrip.Schema != Schema {
		t.Fatalf("schema = %q, want %q", roundTrip.Schema, Schema)
	}
}

// fak-test:runtime fast est=2s
func TestSwarmEditEvalConcurrencySweep(t *testing.T) {
	for _, c := range []int{16, 128} {
		t.Run("valid", func(t *testing.T) {
			rec, err := Run(context.Background(), Config{
				Concurrency: c,
				Model:       "inkling2-loop",
				Harness:     "codex",
			})
			if err != nil {
				t.Fatalf("C=%d Run: %v", c, err)
			}
			if !rec.PostEditTestPassed || rec.EditsPassed != c || rec.PassRate != 1.0 {
				t.Fatalf("C=%d failed: passed=%d/%d post=%v errs=%v",
					c, rec.EditsPassed, c, rec.PostEditTestPassed, rec.Errors)
			}
		})
	}
	for _, bad := range []int{8, 256} {
		t.Run("out_of_range", func(t *testing.T) {
			if _, err := Run(context.Background(), Config{Concurrency: bad}); err == nil {
				t.Fatalf("C=%d expected error, got nil", bad)
			}
		})
	}
}

// fak-test:runtime fast est=2s
func TestSwarmEditEvalHTTPEndpointSmoke(t *testing.T) {
	var hits atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			http.Error(w, "not found", http.StatusNotFound)
			return
		}
		var req struct {
			Model    string `json:"model"`
			Metadata struct {
				Harness string `json:"harness"`
			} `json:"metadata"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if req.Model != "qwen3.8" || req.Metadata.Harness != "claude" {
			http.Error(w, "unexpected model or harness", http.StatusBadRequest)
			return
		}
		hits.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"choices":[{"message":{"content":"\"v2\""}}],
			"usage":{"prompt_tokens":4352,"completion_tokens":24,"prompt_tokens_details":{"cached_tokens":4096}}
		}`))
	}))
	defer srv.Close()

	rec, err := Run(context.Background(), Config{
		Concurrency: 16,
		Model:       "qwen3.8",
		Harness:     "claude",
		Endpoint:    srv.URL,
		HTTPClient:  srv.Client(),
	})
	if err != nil {
		t.Fatalf("Run endpoint smoke: %v", err)
	}
	if hits.Load() != 16 {
		t.Fatalf("endpoint hits = %d, want 16", hits.Load())
	}
	if !rec.PostEditTestPassed || rec.EditsPassed != 16 || rec.OneLineDiffPassed != 16 {
		t.Fatalf("endpoint smoke failed: passed=%d oneLine=%d post=%v errs=%v",
			rec.EditsPassed, rec.OneLineDiffPassed, rec.PostEditTestPassed, rec.Errors)
	}
	if !strings.HasPrefix(rec.Endpoint, "http://") {
		t.Fatalf("endpoint = %q, want http://...", rec.Endpoint)
	}
}
