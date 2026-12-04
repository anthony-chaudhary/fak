package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/eval/swarmedit"
)

// fak-test:runtime fast est=2s
func TestEvalSwarmEditCLI(t *testing.T) {
	var stdout, stderr bytes.Buffer
	code := runEvalSwarmEdit(&stdout, &stderr, []string{
		"--concurrency", "16",
		"--model", "qwen3.8",
		"--harness", "fak",
		"--json",
	})
	if code != 0 {
		t.Fatalf("runEvalSwarmEdit exit = %d, stderr=%s", code, stderr.String())
	}
	var rec swarmedit.Receipt
	if err := json.Unmarshal(stdout.Bytes(), &rec); err != nil {
		t.Fatalf("invalid JSON: %v\n%s", err, stdout.String())
	}
	if rec.Schema != swarmedit.Schema || rec.EditsPassed != 16 || !rec.PostEditTestPassed {
		t.Fatalf("unexpected receipt: %+v", rec)
	}
}

// fak-test:runtime fast est=2s
func TestEvalSwarmEditCLIEndpoint(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"choices":[{"message":{"content":"\"v2\""}}],
			"usage":{"prompt_tokens":4352,"completion_tokens":24,"prompt_tokens_details":{"cached_tokens":4096}}
		}`))
	}))
	defer srv.Close()

	var stdout, stderr bytes.Buffer
	code := runEvalSwarmEdit(&stdout, &stderr, []string{
		"--concurrency", "16",
		"--model", "qwen3.8",
		"--harness", "opencode",
		"--endpoint", srv.URL,
		"--json",
	})
	if code != 0 {
		t.Fatalf("runEvalSwarmEdit endpoint exit = %d, stderr=%s", code, stderr.String())
	}
	var rec swarmedit.Receipt
	if err := json.Unmarshal(stdout.Bytes(), &rec); err != nil {
		t.Fatalf("invalid JSON: %v\n%s", err, stdout.String())
	}
	if rec.Harness != "opencode" || rec.EditsPassed != 16 || !rec.PostEditTestPassed {
		t.Fatalf("unexpected receipt: %+v", rec)
	}
}

// fak-test:runtime fast est=2s
func TestEvalSwarmEditCLIInvalidConcurrency(t *testing.T) {
	var stdout, stderr bytes.Buffer
	code := runEvalSwarmEdit(&stdout, &stderr, []string{"--concurrency", "4"})
	if code == 0 {
		t.Fatalf("expected non-zero exit for invalid concurrency")
	}
}
