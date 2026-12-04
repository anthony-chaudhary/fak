package main

import (
	"bytes"
	"encoding/json"
	"fmt"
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
		var req struct {
			Metadata struct {
				ID int `json:"agent_id"`
			} `json:"metadata"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), 400)
			return
		}
		source := fmt.Sprintf("package swarmeval\n\nfunc Handler%03d() string {\n\treturn \"v2\"\n}\n", req.Metadata.ID)
		fmt.Fprintf(w, `{"choices":[{"finish_reason":"stop","message":{"content":%q}}],"usage":{"completion_tokens":24}}`, source)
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
	code := runEvalSwarmEdit(&stdout, &stderr, []string{"--concurrency", "-1"})
	if code == 0 {
		t.Fatalf("expected non-zero exit for invalid concurrency")
	}
}

func TestEvalSwarmEditCLIRequiresHTTPUsage(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintf(w, `{"choices":[{"finish_reason":"stop","message":{"content":%q}}]}`,
			"package swarmeval\n\nfunc Handler000() string {\n\treturn \"v2\"\n}\n")
	}))
	defer srv.Close()

	var stdout, stderr bytes.Buffer
	code := runEvalSwarmEdit(&stdout, &stderr, []string{"--concurrency", "1", "--endpoint", srv.URL, "--json"})
	var rec swarmedit.Receipt
	if err := json.Unmarshal(stdout.Bytes(), &rec); err != nil || code == 0 || rec.EditsPassed != 1 || rec.OutputTokens != 0 || !rec.PostEditTestPassed {
		t.Fatalf("missing-usage receipt=%+v code=%d err=%v", rec, code, err)
	}
}
