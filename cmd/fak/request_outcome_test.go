package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/gateway"
)

func TestRequestOutcomeCLIReadbackAndTypedNotFound(t *testing.T) {
	storePath := filepath.Join(t.TempDir(), "outcomes.jsonl")
	srv, err := gateway.New(gateway.Config{
		EngineID:         "mock",
		Model:            "outcome-cli-model",
		Version:          "v-test-1",
		RequireKey:       "cli-secret",
		OutcomeStorePath: storePath,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer srv.Close()

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	client := &http.Client{}
	req, err := http.NewRequest(http.MethodPost, ts.URL+"/v1/chat/completions",
		strings.NewReader(`{"model":"outcome-cli-model","messages":[{"role":"user","content":"secret prompt"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Authorization", "Bearer cli-secret")
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Trace-Id", "cli-trace-1")
	resp, err := client.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("chat completion status = %d", resp.StatusCode)
	}

	t.Setenv("FAK_TEST_OUTCOME_KEY", "cli-secret")
	var stdout, stderr bytes.Buffer
	code := runRequestOutcome(&stdout, &stderr, []string{
		"--addr", ts.URL,
		"--trace-id", resp.Header.Get("X-Trace-Id"),
		"--traceparent", resp.Header.Get("traceparent"),
		"--token-env", "FAK_TEST_OUTCOME_KEY",
		"--json",
	})
	if code != 0 {
		t.Fatalf("runRequestOutcome code=%d stderr=%s", code, stderr.String())
	}
	raw := stdout.String()
	if strings.Contains(raw, "secret prompt") || strings.Contains(raw, "cli-secret") {
		t.Fatalf("CLI output leaked payload or credential: %s", raw)
	}
	var got requestOutcomeCLIWire
	if err := json.Unmarshal([]byte(raw), &got); err != nil {
		t.Fatalf("decode CLI JSON: %v", err)
	}
	if got.Availability != "observed" || got.Persistence != "durable" || got.Record == nil {
		t.Fatalf("unexpected CLI payload: %+v", got)
	}
	if got.Record.Backend != nil ||
		got.Record.Model == nil || *got.Record.Model != "outcome-cli-model" ||
		got.Record.Revision == nil || *got.Record.Revision != "v-test-1" ||
		got.Record.IdentityStatus != "incomplete" {
		t.Fatalf("unexpected identity: %+v", got.Record)
	}

	stdout.Reset()
	stderr.Reset()
	nfCode := runRequestOutcome(&stdout, &stderr, []string{
		"--addr", ts.URL,
		"--trace-id", "missing-trace",
		"--traceparent", "00-11111111111111111111111111111111-2222222222222222-00",
		"--token-env", "FAK_TEST_OUTCOME_KEY",
		"--json",
	})
	if nfCode != 1 {
		t.Fatalf("missing trace exit code=%d, want 1; stderr=%s", nfCode, stderr.String())
	}
	var nf requestOutcomeCLIWire
	if err := json.Unmarshal(stdout.Bytes(), &nf); err != nil {
		t.Fatal(err)
	}
	if nf.Availability != "not_found" || nf.Record != nil || nf.Accounting == nil {
		t.Fatalf("unexpected not_found payload: %+v", nf)
	}
}
