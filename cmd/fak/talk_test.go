package main

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
)

// fak-test:runtime fast est=1s
func TestLoginSaveStatusLogout(t *testing.T) {
	t.Parallel()
	cfgPath := filepath.Join(t.TempDir(), "offtake.json")
	var out, errBuf bytes.Buffer

	code := runLogin([]string{
		"--config", cfgPath,
		"--endpoint", "https://api.example.com/v1",
		"--key", "fak_live_abcdef1234567890_secret",
	}, &out, &errBuf)
	if code != 0 {
		t.Fatalf("login exit=%d stderr=%s", code, errBuf.String())
	}
	if strings.Contains(out.String(), "_secret") {
		t.Fatalf("login echoed raw secret: %s", out.String())
	}

	out.Reset()
	errBuf.Reset()
	code = runLogin([]string{"--config", cfgPath, "--status", "--json"}, &out, &errBuf)
	if code != 0 {
		t.Fatalf("login --status exit=%d stderr=%s", code, errBuf.String())
	}
	if strings.Contains(out.String(), "_secret") {
		t.Fatalf("status echoed raw secret: %s", out.String())
	}
	if !strings.Contains(out.String(), `"model":"auto"`) {
		t.Fatalf("expected default model auto, got: %s", out.String())
	}

	out.Reset()
	errBuf.Reset()
	if code = runLogin([]string{"--config", cfgPath, "--logout"}, &out, &errBuf); code != 0 {
		t.Fatalf("login --logout exit=%d stderr=%s", code, errBuf.String())
	}
	if code = runLogin([]string{"--config", cfgPath, "--status"}, &out, &errBuf); code == 0 {
		t.Fatalf("expected status to fail after logout")
	}
}

// fak-test:runtime fast est=2s
func TestTalkOneShotWithOutcomeLedgerAndWitnessGate(t *testing.T) {
	t.Parallel()
	var gotAuth, gotModel string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		b, _ := io.ReadAll(r.Body)
		var req struct {
			Model string `json:"model"`
		}
		_ = json.Unmarshal(b, &req)
		gotModel = req.Model
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{
				{"message": map[string]any{"role": "assistant", "content": "checked and ready"}},
			},
		})
	}))
	defer srv.Close()

	dir := t.TempDir()
	cfgPath := filepath.Join(dir, "offtake.json")
	ledgerPath := filepath.Join(dir, "talk-outcomes.jsonl")
	if err := saveOfftakeConfig(cfgPath, offtakeConfig{
		Endpoint: srv.URL + "/v1",
		APIKey:   "fak_live_test_token_1234",
		Model:    "auto",
	}); err != nil {
		t.Fatalf("saveOfftakeConfig: %v", err)
	}

	// 1. Failing witness must keep outcome "open" and exit non-zero.
	var out, errBuf bytes.Buffer
	code := runTalk([]string{
		"--config", cfgPath,
		"--ledger", ledgerPath,
		"--task", "fix auth bug",
		"--witness", "exit 1",
		"--max-retries", "0",
		"--json",
	}, strings.NewReader(""), &out, &errBuf)
	if code == 0 {
		t.Fatalf("expected non-zero exit when witness fails")
	}
	if gotAuth != "Bearer fak_live_test_token_1234" || gotModel != "auto" {
		t.Fatalf("unexpected request headers/model: auth=%q model=%q", gotAuth, gotModel)
	}
	entries, err := loadOutcomeLedger(ledgerPath)
	if err != nil || len(entries) != 1 || entries[0].Status != "open" {
		t.Fatalf("expected 1 open outcome in ledger, got err=%v entries=%+v", err, entries)
	}

	// 2. Passing witness must mark outcome "verified" and exit 0.
	out.Reset()
	errBuf.Reset()
	code = runTalk([]string{
		"--config", cfgPath,
		"--ledger", ledgerPath,
		"--task", "verify auth bug",
		"--witness", "exit 0",
		"--json",
	}, strings.NewReader(""), &out, &errBuf)
	if code != 0 {
		t.Fatalf("expected exit 0 on passing witness, got %d stderr=%s", code, errBuf.String())
	}
	entries, err = loadOutcomeLedger(ledgerPath)
	if err != nil || len(entries) != 2 || entries[1].Status != "verified" {
		t.Fatalf("expected 2nd outcome verified in ledger, got err=%v entries=%+v", err, entries)
	}
}
