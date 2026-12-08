package upstream

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func mockCompareServer(t *testing.T, handler func(prompt string, temp *float64) (string, int)) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req chatRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		text, code := handler(req.Messages[0].Content, req.Temperature)
		if code != http.StatusOK {
			http.Error(w, text, code)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		resp := map[string]any{
			"choices": []map[string]any{
				{"message": map[string]any{"content": text}},
			},
			"usage": map[string]any{
				"prompt_tokens":     4,
				"completion_tokens": 3,
			},
		}
		_ = json.NewEncoder(w).Encode(resp)
	}))
}

func TestCompareMatchAndRedaction(t *testing.T) {
	refSrv := mockCompareServer(t, func(prompt string, temp *float64) (string, int) {
		if temp == nil || *temp != 0 {
			return "expected temperature=0", http.StatusBadRequest
		}
		return "391", http.StatusOK
	})
	defer refSrv.Close()

	candSrv := mockCompareServer(t, func(prompt string, temp *float64) (string, int) {
		return "  391 \n", http.StatusOK
	})
	defer candSrv.Close()

	report, err := Compare(context.Background(), CompareConfig{
		Reference: CompareEndpoint{
			Label:   "ref",
			Kind:    KindOpenAI,
			BaseURL: refSrv.URL + "/v1",
			Model:   "qwen3.8",
			APIKey:  "secret-ref-key",
		},
		Candidate: CompareEndpoint{
			Label:   "cand",
			Kind:    KindOpenAI,
			BaseURL: candSrv.URL + "/v1",
			Model:   "qwen3.8",
			APIKey:  "secret-cand-key",
		},
	})
	if err != nil {
		t.Fatalf("Compare(): %v", err)
	}
	if report.Schema != CompareSchema {
		t.Fatalf("Schema: got %q", report.Schema)
	}
	if report.TotalPrompts != 3 || report.NormalizedMatches != 3 {
		t.Fatalf("expected 3/3 normalized matches, got %+v", report)
	}
	if report.Verdict != "MATCH" {
		t.Fatalf("Verdict: got %q, want MATCH", report.Verdict)
	}
	if !strings.Contains(strings.ToLower(report.ProvenanceNote), "external") {
		t.Fatalf("ProvenanceNote should state external comparison: %q", report.ProvenanceNote)
	}

	raw, err := json.Marshal(report)
	if err != nil {
		t.Fatalf("json.Marshal(report): %v", err)
	}
	s := string(raw)
	if strings.Contains(s, "secret-ref-key") || strings.Contains(s, "secret-cand-key") {
		t.Fatalf("APIKey leaked in CompareReport JSON: %s", s)
	}
	if report.Reference.APIKey != "[REDACTED]" || report.Candidate.APIKey != "[REDACTED]" {
		t.Fatalf("expected [REDACTED] APIKeys, got ref=%q cand=%q", report.Reference.APIKey, report.Candidate.APIKey)
	}
}

func TestCompareVerdicts(t *testing.T) {
	prompts := []ComparePrompt{
		{ID: "p1", Prompt: "one", MaxTokens: 16},
		{ID: "p2", Prompt: "two", MaxTokens: 16},
	}

	refSrv := mockCompareServer(t, func(prompt string, _ *float64) (string, int) {
		return "alpha beta gamma delta", http.StatusOK
	})
	defer refSrv.Close()

	partialSrv := mockCompareServer(t, func(prompt string, _ *float64) (string, int) {
		if prompt == "one" {
			return "alpha beta gamma delta", http.StatusOK
		}
		return "alpha beta XXXXX YYYYY", http.StatusOK
	})
	defer partialSrv.Close()

	partialRep, err := Compare(context.Background(), CompareConfig{
		Reference: CompareEndpoint{Kind: KindOpenAI, BaseURL: refSrv.URL + "/v1", Model: "m"},
		Candidate: CompareEndpoint{Kind: KindOpenAI, BaseURL: partialSrv.URL + "/v1", Model: "m"},
		Prompts:   prompts,
	})
	if err != nil {
		t.Fatalf("Compare(partial): %v", err)
	}
	if partialRep.Verdict != "PARTIAL" {
		t.Fatalf("Verdict: got %q, want PARTIAL", partialRep.Verdict)
	}

	divSrv := mockCompareServer(t, func(prompt string, _ *float64) (string, int) {
		return "zzzzz completely different", http.StatusOK
	})
	defer divSrv.Close()

	divRep, err := Compare(context.Background(), CompareConfig{
		Reference: CompareEndpoint{Kind: KindOpenAI, BaseURL: refSrv.URL + "/v1", Model: "m"},
		Candidate: CompareEndpoint{Kind: KindOpenAI, BaseURL: divSrv.URL + "/v1", Model: "m"},
		Prompts:   prompts,
	})
	if err != nil {
		t.Fatalf("Compare(diverged): %v", err)
	}
	if divRep.Verdict != "DIVERGED" {
		t.Fatalf("Verdict: got %q, want DIVERGED", divRep.Verdict)
	}

	errSrv := mockCompareServer(t, func(prompt string, _ *float64) (string, int) {
		return "boom", http.StatusInternalServerError
	})
	defer errSrv.Close()

	errRep, err := Compare(context.Background(), CompareConfig{
		Reference: CompareEndpoint{Kind: KindOpenAI, BaseURL: refSrv.URL + "/v1", Model: "m"},
		Candidate: CompareEndpoint{Kind: KindOpenAI, BaseURL: errSrv.URL + "/v1", Model: "m"},
		Prompts:   prompts,
	})
	if err != nil {
		t.Fatalf("Compare(error): %v", err)
	}
	if errRep.Verdict != "ERROR" {
		t.Fatalf("Verdict: got %q, want ERROR", errRep.Verdict)
	}
}
