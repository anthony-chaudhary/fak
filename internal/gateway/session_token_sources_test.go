package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/session"
)

func TestSessionTokenSources(t *testing.T) {
	srv := newTestServer(t)
	const trace = "trace-multi-source-live"

	// 1. Simulate network turn observation (Turn 1, CallID "call-1")
	turn := servedSessionTurn{
		traceID:   trace,
		turnIndex: 1,
		callID:    "call-1",
		srv:       srv,
	}
	netUsage := agent.Usage{
		PromptTokens:             100,
		CompletionTokens:         50,
		TotalTokens:              150,
		CacheReadInputTokens:     0,
		CacheCreationInputTokens: 0,
	}
	srv.debitServedSessionTurn(context.Background(), turn, netUsage, time.Second, nil)

	// 2. Simulate overlapping transcript observation for Turn 1, CallID "call-1".
	// Transcript has same turn/call but lower priority, with cache enrichment.
	srv.IngestSessionTokenRecord(session.TokenRecord{
		Source:        session.TokenSourceNativeTranscript,
		SessionID:     trace,
		TurnIndex:     1,
		CallID:        "call-1",
		PromptTokens:  100,
		OutputTokens:  50,
		TotalTokens:   150,
		CachedTokens:  25,
		CreatedTokens: 10,
	})

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	// 3. GET /v1/fak/session/{trace} should report total tokens from Network ground truth (150, not 300)
	resp, err := http.Get(ts.URL + "/v1/fak/session/" + trace)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/fak/session status = %d, want 200", resp.StatusCode)
	}
	var st SessionState
	if err := json.NewDecoder(resp.Body).Decode(&st); err != nil {
		t.Fatal(err)
	}
	if st.TokensUsed != 150 {
		t.Fatalf("TokensUsed = %d, want 150 (deduplicated network truth)", st.TokensUsed)
	}
	if st.TokenUsage != 150 {
		t.Fatalf("TokenUsage = %d, want 150", st.TokenUsage)
	}

	// 4. GET /v1/fak/session/{trace}/tokens should report merged totals and cache enrichment
	respTokens, err := http.Get(ts.URL + "/v1/fak/session/" + trace + "/tokens")
	if err != nil {
		t.Fatal(err)
	}
	defer respTokens.Body.Close()
	if respTokens.StatusCode != http.StatusOK {
		t.Fatalf("GET /tokens status = %d, want 200", respTokens.StatusCode)
	}
	var tokenResp struct {
		SessionID    string `json:"session_id"`
		PromptTokens int    `json:"prompt_tokens"`
		OutputTokens int    `json:"output_tokens"`
		TotalTokens  int    `json:"total_tokens"`
		CachedTokens int    `json:"cached_tokens"`
	}
	if err := json.NewDecoder(respTokens.Body).Decode(&tokenResp); err != nil {
		t.Fatal(err)
	}
	if tokenResp.TotalTokens != 150 {
		t.Fatalf("TotalTokens = %d, want 150", tokenResp.TotalTokens)
	}
	if tokenResp.CachedTokens != 25 {
		t.Fatalf("CachedTokens = %d, want 25 (enriched from transcript)", tokenResp.CachedTokens)
	}

	// 5. Add turn 2 only present in transcript
	srv.IngestSessionTokenRecord(session.TokenRecord{
		Source:       session.TokenSourceNativeTranscript,
		SessionID:    trace,
		TurnIndex:    2,
		CallID:       "call-2",
		PromptTokens: 80,
		OutputTokens: 40,
		TotalTokens:  120,
	})

	// Total across session should now be 150 + 120 = 270
	promptTot, outputTot, totalTot, _, _, ok := srv.SessionTokenTotals(trace)
	if !ok || totalTot != 270 {
		t.Fatalf("SessionTokenTotals total = %d (ok=%v), want 270", totalTot, ok)
	}
	if promptTot != 180 || outputTot != 90 {
		t.Fatalf("prompt=%d, output=%d, want 180 and 90", promptTot, outputTot)
	}

	// GET /v1/fak/sessions verifies list reflects 270
	listResp, err := http.Get(ts.URL + "/v1/fak/sessions")
	if err != nil {
		t.Fatal(err)
	}
	defer listResp.Body.Close()
	var list SessionListResponse
	if err := json.NewDecoder(listResp.Body).Decode(&list); err != nil {
		t.Fatal(err)
	}
	found := false
	for _, row := range list.Sessions {
		if row.TraceID == trace {
			found = true
			if row.TokensUsed != 270 {
				t.Fatalf("list row TokensUsed = %d, want 270", row.TokensUsed)
			}
		}
	}
	if !found {
		t.Fatalf("session %q not found in list response", trace)
	}

	// 6. Isolation check: another session should not bleed into this one
	const otherTrace = "trace-isolated-other"
	srv.IngestSessionTokenRecord(session.TokenRecord{
		Source:       session.TokenSourceNetwork,
		SessionID:    otherTrace,
		TurnIndex:    1,
		TotalTokens:  500,
		OutputTokens: 500,
	})
	if _, _, otherTot, _, _, _ := srv.SessionTokenTotals(otherTrace); otherTot != 500 {
		t.Fatalf("otherTrace total = %d, want 500", otherTot)
	}
	if _, _, mainTot, _, _, _ := srv.SessionTokenTotals(trace); mainTot != 270 {
		t.Fatalf("mainTrace total contaminated: got %d, want 270", mainTot)
	}
}

func TestSessionUsageSourcePriority(t *testing.T) {
	srv := newTestServer(t)
	const trace = "trace-priority-lattice"

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	// 1. Post Fallback observation for Turn 1
	bodyFallback, _ := json.Marshal(map[string]any{
		"source":        "fallback",
		"turn_index":    1,
		"call_id":       "call-1",
		"prompt_tokens": 100,
		"output_tokens": 100,
		"total_tokens":  200,
		"cached_tokens": 10,
	})
	resp, err := http.Post(ts.URL+"/v1/fak/session/"+trace+"/tokens", "application/json", bytes.NewReader(bodyFallback))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()

	stResp, err := http.Get(ts.URL + "/v1/fak/session/" + trace)
	if err != nil {
		t.Fatal(err)
	}
	var st SessionState
	json.NewDecoder(stResp.Body).Decode(&st)
	stResp.Body.Close()
	if st.TokensUsed != 200 {
		t.Fatalf("after fallback: TokensUsed = %d, want 200", st.TokensUsed)
	}

	// 2. Post Transcript observation for same Turn 1 (higher priority than Fallback)
	bodyTranscript, _ := json.Marshal(map[string]any{
		"source":        "transcript",
		"turn_index":    1,
		"call_id":       "call-1",
		"prompt_tokens": 90,
		"output_tokens": 90,
		"total_tokens":  180,
		"cached_tokens": 30,
	})
	resp, err = http.Post(ts.URL+"/v1/fak/session/"+trace+"/tokens", "application/json", bytes.NewReader(bodyTranscript))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()

	stResp, err = http.Get(ts.URL + "/v1/fak/session/" + trace)
	if err != nil {
		t.Fatal(err)
	}
	json.NewDecoder(stResp.Body).Decode(&st)
	stResp.Body.Close()
	if st.TokensUsed != 180 {
		t.Fatalf("after transcript: TokensUsed = %d, want 180", st.TokensUsed)
	}

	// 3. Post Stdout observation for same Turn 1 (higher priority than Transcript)
	bodyStdout, _ := json.Marshal(map[string]any{
		"source":        "stdout",
		"turn_index":    1,
		"call_id":       "call-1",
		"prompt_tokens": 85,
		"output_tokens": 85,
		"total_tokens":  170,
	})
	resp, err = http.Post(ts.URL+"/v1/fak/session/"+trace+"/tokens", "application/json", bytes.NewReader(bodyStdout))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()

	stResp, err = http.Get(ts.URL + "/v1/fak/session/" + trace)
	if err != nil {
		t.Fatal(err)
	}
	json.NewDecoder(stResp.Body).Decode(&st)
	stResp.Body.Close()
	if st.TokensUsed != 170 {
		t.Fatalf("after stdout: TokensUsed = %d, want 170", st.TokensUsed)
	}

	// 4. Post Network observation for same Turn 1 (highest priority)
	bodyNetwork, _ := json.Marshal(map[string]any{
		"source":        "network",
		"turn_index":    1,
		"call_id":       "call-1",
		"prompt_tokens": 80,
		"output_tokens": 80,
		"total_tokens":  160,
	})
	resp, err = http.Post(ts.URL+"/v1/fak/session/"+trace+"/tokens", "application/json", bytes.NewReader(bodyNetwork))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()

	stResp, err = http.Get(ts.URL + "/v1/fak/session/" + trace)
	if err != nil {
		t.Fatal(err)
	}
	json.NewDecoder(stResp.Body).Decode(&st)
	stResp.Body.Close()
	if st.TokensUsed != 160 {
		t.Fatalf("after network: TokensUsed = %d, want 160", st.TokensUsed)
	}

	// 5. Post lower priority observation again: network should remain unchanged
	resp, err = http.Post(ts.URL+"/v1/fak/session/"+trace+"/tokens", "application/json", bytes.NewReader(bodyTranscript))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()

	stResp, err = http.Get(ts.URL + "/v1/fak/session/" + trace)
	if err != nil {
		t.Fatal(err)
	}
	json.NewDecoder(stResp.Body).Decode(&st)
	stResp.Body.Close()
	if st.TokensUsed != 160 {
		t.Fatalf("after second transcript: TokensUsed = %d, want 160", st.TokensUsed)
	}

	// Check cached tokens were preserved/enriched
	_, _, _, cached, _, ok := srv.SessionTokenTotals(trace)
	if !ok || cached != 30 {
		t.Fatalf("cached tokens = %d (ok=%v), want 30", cached, ok)
	}
}
