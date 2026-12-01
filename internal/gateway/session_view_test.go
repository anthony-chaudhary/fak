package gateway

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/sessionview"
)

func TestSessionViewLive(t *testing.T) {
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})

	srv, err := New(Config{
		EngineID:            "test",
		Model:               "test-model",
		SessionViewCapacity: 4,
		WorkspaceAdmission:  string(WorkspaceAdmissionOpen),
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer srv.Close()

	const sessionID = "sess-bounded-live"

	// 1. Issue 3 tool calls via srv.syscall
	for i := 1; i <= 3; i++ {
		toolName := "allow_tool"
		rawArgs := `{"query":"test-payload-data"}`
		wv, env, err := srv.syscall(context.Background(), toolName, rawArgs, true, "", sessionID)
		if err != nil {
			t.Fatalf("syscall %d: %v", i, err)
		}
		if wv.Kind != "ALLOW" && wv.Kind != "TRANSFORM" {
			t.Fatalf("syscall %d unexpected verdict: %v", i, wv)
		}
		if env == nil {
			t.Fatalf("syscall %d nil envelope", i)
		}
	}

	// 2. Issue 3 token usage events via srv.debitServedSessionTurn
	turn := servedSessionTurn{
		traceID: sessionID,
		srv:     srv,
	}
	usages := []agent.Usage{
		{PromptTokens: 100, CompletionTokens: 50, TotalTokens: 150},
		{PromptTokens: 80, CompletionTokens: 40, TotalTokens: 120},
		{PromptTokens: 60, CompletionTokens: 30, TotalTokens: 90},
	}
	for i, u := range usages {
		srv.debitServedSessionTurn(context.Background(), turn, u, time.Millisecond*50, nil)
		_ = i
	}

	// Total events emitted = 3 tool calls + 3 token debits = 6 events.
	// Configured capacity is 4.
	snap, ok := srv.SessionViewSnapshot(sessionID)
	if !ok {
		t.Fatalf("SessionViewSnapshot returned false for %q", sessionID)
	}

	// 3. Verify bounded detail retention (FIFO)
	if snap.RetainedCount() != 4 {
		t.Fatalf("RetainedCount = %d, want 4 (bounded by capacity)", snap.RetainedCount())
	}
	if len(snap.DetailRows) != 4 {
		t.Fatalf("len(DetailRows) = %d, want 4", len(snap.DetailRows))
	}
	if snap.Summary.EvictedEvents != 2 {
		t.Fatalf("EvictedEvents = %d, want 2 (6 total - 4 capacity)", snap.Summary.EvictedEvents)
	}

	// 4. Verify monotonic summary counters preserved cumulative totals
	if snap.Summary.TotalEvents != 6 {
		t.Fatalf("TotalEvents = %d, want 6", snap.Summary.TotalEvents)
	}
	if snap.Summary.TotalToolCalls != 3 {
		t.Fatalf("TotalToolCalls = %d, want 3", snap.Summary.TotalToolCalls)
	}
	wantTotalTokens := int64(150 + 120 + 90)
	if snap.Summary.TotalTokens != wantTotalTokens {
		t.Fatalf("TotalTokens = %d, want %d", snap.Summary.TotalTokens, wantTotalTokens)
	}
	wantPromptTokens := int64(100 + 80 + 60)
	if snap.Summary.PromptTokens != wantPromptTokens {
		t.Fatalf("PromptTokens = %d, want %d", snap.Summary.PromptTokens, wantPromptTokens)
	}
	wantOutputTokens := int64(50 + 40 + 30)
	if snap.Summary.OutputTokens != wantOutputTokens {
		t.Fatalf("OutputTokens = %d, want %d", snap.Summary.OutputTokens, wantOutputTokens)
	}

	// 5. Verify detail rows do not leak raw sensitive argument payloads
	for _, tc := range snap.ToolCalls {
		if tc.Arguments != "" {
			t.Fatalf("ToolCallRow retained raw arguments: %q, want empty (payload-free)", tc.Arguments)
		}
		if tc.Result != "" {
			t.Fatalf("ToolCallRow retained raw result: %q, want empty (payload-free)", tc.Result)
		}
	}

	// 6. Test GET /v1/fak/session/{trace_id}/view HTTP endpoint
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	resp, err := http.Get(ts.URL + "/v1/fak/session/" + sessionID + "/view")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /view status = %d, want 200", resp.StatusCode)
	}
	var httpSnap struct {
		Summary     sessionview.SnapshotSummary `json:"summary"`
		DetailRows  []json.RawMessage           `json:"detail_rows"`
		ToolCalls   []sessionview.ToolCallRow   `json:"tool_calls"`
		TokenUsages []sessionview.TokenUsageRow `json:"token_usages"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&httpSnap); err != nil {
		t.Fatal(err)
	}
	if httpSnap.Summary.TotalEvents != 6 {
		t.Fatalf("HTTP snapshot TotalEvents = %d, want 6", httpSnap.Summary.TotalEvents)
	}
	if httpSnap.Summary.EvictedEvents != 2 {
		t.Fatalf("HTTP snapshot EvictedEvents = %d, want 2", httpSnap.Summary.EvictedEvents)
	}
	if len(httpSnap.DetailRows) != 4 {
		t.Fatalf("HTTP snapshot RetainedCount = %d, want 4", len(httpSnap.DetailRows))
	}

	// 7. Test cross-session isolation
	const otherSessionID = "sess-isolated-other"
	srv.debitServedSessionTurn(context.Background(), servedSessionTurn{traceID: otherSessionID, srv: srv}, agent.Usage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15}, time.Millisecond, nil)

	otherSnap, ok := srv.SessionViewSnapshot(otherSessionID)
	if !ok {
		t.Fatalf("SessionViewSnapshot returned false for other session %q", otherSessionID)
	}
	if otherSnap.Summary.TotalEvents != 1 {
		t.Fatalf("otherSession TotalEvents = %d, want 1", otherSnap.Summary.TotalEvents)
	}
	if otherSnap.Summary.TotalTokens != 15 {
		t.Fatalf("otherSession TotalTokens = %d, want 15", otherSnap.Summary.TotalTokens)
	}

	// Verify primary session was unaffected by otherSession
	snapAfter, _ := srv.SessionViewSnapshot(sessionID)
	if snapAfter.Summary.TotalEvents != 6 || snapAfter.Summary.TotalTokens != wantTotalTokens {
		t.Fatalf("primary session state was contaminated by other session")
	}
}
