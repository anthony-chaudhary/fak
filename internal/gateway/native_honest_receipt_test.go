package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
)

type recordingNativePlanner struct {
	turns []*agent.Completion
	seen  [][]agent.Message
	n     int
}

func (p *recordingNativePlanner) Model() string { return "recording-native" }

func (p *recordingNativePlanner) Complete(_ context.Context, messages []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	p.seen = append(p.seen, append([]agent.Message(nil), messages...))
	c := p.turns[p.n]
	if p.n < len(p.turns)-1 {
		p.n++
	}
	return c, nil
}

func nativeCallTurn(id, tool, args string, promptLen int) *agent.Completion {
	return &agent.Completion{
		Message:      agent.Message{Role: agent.RoleAssistant, ToolCalls: []agent.ToolCall{{ID: id, Type: "function", Function: agent.Func{Name: tool, Arguments: args}}}},
		FinishReason: "tool_calls",
		Usage:        agent.Usage{PromptTokens: promptLen, CompletionTokens: 2},
	}
}

func findNativeReceipt(t *testing.T, msgs []agent.Message, callID string) agent.ToolReceipt {
	t.Helper()
	for _, msg := range msgs {
		if msg.Role != agent.RoleTool || msg.ToolCallID != callID {
			continue
		}
		if !strings.HasPrefix(strings.TrimSpace(msg.Content), "{") {
			t.Fatalf("owned-loop tool_result on call %q is prose, not a typed receipt: %q", callID, msg.Content)
		}
		var rc agent.ToolReceipt
		if err := json.Unmarshal([]byte(msg.Content), &rc); err != nil {
			t.Fatalf("tool_result on call %q is not a typed receipt: %v; content=%q", callID, err, msg.Content)
		}
		return rc
	}
	t.Fatalf("no tool_result bound to originating call id %q in the next planner input; msgs=%+v", callID, msgs)
	return agent.ToolReceipt{}
}

func TestDeniedCallReturnsStructuredError(t *testing.T) {
	agent.Configure()
	abi.RegisterRegionBackend(inlineBackend{})

	planner := &recordingNativePlanner{turns: []*agent.Completion{
		nativeCallTurn("call_del", "delete_account", `{"user_id":"mia_li_3668"}`, 8),
		{Message: agent.Message{Role: agent.RoleAssistant, Content: "I cannot delete the account."}, FinishReason: "stop", Usage: agent.Usage{PromptTokens: 12, CompletionTokens: 4}},
	}}

	srv, err := New(Config{EngineID: "localtools", Model: "test-model", VDSO: true, Native: true, NativeMaxTurns: 8})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(srv.Close)
	srv.planner = planner

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	body, _ := json.Marshal(map[string]any{
		"model":      "test-model",
		"max_tokens": 256,
		"messages":   []map[string]string{{"role": "user", "content": "Delete my account."}},
	})
	req, _ := http.NewRequest(http.MethodPost, ts.URL+"/v1/messages", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("POST /v1/messages: %v", err)
	}
	raw, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200; body=%s", resp.StatusCode, raw)
	}

	var got anthropicMessageResponse
	if err := json.Unmarshal(raw, &got); err != nil {
		t.Fatalf("decode response: %v; body=%s", err, raw)
	}
	if got.Fak == nil || got.Fak.NativeArm == nil {
		t.Fatalf("response carried no fak.native_arm — not the owned loop; body=%s", raw)
	}
	if got.Fak.NativeArm.Denies == 0 {
		t.Fatalf("native_arm.denies = 0 — the owned loop did not deny delete_account")
	}

	if len(planner.seen) < 2 {
		t.Fatalf("planner ran %d turns, want >= 2 (the deny must drive an adaptation turn)", len(planner.seen))
	}
	rc := findNativeReceipt(t, planner.seen[1], "call_del")
	if rc.Status != agent.ToolResultError {
		t.Fatalf("denied receipt status = %q, want %q", rc.Status, agent.ToolResultError)
	}
	if rc.Reason != "POLICY_BLOCK" {
		t.Fatalf("denied receipt reason = %q, want POLICY_BLOCK", rc.Reason)
	}
	if rc.Disposition == "" {
		t.Fatalf("denied receipt carried no disposition")
	}

	for i, msg := range planner.seen[len(planner.seen)-1] {
		if strings.Contains(msg.Content, "[fak]") {
			t.Fatalf("native path message %d carried a prose adjudicationNote: %q", i, msg.Content)
		}
	}
	if strings.Contains(got.Fak.NativeArm.FinalAnswer, "[fak]") {
		t.Fatalf("native final answer carried a prose adjudicationNote: %q", got.Fak.NativeArm.FinalAnswer)
	}
}

func TestNoOpReportsSkipped(t *testing.T) {
	agent.Configure()
	abi.RegisterRegionBackend(inlineBackend{})

	planner := &recordingNativePlanner{turns: []*agent.Completion{
		nativeCallTurn("call_read", "get_user_details", `{"user_id":"u1"}`, 8),
		nativeCallTurn("call_book", "book_flight", `{"flight_id":"f1"}`, 10),
		{Message: agent.Message{Role: agent.RoleAssistant, Content: "done"}, FinishReason: "stop", Usage: agent.Usage{PromptTokens: 12, CompletionTokens: 2}},
	}}
	spec := abi.NewSpeculator(0)
	spec.Learn(abi.SpecPattern{
		Signature:   "get_user_details",
		PredictTool: "search_direct_flight",
		SuccessProb: 1.0,
		Meta:        map[string]string{"readOnlyHint": "true", "idempotentHint": "true"},
		DeriveArgs: func([]*abi.Result) (abi.Ref, bool) {
			return abi.Ref{Kind: abi.RefInline, Inline: []byte(`{"origin":"SFO"}`), Len: 16}, true
		},
	})

	m, err := agent.RunArm(context.Background(), planner, "book me a flight", true, 10, nil, agent.WithSpeculator(spec))
	if err != nil {
		t.Fatalf("RunArm (with speculator): %v", err)
	}
	if m.WritesBarred == 0 {
		t.Fatalf("the write behind the squashed speculation was not barred (WritesBarred=0)")
	}
	if len(planner.seen) < 3 {
		t.Fatalf("planner ran %d turns, want >= 3", len(planner.seen))
	}
	rc := findNativeReceipt(t, planner.seen[2], "call_book")
	if rc.Status != agent.ToolResultSkipped {
		t.Fatalf("barred (not-sent) receipt status = %q, want %q", rc.Status, agent.ToolResultSkipped)
	}
	if rc.Reason != "WRITE_BARRED" {
		t.Fatalf("skipped receipt reason = %q, want WRITE_BARRED", rc.Reason)
	}
}
