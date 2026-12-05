package gateway

import (
	"context"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/vdso"
)

func warmServedRead(t *testing.T, srv *Server, tool, args string) {
	t.Helper()
	wv, _, err := srv.syscall(context.Background(), tool, args, true, "", "warm")
	if err != nil {
		t.Fatalf("warm read %s: %v", tool, err)
	}
	if wv.Kind != "ALLOW" {
		t.Fatalf("warm read %s: verdict=%q, want ALLOW", tool, wv.Kind)
	}
}

func proposeMessagesTurn(t *testing.T, srv *Server, calls []agent.ToolCall) anthropicMessageResponse {
	t.Helper()
	srv.planner = stubPlanner{comp: &agent.Completion{
		Message:      agent.Message{Role: agent.RoleAssistant, ToolCalls: calls},
		FinishReason: "tool_calls",
	}}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()
	body := `{"model":"claude-opus-4-8","max_tokens":64,"messages":[{"role":"user","content":"go"}]}`
	return postAnthropic(t, ts.URL, "served-inline-trace", body)
}

func countToolUse(resp anthropicMessageResponse) (toolUse int, text string) {
	for _, b := range resp.Content {
		switch b.Type {
		case "tool_use":
			toolUse++
		case "text":
			text += b.Text
		}
	}
	return toolUse, text
}

func TestServedInline_FullServe(t *testing.T) {
	srv, _ := newSharingServer(t, vdso.Global)
	const tool, args = "get_doc", `{"id":"refund-policy"}`

	warmServedRead(t, srv, tool, args) // fills tier-2; this is the only engine call.
	engineAfterWarm := srv.k.Counters().EngineCalls
	servedBefore := srv.metrics.servedInlineSnapshot()

	resp := proposeMessagesTurn(t, srv, []agent.ToolCall{
		{ID: "c1", Type: "function", Function: agent.Func{Name: tool, Arguments: args}},
	})

	toolUse, text := countToolUse(resp)
	if toolUse != 0 {
		t.Fatalf("full-serve: %d surviving tool_use blocks, want 0 (the read was served from the vDSO)", toolUse)
	}
	if !strings.Contains(text, tool) || !strings.Contains(text, "served from cache") {
		t.Fatalf("full-serve: served answer not folded into assistant text; got %q", text)
	}
	if resp.StopReason != "end_turn" {
		t.Fatalf("full-serve: stop_reason=%q, want end_turn (no surviving tool_use)", resp.StopReason)
	}
	if got := srv.metrics.servedInlineSnapshot(); got != servedBefore+1 {
		t.Fatalf("full-serve: served_inline counter %d -> %d, want +1", servedBefore, got)
	}
	if got := srv.k.Counters().EngineCalls; got != engineAfterWarm {
		t.Fatalf("full-serve: EngineCalls %d -> %d, the served turn re-dispatched to the engine (round-trip NOT saved)", engineAfterWarm, got)
	}
}

func TestServedInline_Partial(t *testing.T) {
	srv, _ := newSharingServer(t, vdso.Global)
	const warmTool, warmArgs = "get_doc", `{"id":"refund-policy"}`
	const coldTool, coldArgs = "get_other", `{"id":"never-warmed"}`

	warmServedRead(t, srv, warmTool, warmArgs)
	servedBefore := srv.metrics.servedInlineSnapshot()

	resp := proposeMessagesTurn(t, srv, []agent.ToolCall{
		{ID: "warm", Type: "function", Function: agent.Func{Name: warmTool, Arguments: warmArgs}},
		{ID: "cold", Type: "function", Function: agent.Func{Name: coldTool, Arguments: coldArgs}},
	})

	toolUse, text := countToolUse(resp)
	if toolUse != 1 {
		t.Fatalf("partial: %d surviving tool_use, want 1 (the cold read the client must still run)", toolUse)
	}
	if !strings.Contains(text, warmTool) {
		t.Fatalf("partial: warm read not served inline as text; got %q", text)
	}
	if resp.StopReason != "tool_use" {
		t.Fatalf("partial: stop_reason=%q, want tool_use (a call survived)", resp.StopReason)
	}
	if got := srv.metrics.servedInlineSnapshot(); got != servedBefore+1 {
		t.Fatalf("partial: served_inline counter %d -> %d, want +1", servedBefore, got)
	}
}

func TestServedInline_Miss(t *testing.T) {
	srv, _ := newSharingServer(t, vdso.Global)
	const tool, args = "get_cold", `{"id":"cold"}`
	servedBefore := srv.metrics.servedInlineSnapshot()

	resp := proposeMessagesTurn(t, srv, []agent.ToolCall{
		{ID: "c1", Type: "function", Function: agent.Func{Name: tool, Arguments: args}},
	})

	toolUse, text := countToolUse(resp)
	if toolUse != 1 {
		t.Fatalf("miss: %d surviving tool_use, want 1 (an unserved read goes to the client)", toolUse)
	}
	if strings.Contains(text, "served from cache") {
		t.Fatalf("miss: a served-text block appeared for a cache miss; got %q", text)
	}
	if resp.StopReason != "tool_use" {
		t.Fatalf("miss: stop_reason=%q, want tool_use", resp.StopReason)
	}
	if got := srv.metrics.servedInlineSnapshot(); got != servedBefore {
		t.Fatalf("miss: served_inline counter moved %d -> %d on a cache miss", servedBefore, got)
	}
}
