package gateway

import (
	"context"
	"reflect"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func ctxViewSession() []agent.Message {
	return []agent.Message{
		{Role: agent.RoleSystem, Content: "You are a support agent. Use the tools to help."},
		{Role: agent.RoleUser, Content: "rotate the auth token and check the refund policy"},
		{Role: agent.RoleTool, Name: "WebSearch", Content: "auth token rotation runbook: mint roll revoke"},
		{Role: agent.RoleTool, Name: "Read", Content: "refund policy: full refund within 30 days"},
		{Role: agent.RoleTool, Name: "Read", Content: "weather sunny 22C light wind from the west"},
	}
}

func messageTokens(ms []agent.Message) int {
	n := 0
	for _, m := range ms {
		n += (len(m.Content) + 3) / 4
	}
	return n
}

func TestCtxViewOffIsByteForByteUnchanged(t *testing.T) {
	ctx := context.Background()
	in := ctxViewSession()

	off := &Server{} // ctxView == nil
	if got := off.maybePlanMessages(ctx, "t1", in); !reflect.DeepEqual(got, in) {
		t.Fatalf("OFF (nil planner) must return the input byte-for-byte unchanged: got %+v want %+v", got, in)
	}
	disabled := &Server{ctxView: &agent.CtxViewPlanner{Enabled: false, Budget: 1024}}
	if got := disabled.maybePlanMessages(ctx, "t1", in); !reflect.DeepEqual(got, in) {
		t.Fatalf("a disabled planner must be an identity: got %+v want %+v", got, in)
	}
}

func TestCtxViewOnRewritesHistoryUnderBudget(t *testing.T) {
	ctx := context.Background()
	const budget = 28 // tight window: elides at least one span (the weather miss)
	on := &Server{
		ctxView: &agent.CtxViewPlanner{Enabled: true, Budget: budget},
		logf:    func(string, ...any) {},
	}
	session := ctxViewSession()

	planned := on.maybePlanMessages(ctx, "session-A", session)

	if reflect.DeepEqual(planned, session) {
		t.Fatal("ON path must rewrite the history (planned must differ from the full transcript)")
	}
	if tokens := messageTokens(planned); tokens > budget {
		t.Errorf("planned view %d tokens must be <= budget %d", tokens, budget)
	}
	if len(planned) == 0 {
		t.Fatal("the planned history must be non-empty")
	}
	for _, m := range planned {
		if len(m.Content) == 0 {
			t.Errorf("a rendered resident span must carry its bytes, got empty content role=%q", m.Role)
		}
	}
	if messageTokens(session) <= budget {
		t.Fatalf("test session must exceed the budget for the rewrite to be meaningful: full=%d budget=%d",
			messageTokens(session), budget)
	}
}

func TestCtxViewSkipsStructuredToolContinuation(t *testing.T) {
	ctx := context.Background()
	const budget = 8
	on := &Server{
		ctxView: &agent.CtxViewPlanner{Enabled: true, Budget: budget},
		logf:    func(string, ...any) {},
	}
	session := []agent.Message{
		{Role: agent.RoleSystem, Content: "You are a coding agent."},
		{Role: agent.RoleUser, Content: "read the file"},
		{Role: agent.RoleAssistant, ToolCalls: []agent.ToolCall{{
			ID: "call_1", Type: "function", Function: agent.Func{Name: "Read", Arguments: `{"file_path":"main.go"}`},
		}}},
		{Role: agent.RoleTool, ToolCallID: "call_1", Name: "Read", Content: "package main"},
	}

	if got := on.maybePlanMessages(ctx, "tool-session", session); !reflect.DeepEqual(got, session) {
		t.Fatalf("ctxview must not rewrite structured tool continuations:\n got=%+v\nwant=%+v", got, session)
	}
}

func TestSessionPlannerPathMatchesStateless(t *testing.T) {
	ctx := context.Background()
	const budget = 28
	session := ctxViewSession()

	stateless := &Server{ctxView: &agent.CtxViewPlanner{Enabled: true, Budget: budget}, logf: func(string, ...any) {}}
	keyed := &Server{ctxView: &agent.CtxViewPlanner{Enabled: true, Budget: budget}, logf: func(string, ...any) {}}

	want := stateless.maybePlanMessages(ctx, "", session)   // empty trace -> stateless path
	got := keyed.maybePlanMessages(ctx, "trace-X", session) // keyed -> per-session planner
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("per-session path must match the stateless path:\n got=%+v\nwant=%+v", got, want)
	}
}

func TestSessionPlannersDoNotCrossContaminate(t *testing.T) {
	ctx := context.Background()
	const budget = 28
	s := &Server{ctxView: &agent.CtxViewPlanner{Enabled: true, Budget: budget}, logf: func(string, ...any) {}}

	sessionA := ctxViewSession()
	sessionB := []agent.Message{
		{Role: agent.RoleSystem, Content: "You are a billing agent."},
		{Role: agent.RoleUser, Content: "summarize the invoice disputes from last quarter"},
		{Role: agent.RoleTool, Name: "Read", Content: "dispute log: 14 open, 3 escalated, 2 refunded"},
	}

	_ = s.maybePlanMessages(ctx, "b", sessionB)
	gotA := s.maybePlanMessages(ctx, "a", sessionA)

	ref := &Server{ctxView: &agent.CtxViewPlanner{Enabled: true, Budget: budget}, logf: func(string, ...any) {}}
	wantA := ref.maybePlanMessages(ctx, "a", sessionA)
	if !reflect.DeepEqual(gotA, wantA) {
		t.Fatalf("trace 'a' view was contaminated by trace 'b':\n got=%+v\nwant=%+v", gotA, wantA)
	}

	if s.sessionPlannerFor("a") == s.sessionPlannerFor("b") {
		t.Fatal("distinct traces must hold distinct per-session planners")
	}
}
