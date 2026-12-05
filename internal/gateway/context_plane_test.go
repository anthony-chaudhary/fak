package gateway

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func TestParseCtxPagingModeSpelling(t *testing.T) {
	cases := []struct {
		raw  string
		want string
		ok   bool
	}{
		{"", CtxPagingAuto, true},
		{"auto", CtxPagingAuto, true},
		{" on ", CtxPagingOn, true},
		{"1", CtxPagingOn, true},
		{"OFF", CtxPagingOff, true},
		{"raw", CtxPagingOff, true},
		{"maybe", "", false},
	}
	for _, tc := range cases {
		got, err := ParseCtxPagingMode(tc.raw)
		if tc.ok && (err != nil || got != tc.want) {
			t.Errorf("ParseCtxPagingMode(%q) = (%q,%v), want (%q,nil)", tc.raw, got, err, tc.want)
		}
		if !tc.ok && err == nil {
			t.Errorf("ParseCtxPagingMode(%q) must fail loud, got %q", tc.raw, got)
		}
	}
}

func TestParseChatToolResultElideModeSpelling(t *testing.T) {
	cases := []struct {
		raw  string
		want string
		ok   bool
	}{
		{"", ChatToolResultElideOn, true},
		{"on", ChatToolResultElideOn, true},
		{"TRUE", ChatToolResultElideOn, true},
		{"off", ChatToolResultElideOff, true},
		{"disabled", ChatToolResultElideOff, true},
		{"perhaps", "", false},
	}
	for _, tc := range cases {
		got, err := ParseChatToolResultElideMode(tc.raw)
		if tc.ok && (err != nil || got != tc.want) {
			t.Errorf("ParseChatToolResultElideMode(%q) = (%q,%v), want (%q,nil)", tc.raw, got, err, tc.want)
		}
		if !tc.ok && err == nil {
			t.Errorf("ParseChatToolResultElideMode(%q) must fail loud, got %q", tc.raw, got)
		}
	}
}

func TestServePostureConstsAreRaw(t *testing.T) {
	if DefaultServeCtxPaging != CtxPagingOff {
		t.Fatalf("DefaultServeCtxPaging must be off (the raw serving-router posture), got %q", DefaultServeCtxPaging)
	}
	if DefaultServeChatToolResultElide != ChatToolResultElideOff {
		t.Fatalf("DefaultServeChatToolResultElide must be off (the raw serving-router posture), got %q", DefaultServeChatToolResultElide)
	}
}

func TestUnparsableContextPlanePosturesFailLoud(t *testing.T) {
	if _, err := New(Config{EngineID: "mock", Model: "m", CtxPaging: "perhaps"}); err == nil {
		t.Fatal("unparsable CtxPaging must fail New loud")
	}
	if _, err := New(Config{EngineID: "mock", Model: "m", ChatToolResultElide: "perhaps"}); err == nil {
		t.Fatal("unparsable ChatToolResultElide must fail New loud")
	}
}

func TestChatCtxPagingPosturePrecedence(t *testing.T) {
	newReq := func(header string) *http.Request {
		r, _ := http.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
		if header != "" {
			r.Header.Set(HeaderCtxPaging, header)
		}
		return r
	}
	tools := []agent.ToolDef{{Type: "function", Function: agent.ToolDefFunction{Name: "mcp__fak__fak_read", Description: "read file"}}}

	srv := newTestServerWithConfig(t, Config{EngineID: "test", Model: "test-model"})
	if got := srv.resolveChatCtxPaging(newReq(""), tools); got.suppressReason != "" {
		t.Fatalf("empty config with no header/env must stay auto (pageable), got suppression %q", got.suppressReason)
	}
	t.Setenv(envCtxPaging, "off")
	if got := srv.resolveChatCtxPaging(newReq(""), tools); got.suppressReason == "" {
		t.Fatal("env off must suppress paging over the empty-config auto posture")
	}
	if got := srv.resolveChatCtxPaging(newReq("on"), tools); got.suppressReason != "" {
		t.Fatalf("header on must win over env off, got suppression %q", got.suppressReason)
	}

	serve := newTestServerWithConfig(t, Config{EngineID: "test", Model: "test-model", CtxPaging: CtxPagingOff})
	osUnset := func() { t.Setenv(envCtxPaging, "") }
	osUnset()
	if got := serve.resolveChatCtxPaging(newReq(""), tools); got.suppressReason == "" {
		t.Fatal("serve posture off must suppress paging when no header/env overrides")
	}
	t.Setenv(envCtxPaging, "on")
	if got := serve.resolveChatCtxPaging(newReq(""), tools); got.suppressReason != "" {
		t.Fatal("env on must win over the serve off posture")
	}
	if got := serve.resolveChatCtxPaging(newReq("off"), tools); got.suppressReason == "" {
		t.Fatal("header off must win over env on")
	}
}

func TestChatElideOffPostureKeepsWireByteIdentical(t *testing.T) {
	t.Setenv("FAK_RESPONSES_ELIDE_THRESHOLD", "256") // would elide at the armed posture
	serve := newTestServerWithConfig(t, Config{
		EngineID:            "test",
		Model:               "test-model",
		CtxPaging:           CtxPagingOff,
		ChatToolResultElide: ChatToolResultElideOff,
	})
	planner := &capturingResponsesPlanner{
		comp: &agent.Completion{
			FinishReason: "stop",
			Message:      agent.Message{Role: agent.RoleAssistant, Content: "ok"},
		},
	}
	serve.planner = planner

	ts := httptest.NewServer(serve.Handler())
	defer ts.Close()

	bigOutput := strings.Repeat("C", 2000)
	body := map[string]any{
		"model": "test-model",
		"messages": []any{
			map[string]any{"role": "user", "content": "turn 0"},
			map[string]any{"role": "tool", "tool_call_id": "c0", "content": bigOutput},
			map[string]any{"role": "user", "content": "turn 1"},
			map[string]any{"role": "tool", "tool_call_id": "c1", "content": "r1"},
			map[string]any{"role": "tool", "tool_call_id": "c2", "content": "r2"},
			map[string]any{"role": "tool", "tool_call_id": "c3", "content": "r3"},
			map[string]any{"role": "tool", "tool_call_id": "c4", "content": "r4"},
			map[string]any{"role": "user", "content": "turn 2"},
		},
		"tools": []any{
			map[string]any{"type": "function", "function": map[string]any{"name": "mcp__fak__fak_read", "description": "read file"}},
		},
	}
	raw, _ := json.Marshal(body)
	req, _ := http.NewRequest(http.MethodPost, ts.URL+"/v1/chat/completions", bytes.NewReader(raw))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Trace-Id", "t-ctx-plane-raw")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200, got %d", resp.StatusCode)
	}

	if len(planner.messages) < 8 {
		t.Fatalf("expected >= 8 messages forwarded, got %d", len(planner.messages))
	}
	if got := planner.messages[1].Content; got != bigOutput {
		t.Fatalf("raw context plane must forward the oversized tool result byte-identically, got %d bytes with prefix %q", len(got), truncate(got, 64))
	}
	for _, tool := range planner.tools {
		if strings.Contains(tool.Function.Name, "fak_context_restore") {
			t.Fatalf("raw context plane must not auto-advertise the restore tool, found %q", tool.Function.Name)
		}
	}
	if h := resp.Header.Get(HeaderCtxPaging); !strings.HasPrefix(h, "off;") {
		t.Fatalf("raw context plane paging header = %q, want off;...", h)
	}
}

func TestChatElideOffPostureStillRecoversCarriedMarkers(t *testing.T) {
	serve := newTestServerWithConfig(t, Config{
		EngineID:            "test",
		Model:               "test-model",
		CtxPaging:           CtxPagingOff,
		ChatToolResultElide: ChatToolResultElideOff,
	})
	planner := &capturingResponsesPlanner{
		comp: &agent.Completion{
			FinishReason: "stop",
			Message:      agent.Message{Role: agent.RoleAssistant, Content: "ok"},
		},
	}
	serve.planner = planner

	ts := httptest.NewServer(serve.Handler())
	defer ts.Close()

	carried := "...[fak: tool output elided (len=48000 bytes); recover original via fak_context_restore id=sha256:" + strings.Repeat("a", 64) + "]..."
	body := map[string]any{
		"model": "test-model",
		"messages": []any{
			map[string]any{"role": "user", "content": "turn 0"},
			map[string]any{"role": "tool", "tool_call_id": "c0", "content": carried},
			map[string]any{"role": "user", "content": "turn 1"},
		},
		"tools": []any{
			map[string]any{"type": "function", "function": map[string]any{"name": "mcp__fak__fak_read", "description": "read file"}},
		},
	}
	raw, _ := json.Marshal(body)
	req, _ := http.NewRequest(http.MethodPost, ts.URL+"/v1/chat/completions", bytes.NewReader(raw))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Trace-Id", "t-ctx-plane-carried")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()

	found := false
	for _, tool := range planner.tools {
		if strings.Contains(tool.Function.Name, "fak_context_restore") {
			found = true
		}
	}
	if !found {
		t.Fatal("a history already carrying an elided marker must still get the restore tool advertised (defensive recovery)")
	}
}

func TestRestoreAffordanceArmed(t *testing.T) {
	armed := newTestServerWithConfig(t, Config{EngineID: "test", Model: "test-model"})
	if !armed.restoreAffordanceArmed(ctxPagingDecision{}) {
		t.Fatal("library default (elide armed) must report the affordance armed")
	}
	raw := newTestServerWithConfig(t, Config{
		EngineID:            "test",
		Model:               "test-model",
		CtxPaging:           CtxPagingOff,
		ChatToolResultElide: ChatToolResultElideOff,
	})
	if raw.restoreAffordanceArmed(ctxPagingDecision{suppressReason: "operator_off"}) {
		t.Fatal("raw context plane with a suppressed paging decision must report the affordance unarmed")
	}
	if !raw.restoreAffordanceArmed(ctxPagingDecision{}) {
		t.Fatal("raw context plane with a live paging decision (header/env on) must report the affordance armed")
	}
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}
