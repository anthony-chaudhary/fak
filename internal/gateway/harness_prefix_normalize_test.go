package gateway

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
)

// harness_prefix_normalize_test.go — parent and subagent requests from a third-party
// harness must render to the SAME system+tools head so radix prefix-KV reuse fires.
// The witnesses read the body the gateway actually forwards to an OpenAI-compatible
// upstream (the strix serving shape: fak proxying to llama-server), for both the
// Anthropic /v1/messages wire and the /v1/chat/completions wire.

type forwardedChat struct {
	Messages []capturedMessage `json:"messages"`
	Tools    json.RawMessage   `json:"tools"`
}

// captureForwardedChats records every request body an OpenAI-compatible mock upstream
// receives and answers each with a trivial no-tool completion.
func captureForwardedChats(t *testing.T, got *[]forwardedChat) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("read upstream body: %v", err)
			return
		}
		var fc forwardedChat
		if err := json.Unmarshal(raw, &fc); err != nil {
			t.Errorf("decode upstream request: %v", err)
			return
		}
		*got = append(*got, fc)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":11,"completion_tokens":1,"total_tokens":12}}`))
	}))
}

func newPrefixProxyGateway(t *testing.T, upstreamURL string) *httptest.Server {
	t.Helper()
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})
	srv, err := New(Config{EngineID: "test", Model: "test-model", BaseURL: upstreamURL, Provider: "openai"})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)
	return ts
}

func postPrefixJSON(t *testing.T, url string, body any) {
	t.Helper()
	raw, err := json.Marshal(body)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := http.Post(url, "application/json", bytes.NewReader(raw))
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("status = %d: %s", resp.StatusCode, b)
	}
}

// renderedHead is the forwarded request's system+tools section as one text: the
// order a chat template lays it out (tools, then the standing system prompt).
func renderedHead(fc forwardedChat) string {
	var sys strings.Builder
	for _, m := range fc.Messages {
		if m.Role != agent.RoleSystem && m.Role != "developer" {
			break
		}
		sys.WriteString(m.Content)
		sys.WriteString("\n")
	}
	return string(fc.Tools) + "\n" + sys.String()
}

// renderedFull is renderedHead followed by the conversation turns.
func renderedFull(fc forwardedChat) string {
	var b strings.Builder
	b.WriteString(renderedHead(fc))
	for _, m := range fc.Messages {
		if m.Role == agent.RoleSystem || m.Role == "developer" {
			continue
		}
		b.WriteString(m.Role + ": " + m.Content + "\n")
	}
	return b.String()
}

// assertSharedHead is the closed contract: the parent's and child's rendered text
// agree through the end of the system+tools section, the heads are non-empty, tools
// arrive sorted by name, and the billing header never reaches the upstream.
func assertSharedHead(t *testing.T, got []forwardedChat, wantTools []string) {
	t.Helper()
	if len(got) != 2 {
		t.Fatalf("upstream saw %d requests, want 2", len(got))
	}
	parent, child := got[0], got[1]
	head := renderedHead(parent)
	if head != renderedHead(child) {
		t.Fatalf("system+tools heads differ:\nparent=%q\nchild =%q", head, renderedHead(child))
	}
	if cp := commonPrefixLen(renderedFull(parent), renderedFull(child)); cp < len(head) {
		t.Fatalf("rendered common prefix = %d bytes, want >= system+tools head %d", cp, len(head))
	}
	var tools []struct {
		Function struct {
			Name string `json:"name"`
		} `json:"function"`
	}
	if err := json.Unmarshal(parent.Tools, &tools); err != nil {
		t.Fatalf("decode forwarded tools: %v", err)
	}
	var names []string
	for _, tl := range tools {
		names = append(names, tl.Function.Name)
	}
	if strings.Join(names, ",") != strings.Join(wantTools, ",") {
		t.Fatalf("forwarded tool order = %v, want %v", names, wantTools)
	}
	for _, fc := range got {
		for _, m := range fc.Messages {
			if strings.Contains(m.Content, agent.AnthropicBillingHeaderPrefix) {
				t.Fatalf("billing header forwarded upstream in %s message", m.Role)
			}
		}
	}
}

// assertVolatileRelocated: the volatile date line left the system prompt but was not
// dropped — it rides the first user turn.
func assertVolatileRelocated(t *testing.T, fc forwardedChat, line string) {
	t.Helper()
	for _, m := range fc.Messages {
		if m.Role == agent.RoleUser {
			if !strings.Contains(m.Content, line) {
				t.Fatalf("first user turn %q lost the relocated %q", m.Content, line)
			}
			return
		}
		if strings.Contains(m.Content, line) {
			t.Fatalf("%q still inside the %s head", line, m.Role)
		}
	}
	t.Fatal("no user turn forwarded")
}

func anthropicTool(name string) map[string]any {
	return map[string]any{"name": name, "description": name + " tool", "input_schema": map[string]any{"type": "object"}}
}

// fak-test:runtime slow est=1s
func TestMessagesForwardedPrefixSharedAcrossParentAndSubagent(t *testing.T) {
	var got []forwardedChat
	upstream := captureForwardedChats(t, &got)
	defer upstream.Close()
	ts := newPrefixProxyGateway(t, upstream.URL)

	request := func(billing, date, user string, tools ...string) map[string]any {
		var defs []map[string]any
		for _, n := range tools {
			defs = append(defs, anthropicTool(n))
		}
		return map[string]any{
			"model": "test-model", "max_tokens": 64,
			"system": []map[string]any{
				{"type": "text", "text": billing},
				{"type": "text", "text": "You are Claude Code, a coding agent.\nToday's date: " + date},
			},
			"messages": []map[string]any{{"role": "user", "content": user}},
			"tools":    defs,
		}
	}
	postPrefixJSON(t, ts.URL+"/v1/messages", request("x-anthropic-billing-header: cc_version=2.1.37.a1b; cc_entrypoint=cli; cch=0f3e2;", "2026-10-04", "refactor the parser", "Read", "Bash", "Edit"))
	postPrefixJSON(t, ts.URL+"/v1/messages", request("x-anthropic-billing-header: cc_version=2.1.37.c3d; cc_entrypoint=cli; cch=91b0a;", "2026-10-05", "find all callers of Parse", "Edit", "Read", "Bash"))

	assertSharedHead(t, got, []string{"Bash", "Edit", "Read"})
	assertVolatileRelocated(t, got[0], "Today's date: 2026-10-04")
}

// fak-test:runtime slow est=1s
func TestChatCompletionsForwardedPrefixSharedAcrossParentAndSubagent(t *testing.T) {
	var got []forwardedChat
	upstream := captureForwardedChats(t, &got)
	defer upstream.Close()
	ts := newPrefixProxyGateway(t, upstream.URL)

	tool := func(name string) map[string]any {
		return map[string]any{"type": "function", "function": map[string]any{"name": name, "description": name + " tool", "parameters": map[string]any{"type": "object"}}}
	}
	request := func(date, user string, tools ...string) map[string]any {
		var defs []map[string]any
		for _, n := range tools {
			defs = append(defs, tool(n))
		}
		return map[string]any{
			"model": "test-model",
			"messages": []map[string]any{
				{"role": "system", "content": "You are OpenCode.\nCurrent date: " + date},
				{"role": "user", "content": user},
			},
			"tools":       defs,
			"tool_choice": map[string]any{"type": "function", "function": map[string]any{"name": "write"}},
		}
	}
	postPrefixJSON(t, ts.URL+"/v1/chat/completions", request("2026-10-04", "parent task", "write", "bash", "read"))
	postPrefixJSON(t, ts.URL+"/v1/chat/completions", request("2026-10-05", "child task", "read", "write", "bash"))

	assertSharedHead(t, got, []string{"bash", "read", "write"})
	assertVolatileRelocated(t, got[1], "Current date: 2026-10-05")
}

// fak-test:runtime fast est=10ms lane=default
func TestNormalizeHarnessPrefixIdentityAndNoMutation(t *testing.T) {
	msgs := []agent.Message{
		{Role: agent.RoleSystem, Content: "x-anthropic-billing-header: cc_version=1; cch=2;\nStable rules.\nToday's date: 2026-10-04"},
		{Role: agent.RoleUser, Content: "hi"},
		{Role: agent.RoleAssistant, Content: "hello"},
		{Role: agent.RoleUser, Content: "next"},
	}
	orig := append([]agent.Message(nil), msgs...)
	out, _ := normalizeHarnessPrefix(msgs, nil)
	if out[0].Content != "Stable rules." {
		t.Fatalf("system = %q, want billing header and volatile line removed", out[0].Content)
	}
	if out[1].Content != "hi\n\nToday's date: 2026-10-04" || out[3].Content != "next" {
		t.Fatalf("volatile must anchor on the FIRST user turn: %q / %q", out[1].Content, out[3].Content)
	}
	for i := range msgs {
		if msgs[i].Content != orig[i].Content || msgs[i].Role != orig[i].Role {
			t.Fatalf("input message %d mutated", i)
		}
	}

	// No user turn to carry it: volatile metadata stays put (never dropped).
	lone := []agent.Message{{Role: agent.RoleSystem, Content: "Rules.\nToday's date: 2026-10-04"}}
	if got, _ := normalizeHarnessPrefix(lone, nil); got[0].Content != lone[0].Content {
		t.Fatalf("system without a user turn rewritten: %q", got[0].Content)
	}
	// Already-canonical input passes through unchanged.
	plain := []agent.Message{{Role: agent.RoleSystem, Content: "Rules."}, {Role: agent.RoleUser, Content: "u"}}
	if got, _ := normalizeHarnessPrefix(plain, nil); got[0].Content != plain[0].Content || got[1].Content != plain[1].Content {
		t.Fatal("canonical transcript changed")
	}
}

// fak-test:runtime slow est=1s
func TestHarnessPrefixMultiHarnessOpenCode(t *testing.T) {
	t.Setenv("FAK_SLIM_TOOL_SCHEMAS", "0")
	var got []forwardedChat
	upstream := captureForwardedChats(t, &got)
	defer upstream.Close()
	ts := newPrefixProxyGateway(t, upstream.URL)

	makeReq := func(cwd, date, branch, statusLine, sesID, user string, order bool) map[string]any {
		var toolA, toolB map[string]any
		if order {
			toolA = map[string]any{
				"type": "function",
				"function": map[string]any{
					"name":        "mcp_search",
					"description": "Search repo",
					"parameters":  json.RawMessage(`{"type":"object","required":["query"],"properties":{"query":{"type":"string","maxLength":9007199254740993},"limit":{"type":"integer"}}}`),
				},
			}
			toolB = map[string]any{
				"type": "function",
				"function": map[string]any{
					"name":        "bash",
					"description": "Run shell",
					"parameters":  json.RawMessage(`{"properties":{"cmd":{"type":"string"}},"type":"object"}`),
				},
			}
		} else {
			toolB = map[string]any{
				"type": "function",
				"function": map[string]any{
					"name":        "bash",
					"description": "Run shell",
					"parameters":  json.RawMessage(`{"type":"object","properties":{"cmd":{"type":"string"}}}`),
				},
			}
			toolA = map[string]any{
				"type": "function",
				"function": map[string]any{
					"name":        "mcp_search",
					"description": "Search repo",
					"parameters":  json.RawMessage(`{"properties":{"limit":{"type":"integer"},"query":{"maxLength":9007199254740993,"type":"string"}},"required":["query"],"type":"object"}`),
				},
			}
		}
		var tools []map[string]any
		if order {
			tools = []map[string]any{toolA, toolB}
		} else {
			tools = []map[string]any{toolB, toolA}
		}
		sysPrompt := "You are OpenCode.\n" +
			"<env>\n" +
			"Working directory: " + cwd + "\n" +
			"Is directory a git repo: yes\n" +
			"Platform: linux\n" +
			"Today's date: " + date + "\n" +
			"</env>\n" +
			"<gitStatus>\n" +
			"Current branch: " + branch + "\n" +
			"Status:\n" +
			statusLine + "\n" +
			"</gitStatus>\n" +
			"Active session: " + sesID

		return map[string]any{
			"model": "test-model",
			"messages": []map[string]any{
				{"role": "system", "content": sysPrompt},
				{"role": "user", "content": user},
			},
			"tools": tools,
		}
	}

	postPrefixJSON(t, ts.URL+"/v1/chat/completions", makeReq(
		"/home/dev/repo/.worktrees/wt-alpha", "2026-11-28", "feat/alpha", "M a.go", "ses_alpha111", "fix bug A", true,
	))
	postPrefixJSON(t, ts.URL+"/v1/chat/completions", makeReq(
		"/home/dev/repo/.worktrees/wt-beta", "2026-11-29", "feat/beta", "M b.go", "ses_beta222", "fix bug B", false,
	))

	assertSharedHead(t, got, []string{"bash", "mcp_search"})

	// Stable <env> lines must remain inside the system head.
	sysHead := got[0].Messages[0].Content
	if !strings.Contains(sysHead, "<env>") || !strings.Contains(sysHead, "Platform: linux") || !strings.Contains(sysHead, "Is directory a git repo: yes") {
		t.Fatalf("system head lost stable <env> wrapper/lines: %q", sysHead)
	}
	if strings.Contains(sysHead, "<gitStatus>") || strings.Contains(sysHead, "ses_alpha111") {
		t.Fatalf("system head retained volatile gitStatus or session token: %q", sysHead)
	}
	// Parameter keys inside forwarded tools must be canonically sorted.
	if !strings.Contains(string(got[0].Tools), `"properties":{"limit":{"type":"integer"},"query":{"maxLength":`) {
		t.Fatalf("forwarded tool parameters not canonically sorted: %s", got[0].Tools)
	}
	assertVolatileRelocated(t, got[0], "Working directory: /home/dev/repo/.worktrees/wt-alpha")
	assertVolatileRelocated(t, got[0], "Today's date: 2026-11-28")
	assertVolatileRelocated(t, got[0], "<gitStatus>")
	assertVolatileRelocated(t, got[0], "Active session: ses_alpha111")
}

// fak-test:runtime slow est=1s
func TestHarnessPrefixMultiHarnessClaudeCode(t *testing.T) {
	var got []forwardedChat
	upstream := captureForwardedChats(t, &got)
	defer upstream.Close()
	ts := newPrefixProxyGateway(t, upstream.URL)

	makeReq := func(billing, date, cwd, user string, order bool) map[string]any {
		tRead := map[string]any{
			"name":         "Read",
			"description":  "Read file",
			"input_schema": json.RawMessage(`{"type":"object","properties":{"path":{"type":"string"},"offset":{"type":"integer"}}}`),
		}
		tEdit := map[string]any{
			"name":         "Edit",
			"description":  "Edit file",
			"input_schema": json.RawMessage(`{"properties":{"new":{"type":"string"},"old":{"type":"string"}},"type":"object"}`),
		}
		if !order {
			tRead["input_schema"] = json.RawMessage(`{"properties":{"offset":{"type":"integer"},"path":{"type":"string"}},"type":"object"}`)
			tEdit["input_schema"] = json.RawMessage(`{"type":"object","properties":{"old":{"type":"string"},"new":{"type":"string"}}}`)
		}
		tools := []map[string]any{tRead, tEdit}
		if !order {
			tools = []map[string]any{tEdit, tRead}
		}
		return map[string]any{
			"model":      "test-model",
			"max_tokens": 64,
			"system": []map[string]any{
				{"type": "text", "text": billing},
				{"type": "text", "text": "You are Claude Code.\nToday's date: " + date + "\nWorking directory: " + cwd},
			},
			"messages": []map[string]any{{"role": "user", "content": user}},
			"tools":    tools,
		}
	}

	postPrefixJSON(t, ts.URL+"/v1/messages", makeReq(
		"x-anthropic-billing-header: cc_version=2.1.40.aaa; cch=1111;", "2026-11-28", "/tmp/cc-run-1", "task 1", true,
	))
	postPrefixJSON(t, ts.URL+"/v1/messages", makeReq(
		"x-anthropic-billing-header: cc_version=2.1.40.bbb; cch=2222;", "2026-11-29", "/tmp/cc-run-2", "task 2", false,
	))

	assertSharedHead(t, got, []string{"Edit", "Read"})
	assertVolatileRelocated(t, got[0], "Working directory: /tmp/cc-run-1")
	assertVolatileRelocated(t, got[1], "Today's date: 2026-11-29")
}

// fak-test:runtime fast est=10ms lane=default
func TestHarnessPrefixMultiHarnessCodexResponses(t *testing.T) {
	tools1 := []responsesTool{
		{Type: "function", Name: "shell", Parameters: json.RawMessage(`{"type":"object","properties":{"cmd":{"type":"string"}}}`)},
		{Type: "function", Name: "apply_patch", Parameters: json.RawMessage(`{"type":"object","properties":{"patch":{"type":"string"}}}`)},
	}
	tools2 := []responsesTool{tools1[1], tools1[0]}

	base := "You are Codex, a coding agent.\nFollow repository rules strictly."
	inst1 := base + "\n- Working directory: /var/folders/xx/abc/T/codex-1\n- Current date: 2026-11-28\n- Session ID: 550e8400-e29b-41d4-a716-446655440000"
	inst2 := base + "\n- Working directory: /var/folders/yy/def/T/codex-2\n- Current date: 2026-11-29\n- Session ID: 660e8400-e29b-41d4-a716-446655440001"

	msgs1 := []agent.Message{{Role: agent.RoleUser, Content: "run tests"}}
	msgs2 := []agent.Message{{Role: agent.RoleUser, Content: "check diff"}}

	clean1, sorted1, outMsgs1, _ := CanonicalizeResponsesPrefix(inst1, tools1, msgs1)
	clean2, sorted2, outMsgs2, _ := CanonicalizeResponsesPrefix(inst2, tools2, msgs2)

	if !bytes.Equal(RenderInvariantPrefix(clean1, sorted1), RenderInvariantPrefix(clean2, sorted2)) {
		t.Fatalf("Codex /v1/responses invariant prefix mismatch:\n1=%q\n2=%q", clean1, clean2)
	}
	if !strings.Contains(outMsgs1[len(outMsgs1)-1].Content, "550e8400-e29b-41d4-a716-446655440000") {
		t.Fatalf("Codex volatile UUID lost: %q", outMsgs1[len(outMsgs1)-1].Content)
	}
	if !strings.Contains(outMsgs2[len(outMsgs2)-1].Content, "/var/folders/yy/def/T/codex-2") {
		t.Fatalf("Codex volatile /var/folders path lost: %q", outMsgs2[len(outMsgs2)-1].Content)
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestHarnessPrefixMultiHarnessPiCursorBulleted(t *testing.T) {
	makeTranscript := func(bullet, uuid, wt, date string, order bool) ([]agent.Message, []agent.ToolDef) {
		sys := "You are Pi.\n" +
			bullet + "Workspace root: /repo/.worktrees/" + wt + "\n" +
			bullet + "Conversation ID: " + uuid + "\n" +
			bullet + "Git branch: feat/" + wt + "\n" +
			bullet + "Timestamp: " + date + "\n" +
			"Always write clean code."
		msgs := []agent.Message{
			{Role: "developer", Content: sys},
			{Role: agent.RoleUser, Content: "inspect main.go"},
		}
		t1 := agent.ToolDef{
			Type: "function",
			Function: agent.ToolDefFunction{
				Name:       "grep",
				Parameters: json.RawMessage(`{"type":"object","properties":{"pattern":{"type":"string"},"path":{"type":"string"}}}`),
			},
		}
		t2 := agent.ToolDef{
			Type: "function",
			Function: agent.ToolDefFunction{
				Name:       "read",
				Parameters: json.RawMessage(`{"properties":{"file":{"type":"string"}},"type":"object"}`),
			},
		}
		if !order {
			t1.Function.Parameters = json.RawMessage(`{"properties":{"path":{"type":"string"},"pattern":{"type":"string"}},"type":"object"}`)
			t2.Function.Parameters = json.RawMessage(`{"type":"object","properties":{"file":{"type":"string"}}}`)
			return msgs, []agent.ToolDef{t2, t1}
		}
		return msgs, []agent.ToolDef{t1, t2}
	}

	m1, t1 := makeTranscript("- ", "123e4567-e89b-12d3-a456-426614174000", "wt-1", "2026-11-28T10:00:00Z", true)
	m2, t2 := makeTranscript("* ", "987fcdeb-51a2-43d7-9012-345678901234", "wt-2", "2026-11-29T11:00:00Z", false)

	outM1, outT1 := normalizeHarnessPrefix(m1, t1)
	outM2, outT2 := normalizeHarnessPrefix(m2, t2)

	if outM1[0].Content != outM2[0].Content {
		t.Fatalf("Pi/Cursor developer heads differ:\n1=%q\n2=%q", outM1[0].Content, outM2[0].Content)
	}
	if outM1[0].Content != "You are Pi.\nAlways write clean code." {
		t.Fatalf("unexpected cleaned developer head: %q", outM1[0].Content)
	}
	for i := range outT1 {
		if outT1[i].Function.Name != outT2[i].Function.Name ||
			string(outT1[i].Function.Parameters) != string(outT2[i].Function.Parameters) {
			t.Fatalf("canonicalized tool[%d] mismatch:\n1=%s (%s)\n2=%s (%s)",
				i, outT1[i].Function.Name, outT1[i].Function.Parameters,
				outT2[i].Function.Name, outT2[i].Function.Parameters)
		}
	}
	if !strings.Contains(outM1[1].Content, "123e4567-e89b-12d3-a456-426614174000") ||
		!strings.Contains(outM1[1].Content, "/repo/.worktrees/wt-1") {
		t.Fatalf("volatile metadata missing on first user turn: %q", outM1[1].Content)
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestVolatileExtractionSafetyInvariants(t *testing.T) {
	// 1. Fenced code blocks must NOT have example timestamps/paths/tokens stripped.
	fencedPrompt := "Standing instructions.\n" +
		"```log\n" +
		"2026-11-28T12:00:00Z INFO Working directory: /tmp/example-should-stay\n" +
		"Session ID: ses_example123\n" +
		"UUID: 550e8400-e29b-41d4-a716-446655440000\n" +
		"```\n" +
		"Today's date: 2026-11-28\n" +
		"Follow the format above."

	cleaned, extracted := ExtractVolatileMetadata(fencedPrompt)
	if len(extracted) != 1 || extracted[0] != "Today's date: 2026-11-28" {
		t.Fatalf("expected only outside-fence date extracted, got %v", extracted)
	}
	if !strings.Contains(cleaned, "/tmp/example-should-stay") || !strings.Contains(cleaned, "ses_example123") {
		t.Fatalf("fenced code block was corrupted: %q", cleaned)
	}

	// 2. Empty <env></env> shell is dropped when all inner lines are volatile.
	allVolatileEnv := "Rules.\n<env>\nWorking directory: /tmp/work\nToday's date: 2026-11-28\n</env>\nEnd."
	cleanedEnv, extractedEnv := ExtractVolatileMetadata(allVolatileEnv)
	if strings.Contains(cleanedEnv, "<env>") || strings.Contains(cleanedEnv, "</env>") {
		t.Fatalf("empty <env> shell was not dropped: %q", cleanedEnv)
	}
	if len(extractedEnv) != 2 {
		t.Fatalf("expected 2 extracted lines from <env>, got %v", extractedEnv)
	}

	// 3. canonicalizeJSONRaw: nil/empty preserved, non-JSON fallback, large ints preserved.
	if got := canonicalizeJSONRaw(nil); got != nil {
		t.Fatalf("nil raw changed to %q", got)
	}
	if got := canonicalizeJSONRaw(json.RawMessage("")); len(got) != 0 {
		t.Fatalf("empty raw changed to %q", got)
	}
	nonJSON := json.RawMessage("{not valid json")
	if got := canonicalizeJSONRaw(nonJSON); string(got) != string(nonJSON) {
		t.Fatalf("non-JSON did not fall back gracefully: %q", got)
	}
	bigInt := json.RawMessage(`{"z":9007199254740993,"a":1}`)
	if got := canonicalizeJSONRaw(bigInt); string(got) != `{"a":1,"z":9007199254740993}` {
		t.Fatalf("canonicalizeJSONRaw = %s, want {\"a\":1,\"z\":9007199254740993}", got)
	}
}
