package gateway

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

// The tool-call ID invariant across every wire (docs/notes/TOOL-CALL-ID-INVARIANT.md):
// each emitted tool-call id is unique against the request transcript and within the
// response. Each case replays one reused-id upstream on each wire for two turns; turn
// two's request carries turn one's emitted id and its tool result.

type toolCallIDUpstream int

const (
	upstreamCallText0 toolCallIDUpstream = iota
	upstreamReusedToolUse
	upstreamInklingText
)

const reusedToolUseID = "toolu_0123456789abcdef01234567"

// toolCallIDPrior is the turn-one call and result the turn-two request replays.
type toolCallIDPrior struct {
	callID, args, result string
}

type toolCallIDWire struct {
	name   string
	path   string
	stream bool
	// hasIDs is false for a wire that emits no call ids.
	hasIDs bool
	build  func(prior *toolCallIDPrior, stream bool) []byte
	ids    func(t *testing.T, body io.Reader, stream bool) []string
}

func toolCallIDJSON(v any) []byte {
	raw, _ := json.Marshal(v)
	return raw
}

func toolCallIDPlanner(kind toolCallIDUpstream, turns *int) *scriptedPlannerFunc {
	return &scriptedPlannerFunc{
		completeFn: func(ctx context.Context, messages []agent.Message, tools []agent.ToolDef, opts ...agent.SampleOpt) (*agent.Completion, error) {
			*turns++
			args := fmt.Sprintf(`{"path":"file-%d.go"}`, *turns)
			switch kind {
			case upstreamCallText0:
				return toolCallIDCall("call_text_0", args), nil
			case upstreamReusedToolUse:
				return toolCallIDCall(reusedToolUseID, args), nil
			}
			// Inkling-2 text markup with no structured calls: the planner lifts it the
			// same way the served planner does, so the minted call_text_ ids flow through.
			content := fmt.Sprintf(`<|message_model|>read_file<|content_invoke_tool_json|>{"name":"read_file","args":%s}<|end_message|>`, args)
			msg := agent.LiftTextToolCalls(agent.Message{Role: agent.RoleAssistant, Content: content}, agent.NewOfferedTools(tools))
			return &agent.Completion{Message: msg, FinishReason: "tool_calls"}, nil
		},
	}
}

func toolCallIDCall(id, args string) *agent.Completion {
	return &agent.Completion{
		Message: agent.Message{Role: agent.RoleAssistant, ToolCalls: []agent.ToolCall{{
			ID: id, Type: "function", Function: agent.Func{Name: "read_file", Arguments: args},
		}}},
		FinishReason: "tool_calls",
	}
}

// toolCallIDSSE returns the JSON object of every SSE data line in body.
func toolCallIDSSE(t *testing.T, body io.Reader) []map[string]any {
	t.Helper()
	var out []map[string]any
	sc := bufio.NewScanner(body)
	for sc.Scan() {
		data, ok := strings.CutPrefix(sc.Text(), "data: ")
		if !ok {
			continue
		}
		var obj map[string]any
		if json.Unmarshal([]byte(data), &obj) == nil {
			out = append(out, obj)
		}
	}
	if err := sc.Err(); err != nil {
		t.Fatalf("scan SSE: %v", err)
	}
	return out
}

func toolCallIDChatBody(prior *toolCallIDPrior, stream bool) []byte {
	msgs := []map[string]any{{"role": "user", "content": "Read a file"}}
	if prior != nil {
		msgs = append(msgs,
			map[string]any{"role": "assistant", "content": nil, "tool_calls": []map[string]any{{
				"id": prior.callID, "type": "function",
				"function": map[string]any{"name": "read_file", "arguments": prior.args},
			}}},
			map[string]any{"role": "tool", "tool_call_id": prior.callID, "content": prior.result})
	}
	return toolCallIDJSON(map[string]any{"model": "qwen2.5-coder", "stream": stream, "messages": msgs, "tools": toolCallIDTools()})
}

func toolCallIDTools() []map[string]any {
	return []map[string]any{{"type": "function", "function": map[string]any{"name": "read_file", "parameters": map[string]any{"type": "object"}}}}
}

func toolCallIDChatIDs(t *testing.T, body io.Reader, stream bool) []string {
	t.Helper()
	if !stream {
		var out struct {
			Choices []struct {
				Message struct {
					ToolCalls []struct {
						ID string `json:"id"`
					} `json:"tool_calls"`
				} `json:"message"`
			} `json:"choices"`
		}
		if err := json.NewDecoder(body).Decode(&out); err != nil {
			t.Fatalf("decode chat completion: %v", err)
		}
		var ids []string
		for _, c := range out.Choices {
			for _, tc := range c.Message.ToolCalls {
				ids = append(ids, tc.ID)
			}
		}
		return ids
	}
	// Streamed: the first non-empty id per tool-call index is the call's id.
	byIndex := map[int]string{}
	var order []int
	for _, ev := range toolCallIDSSE(t, body) {
		choices, _ := ev["choices"].([]any)
		for _, c := range choices {
			delta, _ := c.(map[string]any)["delta"].(map[string]any)
			calls, _ := delta["tool_calls"].([]any)
			for _, raw := range calls {
				tc, _ := raw.(map[string]any)
				idx, _ := tc["index"].(float64)
				id, _ := tc["id"].(string)
				if _, seen := byIndex[int(idx)]; !seen && id != "" {
					byIndex[int(idx)] = id
					order = append(order, int(idx))
				}
			}
		}
	}
	var ids []string
	for _, i := range order {
		ids = append(ids, byIndex[i])
	}
	return ids
}

func toolCallIDResponsesBody(prior *toolCallIDPrior, stream bool) []byte {
	input := []map[string]any{{"type": "message", "role": "user", "content": "Read a file"}}
	if prior != nil {
		input = append(input,
			map[string]any{"type": "function_call", "call_id": prior.callID, "name": "read_file", "arguments": prior.args},
			map[string]any{"type": "function_call_output", "call_id": prior.callID, "output": prior.result})
	}
	return toolCallIDJSON(map[string]any{"model": "qwen2.5-coder", "stream": stream, "input": input,
		"tools": []map[string]any{{"type": "function", "name": "read_file", "parameters": map[string]any{"type": "object"}}}})
}

func toolCallIDResponsesIDs(t *testing.T, body io.Reader, stream bool) []string {
	t.Helper()
	var ids []string
	if stream {
		for _, ev := range toolCallIDSSE(t, body) {
			if ev["type"] != "response.output_item.added" {
				continue
			}
			item, _ := ev["item"].(map[string]any)
			if item["type"] == "function_call" {
				id, _ := item["call_id"].(string)
				ids = append(ids, id)
			}
		}
		return ids
	}
	var out struct {
		Output []struct {
			Type   string `json:"type"`
			CallID string `json:"call_id"`
		} `json:"output"`
	}
	if err := json.NewDecoder(body).Decode(&out); err != nil {
		t.Fatalf("decode responses output: %v", err)
	}
	for _, item := range out.Output {
		if item.Type == "function_call" {
			ids = append(ids, item.CallID)
		}
	}
	return ids
}

func toolCallIDAnthropicBody(prior *toolCallIDPrior, stream bool) []byte {
	msgs := []map[string]any{{"role": "user", "content": "Read a file"}}
	if prior != nil {
		msgs = append(msgs,
			map[string]any{"role": "assistant", "content": []map[string]any{{
				"type": "tool_use", "id": prior.callID, "name": "read_file", "input": json.RawMessage(prior.args),
			}}},
			map[string]any{"role": "user", "content": []map[string]any{{
				"type": "tool_result", "tool_use_id": prior.callID, "content": prior.result,
			}}})
	}
	return toolCallIDJSON(map[string]any{"model": "qwen2.5-coder", "max_tokens": 512, "stream": stream, "messages": msgs,
		"tools": []map[string]any{{"name": "read_file", "input_schema": map[string]any{"type": "object"}}}})
}

func toolCallIDAnthropicIDs(t *testing.T, body io.Reader, stream bool) []string {
	t.Helper()
	if stream {
		return sseToolUseIDs(t, body)
	}
	var msg anthropicMessageResponse
	if err := json.NewDecoder(body).Decode(&msg); err != nil {
		t.Fatalf("decode messages response: %v", err)
	}
	var ids []string
	for _, b := range msg.Content {
		if b.Type == "tool_use" {
			ids = append(ids, b.ID)
		}
	}
	return ids
}

// toolCallIDGeminiBody echoes the call id on functionCall and functionResponse, as a
// Gemini client does once the model has supplied one.
func toolCallIDGeminiBody(prior *toolCallIDPrior, _ bool) []byte {
	contents := []map[string]any{{"role": "user", "parts": []map[string]any{{"text": "Read a file"}}}}
	if prior != nil {
		contents = append(contents,
			map[string]any{"role": "model", "parts": []map[string]any{{"functionCall": map[string]any{"id": prior.callID, "name": "read_file", "args": json.RawMessage(prior.args)}}}},
			map[string]any{"role": "user", "parts": []map[string]any{{"functionResponse": map[string]any{"id": prior.callID, "name": "read_file", "response": map[string]any{"output": prior.result}}}}})
	}
	return toolCallIDJSON(map[string]any{"contents": contents,
		"tools": []map[string]any{{"functionDeclarations": []map[string]any{{"name": "read_file", "parameters": map[string]any{"type": "object"}}}}}})
}

func toolCallIDGeminiIDs(t *testing.T, body io.Reader, _ bool) []string {
	t.Helper()
	var out struct {
		Candidates []struct {
			Content struct {
				Parts []struct {
					FunctionCall *struct {
						ID string `json:"id"`
					} `json:"functionCall"`
				} `json:"parts"`
			} `json:"content"`
		} `json:"candidates"`
	}
	if err := json.NewDecoder(body).Decode(&out); err != nil {
		t.Fatalf("decode gemini response: %v", err)
	}
	var ids []string
	for _, c := range out.Candidates {
		for _, p := range c.Content.Parts {
			if p.FunctionCall != nil && p.FunctionCall.ID != "" {
				ids = append(ids, p.FunctionCall.ID)
			}
		}
	}
	return ids
}

func toolCallIDWires() []toolCallIDWire {
	const gemini = "/v1beta/models/gemini-test:generateContent"
	return []toolCallIDWire{
		{name: "chat_buffered", path: "/v1/chat/completions", build: toolCallIDChatBody, ids: toolCallIDChatIDs, hasIDs: true},
		{name: "chat_stream", path: "/v1/chat/completions", stream: true, build: toolCallIDChatBody, ids: toolCallIDChatIDs, hasIDs: true},
		{name: "responses_buffered", path: "/v1/responses", build: toolCallIDResponsesBody, ids: toolCallIDResponsesIDs, hasIDs: true},
		{name: "responses_stream", path: "/v1/responses", stream: true, build: toolCallIDResponsesBody, ids: toolCallIDResponsesIDs, hasIDs: true},
		{name: "anthropic_buffered", path: "/v1/messages", build: toolCallIDAnthropicBody, ids: toolCallIDAnthropicIDs, hasIDs: true},
		{name: "anthropic_stream", path: "/v1/messages", stream: true, build: toolCallIDAnthropicBody, ids: toolCallIDAnthropicIDs, hasIDs: true},
		{name: "gemini", path: gemini, build: toolCallIDGeminiBody, ids: toolCallIDGeminiIDs, hasIDs: true},
	}
}

// toolCallIDTurn posts one request on wire w and returns the emitted call ids.
func toolCallIDTurn(t *testing.T, base string, w toolCallIDWire, prior *toolCallIDPrior) []string {
	t.Helper()
	resp, err := http.Post(base+w.path, "application/json", bytes.NewReader(w.build(prior, w.stream)))
	if err != nil {
		t.Fatalf("POST %s: %v", w.path, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("POST %s: status %d", w.path, resp.StatusCode)
	}
	return w.ids(t, resp.Body, w.stream)
}

func TestToolCallIDInvariantAcrossWires(t *testing.T) {
	cases := []struct {
		name     string
		upstream toolCallIDUpstream
	}{
		{"upstream_call_text_0", upstreamCallText0},
		{"upstream_reused_toolu", upstreamReusedToolUse},
		{"upstream_inkling_text_lift", upstreamInklingText},
	}
	for _, c := range cases {
		for _, w := range toolCallIDWires() {
			t.Run(c.name+"/"+w.name, func(t *testing.T) {
				srv := newQwenTestServer(t)
				turns := 0
				srv.planner = toolCallIDPlanner(c.upstream, &turns)
				ts := httptest.NewServer(srv.Handler())
				defer ts.Close()

				first := toolCallIDTurn(t, ts.URL, w, nil)
				if w.hasIDs && (len(first) != 1 || first[0] == "") {
					t.Fatalf("turn 1 emitted ids %q, want one non-empty id", first)
				}
				prior := &toolCallIDPrior{args: `{"path":"file-1.go"}`, result: "package a"}
				if len(first) > 0 {
					prior.callID = first[0]
				}
				second := toolCallIDTurn(t, ts.URL, w, prior)
				if w.hasIDs && (len(second) != 1 || second[0] == "") {
					t.Fatalf("turn 2 emitted ids %q, want one non-empty id", second)
				}
				if len(first) > 0 && len(second) > 0 && first[0] == second[0] {
					t.Fatalf("turn 2 reused call id %q from turn 1 (transcript names it)", first[0])
				}
			})
		}
	}
}

// TestFrontDoorRemintsReusedToolUseIDFromTranscript pins the Anthropic front door's
// transcript check. The passthrough and planner stream arms render through
// frontDoorToolCalls directly, so a reused toolu_ id must be re-minted there too.
func TestFrontDoorRemintsReusedToolUseIDFromTranscript(t *testing.T) {
	transcript := []agent.Message{{Role: agent.RoleAssistant, ToolCalls: []agent.ToolCall{{
		ID: reusedToolUseID, Type: "function", Function: agent.Func{Name: "read_file", Arguments: "{}"},
	}}}}
	calls := []agent.ToolCall{{ID: reusedToolUseID, Type: "function", Function: agent.Func{Name: "read_file", Arguments: "{}"}}}
	out, reminted := frontDoorToolCalls(calls, transcript)
	if reminted != 1 || out[0].ID == reusedToolUseID || !strings.HasPrefix(out[0].ID, "toolu_") {
		t.Fatalf("reused toolu_ id reached the wire: out=%+v reminted=%d", out, reminted)
	}
}
