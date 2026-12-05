package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

type capturingYieldPlanner struct {
	called   bool
	comp     *agent.Completion
	messages []agent.Message
}

func (p *capturingYieldPlanner) Complete(ctx context.Context, m []agent.Message, t []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	p.called = true
	p.messages = append([]agent.Message(nil), m...)
	if p.comp != nil {
		return p.comp, nil
	}
	return &agent.Completion{
		FinishReason: "stop",
		Message: agent.Message{
			Role:    agent.RoleAssistant,
			Content: "normal planner output",
		},
	}, nil
}

func (p *capturingYieldPlanner) Model() string {
	return "test-model"
}

func TestResponsesSubturnYieldExceedsThresholds(t *testing.T) {
	t.Setenv("FAK_RESPONSES_SUBTURN_YIELD", "true")
	t.Setenv("FAK_RESPONSES_MAX_SUBTURN_TOKENS", "1000")
	t.Setenv("FAK_RESPONSES_MAX_SUBTURN_TOOL_CALLS", "5")

	srv := newTestServer(t)
	planner := &capturingYieldPlanner{}
	srv.planner = planner

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	inputItems := []any{
		map[string]any{"type": "message", "role": "user", "content": "run long subturn tasks"},
	}
	for i := 0; i < 6; i++ {
		inputItems = append(inputItems,
			map[string]any{
				"type":    "function_call",
				"call_id": "call_" + itoa(uint64(i)),
				"name":    "tool_action",
			},
			map[string]any{
				"type":    "function_call_output",
				"call_id": "call_" + itoa(uint64(i)),
				"output":  "tool result data: " + strings.Repeat("A", 800),
			},
		)
	}

	body := map[string]any{
		"model": "test-model",
		"input": inputItems,
	}

	reqBytes, err := json.Marshal(body)
	if err != nil {
		t.Fatalf("marshal body: %v", err)
	}

	httpResp, err := http.Post(ts.URL+"/v1/responses", "application/json", bytes.NewReader(reqBytes))
	if err != nil {
		t.Fatalf("POST /v1/responses: %v", err)
	}
	defer httpResp.Body.Close()

	if httpResp.StatusCode != http.StatusOK {
		respBody, _ := io.ReadAll(httpResp.Body)
		t.Fatalf("expected 200 OK, got %d: %s", httpResp.StatusCode, string(respBody))
	}

	if got := httpResp.Header.Get(SubturnYieldHeader); got != "true" {
		t.Fatalf("expected header %s: true, got %q", SubturnYieldHeader, got)
	}

	var resp responsesResponse
	if err := json.NewDecoder(httpResp.Body).Decode(&resp); err != nil {
		t.Fatalf("decode response JSON: %v", err)
	}

	if resp.Status != "incomplete" {
		t.Fatalf("expected resp.Status == incomplete, got %q", resp.Status)
	}
	if resp.FinishReason != "yield" {
		t.Fatalf("expected resp.FinishReason yield, got %q", resp.FinishReason)
	}
	if resp.IncompleteDetails == nil || resp.IncompleteDetails.Reason != responsesSubturnYieldIncompleteReason {
		t.Fatalf("expected incomplete_details.reason == %q, got %+v", responsesSubturnYieldIncompleteReason, resp.IncompleteDetails)
	}
	if !strings.Contains(resp.OutputText, SubturnYieldMessage) {
		t.Fatalf("expected OutputText to contain %q, got %q", SubturnYieldMessage, resp.OutputText)
	}

	if planner.called {
		t.Fatal("expected upstream planner NOT to be called when yield valve activates")
	}
}

func TestResponsesSubturnYieldBelowThresholds(t *testing.T) {
	t.Setenv("FAK_RESPONSES_SUBTURN_YIELD", "true")
	t.Setenv("FAK_RESPONSES_MAX_SUBTURN_TOKENS", "10000")
	t.Setenv("FAK_RESPONSES_MAX_SUBTURN_TOOL_CALLS", "10")

	srv := newTestServer(t)
	planner := &capturingYieldPlanner{
		comp: &agent.Completion{
			FinishReason: "stop",
			Message: agent.Message{
				Role:    agent.RoleAssistant,
				Content: "normal completion below threshold",
			},
		},
	}
	srv.planner = planner

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	inputItems := []any{
		map[string]any{"type": "message", "role": "user", "content": "quick task"},
		map[string]any{
			"type":    "function_call",
			"call_id": "call_0",
			"name":    "tool_action",
		},
		map[string]any{
			"type":    "function_call_output",
			"call_id": "call_0",
			"output":  "short output",
		},
	}

	body := map[string]any{
		"model": "test-model",
		"input": inputItems,
	}

	reqBytes, err := json.Marshal(body)
	if err != nil {
		t.Fatalf("marshal body: %v", err)
	}

	httpResp, err := http.Post(ts.URL+"/v1/responses", "application/json", bytes.NewReader(reqBytes))
	if err != nil {
		t.Fatalf("POST /v1/responses: %v", err)
	}
	defer httpResp.Body.Close()

	if httpResp.StatusCode != http.StatusOK {
		respBody, _ := io.ReadAll(httpResp.Body)
		t.Fatalf("expected 200 OK, got %d: %s", httpResp.StatusCode, string(respBody))
	}

	if got := httpResp.Header.Get(SubturnYieldHeader); got != "" {
		t.Fatalf("expected header %s to be empty, got %q", SubturnYieldHeader, got)
	}

	var resp responsesResponse
	if err := json.NewDecoder(httpResp.Body).Decode(&resp); err != nil {
		t.Fatalf("decode response JSON: %v", err)
	}

	if !strings.Contains(resp.OutputText, "normal completion below threshold") {
		t.Fatalf("expected normal output, got %q", resp.OutputText)
	}
	if !planner.called {
		t.Fatal("expected upstream planner to be called for below-threshold request")
	}
}

func TestResponsesSubturnYieldStreaming(t *testing.T) {
	t.Setenv("FAK_RESPONSES_SUBTURN_YIELD", "true")
	t.Setenv("FAK_RESPONSES_MAX_SUBTURN_TOKENS", "500")
	t.Setenv("FAK_RESPONSES_MAX_SUBTURN_TOOL_CALLS", "3")

	srv := newTestServer(t)
	planner := &capturingYieldPlanner{}
	srv.planner = planner

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	inputItems := []any{
		map[string]any{"type": "message", "role": "user", "content": "stream tasks"},
	}
	for i := 0; i < 4; i++ {
		inputItems = append(inputItems,
			map[string]any{
				"type":    "function_call",
				"call_id": "call_" + itoa(uint64(i)),
				"name":    "tool_action",
			},
			map[string]any{
				"type":    "function_call_output",
				"call_id": "call_" + itoa(uint64(i)),
				"output":  "stream output " + strings.Repeat("B", 600),
			},
		)
	}

	body := map[string]any{
		"model":  "test-model",
		"stream": true,
		"input":  inputItems,
	}

	reqBytes, err := json.Marshal(body)
	if err != nil {
		t.Fatalf("marshal body: %v", err)
	}

	httpResp, err := http.Post(ts.URL+"/v1/responses", "application/json", bytes.NewReader(reqBytes))
	if err != nil {
		t.Fatalf("POST /v1/responses: %v", err)
	}
	defer httpResp.Body.Close()

	if httpResp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 OK, got %d", httpResp.StatusCode)
	}

	if got := httpResp.Header.Get(SubturnYieldHeader); got != "true" {
		t.Fatalf("expected header %s: true, got %q", SubturnYieldHeader, got)
	}

	streamBytes, err := io.ReadAll(httpResp.Body)
	if err != nil {
		t.Fatalf("read stream body: %v", err)
	}

	streamStr := string(streamBytes)
	if !strings.Contains(streamStr, SubturnYieldMessage) {
		t.Fatalf("expected stream to contain yield message, got: %s", streamStr)
	}
	if planner.called {
		t.Fatal("expected planner not called on stream yield")
	}
}

func TestSubturnYieldDefaults(t *testing.T) {
	t.Setenv("FAK_RESPONSES_SUBTURN_YIELD", "true")
	if DefaultMaxSubturnTokens != 160000 {
		t.Fatalf("expected DefaultMaxSubturnTokens == 160000, got %d", DefaultMaxSubturnTokens)
	}
	if DefaultMaxSubturnToolCalls != 30 {
		t.Fatalf("expected DefaultMaxSubturnToolCalls == 30, got %d", DefaultMaxSubturnToolCalls)
	}

	tokens, calls := resolveSubturnYieldThresholds()
	if tokens != 160000 || calls != 30 {
		t.Fatalf("expected default thresholds (160000, 30), got (%d, %d)", tokens, calls)
	}

	t.Setenv("FAK_RESPONSES_MAX_SUBTURN_TOKENS", "80000")
	t.Setenv("FAK_RESPONSES_MAX_SUBTURN_TOOL_CALLS", "15")
	tokens, calls = resolveSubturnYieldThresholds()
	if tokens != 80000 || calls != 15 {
		t.Fatalf("expected overridden thresholds (80000, 15), got (%d, %d)", tokens, calls)
	}
}

func TestCountSubturnToolCalls(t *testing.T) {
	t.Setenv("FAK_RESPONSES_SUBTURN_YIELD", "true")
	msgs := []agent.Message{
		{Role: agent.RoleUser, Content: "hi"},
		{
			Role: agent.RoleAssistant,
			ToolCalls: []agent.ToolCall{
				{ID: "c1", Function: agent.Func{Name: "fn1"}},
				{ID: "c2", Function: agent.Func{Name: "fn2"}},
			},
		},
		{Role: agent.RoleTool, ToolCallID: "c1", Content: "res1"},
		{Role: agent.RoleTool, ToolCallID: "c2", Content: "res2"},
	}
	count := countSubturnToolCalls(msgs)
	if count != 2 {
		t.Fatalf("expected tool call count 2, got %d", count)
	}
}

func TestSubturnLoopRunawayDetection(t *testing.T) {
	t.Setenv("FAK_RESPONSES_SUBTURN_YIELD", "true")
	var runawayMsgs []agent.Message
	for i := 0; i < 5; i++ {
		runawayMsgs = append(runawayMsgs, agent.Message{
			Role: agent.RoleAssistant,
			ToolCalls: []agent.ToolCall{
				{
					ID: "call_" + itoa(uint64(i)),
					Function: agent.Func{
						Name:      "infinite_loop_tool",
						Arguments: `{"retry":true}`,
					},
				},
			},
		})
	}
	if !detectSubturnRepetitionRunaway(runawayMsgs, 5, 30) {
		t.Fatal("expected runaway loop to be detected for 5 identical consecutive tool calls")
	}

	var normalMsgs []agent.Message
	for i := 0; i < 4; i++ {
		normalMsgs = append(normalMsgs, agent.Message{
			Role: agent.RoleAssistant,
			ToolCalls: []agent.ToolCall{
				{
					ID: "call_" + itoa(uint64(i)),
					Function: agent.Func{
						Name:      "tool_" + itoa(uint64(i)),
						Arguments: `{}`,
					},
				},
			},
		})
	}
	if detectSubturnRepetitionRunaway(normalMsgs, 4, 30) {
		t.Fatal("expected non-repeating calls not to trigger runaway")
	}

	if !detectSubturnRepetitionRunaway(normalMsgs, 60, 30) {
		t.Fatal("expected tool calls >= 2*maxToolCalls to trigger runaway")
	}
}

func TestShouldYieldSubturnMatrix(t *testing.T) {
	t.Setenv("FAK_RESPONSES_SUBTURN_YIELD", "true")
	t.Setenv("FAK_RESPONSES_MAX_SUBTURN_TOKENS", "1000")
	t.Setenv("FAK_RESPONSES_MAX_SUBTURN_TOOL_CALLS", "5")

	highTokLowCalls := []agent.Message{
		{Role: agent.RoleUser, Content: strings.Repeat("X", 8000)}, // ~2000 tokens
		{
			Role: agent.RoleAssistant,
			ToolCalls: []agent.ToolCall{
				{ID: "c1", Function: agent.Func{Name: "fn1", Arguments: "{}"}},
			},
		},
		{Role: agent.RoleTool, ToolCallID: "c1", Content: "ok"},
	}
	yield, tok, calls := shouldYieldResponsesSubturn(highTokLowCalls, nil, nil)
	if yield {
		t.Fatalf("expected yield=false when tool calls (1) < threshold (5), got tokens=%d calls=%d", tok, calls)
	}

	var lowTokHighCalls []agent.Message
	for i := 0; i < 6; i++ {
		lowTokHighCalls = append(lowTokHighCalls,
			agent.Message{
				Role: agent.RoleAssistant,
				ToolCalls: []agent.ToolCall{
					{ID: "c" + itoa(uint64(i)), Function: agent.Func{Name: "fn" + itoa(uint64(i))}},
				},
			},
			agent.Message{
				Role:       agent.RoleTool,
				ToolCallID: "c" + itoa(uint64(i)),
				Content:    "ok",
			},
		)
	}
	yield, tok, calls = shouldYieldResponsesSubturn(lowTokHighCalls, nil, nil)
	if yield {
		t.Fatalf("expected yield=false when tokens (%d) < threshold (1000), got calls=%d", tok, calls)
	}

	var highTokHighCalls []agent.Message
	for i := 0; i < 6; i++ {
		highTokHighCalls = append(highTokHighCalls,
			agent.Message{
				Role: agent.RoleAssistant,
				ToolCalls: []agent.ToolCall{
					{ID: "c" + itoa(uint64(i)), Function: agent.Func{Name: "fn" + itoa(uint64(i))}},
				},
			},
			agent.Message{
				Role:       agent.RoleTool,
				ToolCallID: "c" + itoa(uint64(i)),
				Content:    strings.Repeat("Y", 800), // ~200 tokens each => >1200 tokens
			},
		)
	}
	yield, tok, calls = shouldYieldResponsesSubturn(highTokHighCalls, nil, nil)
	if !yield {
		t.Fatalf("expected yield=true when both tokens (%d) >= 1000 and calls (%d) >= 5", tok, calls)
	}
}

func TestEstimateSubturnTokens(t *testing.T) {
	t.Setenv("FAK_RESPONSES_SUBTURN_YIELD", "true")
	msgs := []agent.Message{
		{Role: agent.RoleUser, Content: strings.Repeat("A", 400)}, // 400 chars ~ 101 tokens
	}
	tokens := estimateSubturnTokens(msgs, nil, nil)
	if tokens < 100 || tokens > 110 {
		t.Fatalf("expected ~101 tokens for 400 chars, got %d", tokens)
	}
}

func TestCountSubturnToolCallsScopedToActiveTurn(t *testing.T) {
	t.Setenv("FAK_RESPONSES_SUBTURN_YIELD", "true")
	msgsTurnJustStarted := []agent.Message{
		{Role: agent.RoleUser, Content: "turn 1 start"},
	}
	for i := 0; i < 5; i++ {
		msgsTurnJustStarted = append(msgsTurnJustStarted,
			agent.Message{
				Role: agent.RoleAssistant,
				ToolCalls: []agent.ToolCall{
					{ID: "c" + itoa(uint64(i)), Function: agent.Func{Name: "fn"}},
				},
			},
			agent.Message{
				Role:       agent.RoleTool,
				ToolCallID: "c" + itoa(uint64(i)),
				Content:    "res",
			},
		)
	}
	msgsTurnJustStarted = append(msgsTurnJustStarted,
		agent.Message{Role: agent.RoleAssistant, Content: "turn 1 concluded"},
		agent.Message{Role: agent.RoleUser, Content: "turn 2 start"},
	)

	count := countSubturnToolCalls(msgsTurnJustStarted)
	if count != 0 {
		t.Fatalf("expected active subturn tool call count 0 at turn start, got %d", count)
	}

	msgsOneCall := append(msgsTurnJustStarted,
		agent.Message{
			Role: agent.RoleAssistant,
			ToolCalls: []agent.ToolCall{
				{ID: "t2_c1", Function: agent.Func{Name: "fn_t2"}},
			},
		},
		agent.Message{
			Role:       agent.RoleTool,
			ToolCallID: "t2_c1",
			Content:    "res_t2",
		},
	)
	count = countSubturnToolCalls(msgsOneCall)
	if count != 1 {
		t.Fatalf("expected active subturn tool call count 1, got %d", count)
	}

	rawInputItems := []any{
		map[string]any{"type": "message", "role": "user", "content": "turn 1"},
	}
	for i := 0; i < 5; i++ {
		rawInputItems = append(rawInputItems,
			map[string]any{"type": "function_call", "call_id": "c" + itoa(uint64(i)), "name": "fn"},
			map[string]any{"type": "function_call_output", "call_id": "c" + itoa(uint64(i)), "output": "res"},
		)
	}
	rawInputItems = append(rawInputItems,
		map[string]any{"type": "message", "role": "assistant", "content": "done turn 1"},
		map[string]any{"type": "message", "role": "user", "content": "turn 2"},
	)
	rawBytes, _ := json.Marshal(rawInputItems)
	rawCount := countSubturnToolCallsFromRaw(rawBytes)
	if rawCount != 0 {
		t.Fatalf("expected raw active subturn tool call count 0 at turn start, got %d", rawCount)
	}
}

func TestResponsesSubturnHistoricalToolCallsDoNotTriggerYield(t *testing.T) {
	t.Setenv("FAK_RESPONSES_SUBTURN_YIELD", "true")
	t.Setenv("FAK_RESPONSES_MAX_SUBTURN_TOKENS", "1000")
	t.Setenv("FAK_RESPONSES_MAX_SUBTURN_TOOL_CALLS", "5")

	srv := newTestServer(t)
	planner := &capturingYieldPlanner{
		comp: &agent.Completion{
			FinishReason: "stop",
			Message: agent.Message{
				Role:    agent.RoleAssistant,
				Content: "turn 2 normal output",
			},
		},
	}
	srv.planner = planner

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	inputItems := []any{
		map[string]any{"type": "message", "role": "user", "content": "turn 1 tasks"},
	}
	for i := 0; i < 6; i++ {
		inputItems = append(inputItems,
			map[string]any{
				"type":    "function_call",
				"call_id": "call_" + itoa(uint64(i)),
				"name":    "tool_action",
			},
			map[string]any{
				"type":    "function_call_output",
				"call_id": "call_" + itoa(uint64(i)),
				"output":  "tool result data: " + strings.Repeat("A", 800),
			},
		)
	}
	inputItems = append(inputItems,
		map[string]any{"type": "message", "role": "assistant", "content": "turn 1 complete"},
		map[string]any{"type": "message", "role": "user", "content": "turn 2 task"},
	)

	body := map[string]any{
		"model": "test-model",
		"input": inputItems,
	}

	reqBytes, err := json.Marshal(body)
	if err != nil {
		t.Fatalf("marshal body: %v", err)
	}

	httpResp, err := http.Post(ts.URL+"/v1/responses", "application/json", bytes.NewReader(reqBytes))
	if err != nil {
		t.Fatalf("POST /v1/responses: %v", err)
	}
	defer httpResp.Body.Close()

	if httpResp.StatusCode != http.StatusOK {
		respBody, _ := io.ReadAll(httpResp.Body)
		t.Fatalf("expected 200 OK, got %d: %s", httpResp.StatusCode, string(respBody))
	}

	if got := httpResp.Header.Get(SubturnYieldHeader); got != "" {
		t.Fatalf("expected header %s to be empty, got %q", SubturnYieldHeader, got)
	}
	if !planner.called {
		t.Fatal("expected upstream planner to be called because active turn has 0 tool calls")
	}
}

func TestResponsesSubturnSuppressImmediateYieldLoop(t *testing.T) {
	t.Setenv("FAK_RESPONSES_SUBTURN_YIELD", "true")
	t.Setenv("FAK_RESPONSES_MAX_SUBTURN_TOKENS", "500")
	t.Setenv("FAK_RESPONSES_MAX_SUBTURN_TOOL_CALLS", "3")

	srv := newTestServer(t)
	planner := &capturingYieldPlanner{
		comp: &agent.Completion{
			FinishReason: "stop",
			Message: agent.Message{
				Role:    agent.RoleAssistant,
				Content: "Here is the requested progress summary after yield.",
			},
		},
	}
	srv.planner = planner

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	inputItems := []any{
		map[string]any{"type": "message", "role": "user", "content": "long task with >500 tokens: " + strings.Repeat("Z", 2500)},
	}
	for i := 0; i < 4; i++ {
		inputItems = append(inputItems,
			map[string]any{"type": "function_call", "call_id": "c" + itoa(uint64(i)), "name": "fn"},
			map[string]any{"type": "function_call_output", "call_id": "c" + itoa(uint64(i)), "output": "res"},
		)
	}
	inputItems = append(inputItems,
		map[string]any{"type": "message", "role": "assistant", "content": SubturnYieldMessage},
		map[string]any{"type": "message", "role": "user", "content": "Please summarize progress so far."},
	)

	body := map[string]any{
		"model": "test-model",
		"input": inputItems,
	}

	reqBytes, err := json.Marshal(body)
	if err != nil {
		t.Fatalf("marshal body: %v", err)
	}

	httpResp, err := http.Post(ts.URL+"/v1/responses", "application/json", bytes.NewReader(reqBytes))
	if err != nil {
		t.Fatalf("POST /v1/responses: %v", err)
	}
	defer httpResp.Body.Close()

	if httpResp.StatusCode != http.StatusOK {
		respBody, _ := io.ReadAll(httpResp.Body)
		t.Fatalf("expected 200 OK, got %d: %s", httpResp.StatusCode, string(respBody))
	}

	if got := httpResp.Header.Get(SubturnYieldHeader); got != "" {
		t.Fatalf("expected header %s to be empty, got %q", SubturnYieldHeader, got)
	}

	var resp responsesResponse
	if err := json.NewDecoder(httpResp.Body).Decode(&resp); err != nil {
		t.Fatalf("decode response JSON: %v", err)
	}

	if !strings.Contains(resp.OutputText, "progress summary after yield") {
		t.Fatalf("expected output to contain summary, got %q", resp.OutputText)
	}
	if !planner.called {
		t.Fatal("expected upstream planner to be called to generate summary")
	}

	msgs := []agent.Message{
		{Role: agent.RoleUser, Content: strings.Repeat("W", 3000)},
		{Role: agent.RoleAssistant, Content: SubturnYieldMessage},
	}
	for i := 0; i < 5; i++ {
		msgs = append(msgs, agent.Message{
			Role: agent.RoleAssistant,
			ToolCalls: []agent.ToolCall{
				{ID: "c" + itoa(uint64(i)), Function: agent.Func{Name: "fn", Arguments: "{}"}},
			},
		})
	}
	msgsAfterYield := []agent.Message{
		{Role: agent.RoleUser, Content: strings.Repeat("W", 3000)},
		{Role: agent.RoleAssistant, Content: SubturnYieldMessage},
		{Role: agent.RoleUser, Content: "summarize"},
	}
	shouldYield, _, _ := shouldYieldResponsesSubturn(msgsAfterYield, nil, nil)
	if shouldYield {
		t.Fatal("expected shouldYieldResponsesSubturn to return false when preceding assistant message was SubturnYieldMessage")
	}
}

func TestResponsesSubturnYieldExplicitOptInHTTP(t *testing.T) {
	for _, stream := range []bool{false, true} {
		for _, enabled := range []bool{false, true} {
			name := "json/default-off"
			if stream {
				name = "sse/default-off"
			}
			if enabled {
				name = strings.ReplaceAll(name, "default-off", "opt-in")
			}
			t.Run(name, func(t *testing.T) {
				t.Setenv("FAK_RESPONSES_SUBTURN_YIELD", "")
				if enabled {
					t.Setenv("FAK_RESPONSES_SUBTURN_YIELD", "true")
				}
				t.Setenv("FAK_RESPONSES_MAX_SUBTURN_TOKENS", "1")
				t.Setenv("FAK_RESPONSES_MAX_SUBTURN_TOOL_CALLS", "1")
				var calls atomic.Int32
				upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					calls.Add(1)
					w.Header().Set("Content-Type", "application/json")
					_, _ = io.WriteString(w, `{"id":"upstream","object":"chat.completion","model":"test","choices":[{"index":0,"message":{"role":"assistant","content":"upstream-ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}`)
				}))
				defer upstream.Close()
				srv := newTestServer(t)
				srv.planner = agent.NewHTTPPlanner(upstream.URL, "test", "")
				gateway := httptest.NewServer(srv.Handler())
				defer gateway.Close()
				body, err := json.Marshal(map[string]any{
					"model": "test", "stream": stream,
					"input": []any{
						map[string]any{"type": "message", "role": "user", "content": "continue"},
						map[string]any{"type": "function_call", "call_id": "call_1", "name": "tool_action", "arguments": "{}"},
						map[string]any{"type": "function_call_output", "call_id": "call_1", "output": "completed tool output"},
					},
				})
				if err != nil {
					t.Fatal(err)
				}
				resp, err := http.Post(gateway.URL+"/v1/responses", "application/json", bytes.NewReader(body))
				if err != nil {
					t.Fatal(err)
				}
				defer resp.Body.Close()
				data, err := io.ReadAll(resp.Body)
				if err != nil {
					t.Fatal(err)
				}
				if resp.StatusCode != http.StatusOK {
					t.Fatalf("status=%d body=%s", resp.StatusCode, data)
				}
				if enabled {
					if calls.Load() != 0 || !strings.Contains(string(data), SubturnYieldMessage) || resp.Header.Get(SubturnYieldHeader) == "" {
						t.Fatalf("opt-in: upstream calls=%d yield header=%q body=%s", calls.Load(), resp.Header.Get(SubturnYieldHeader), data)
					}
				} else if calls.Load() != 1 || !strings.Contains(string(data), "upstream-ok") || strings.Contains(string(data), SubturnYieldMessage) || resp.Header.Get(SubturnYieldHeader) != "" {
					t.Fatalf("default-off: upstream calls=%d yield header=%q body=%s", calls.Load(), resp.Header.Get(SubturnYieldHeader), data)
				}
			})
		}
	}
}

func TestResponsesSubturnYieldDoesNotFabricateCompletion(t *testing.T) {
	for _, stream := range []bool{false, true} {
		name := "json"
		if stream {
			name = "sse"
		}
		t.Run(name, func(t *testing.T) {
			t.Setenv("FAK_RESPONSES_SUBTURN_YIELD", "true")
			t.Setenv("FAK_RESPONSES_MAX_SUBTURN_TOKENS", "1000")
			t.Setenv("FAK_RESPONSES_MAX_SUBTURN_TOOL_CALLS", "5")

			srv := newTestServer(t)
			planner := &capturingYieldPlanner{}
			srv.planner = planner

			ts := httptest.NewServer(srv.Handler())
			defer ts.Close()

			inputItems := []any{
				map[string]any{"type": "message", "role": "user", "content": "run long subturn tasks"},
			}
			for i := 0; i < 6; i++ {
				inputItems = append(inputItems,
					map[string]any{"type": "function_call", "call_id": "call_" + itoa(uint64(i)), "name": "tool_action"},
					map[string]any{"type": "function_call_output", "call_id": "call_" + itoa(uint64(i)), "output": "tool result data: " + strings.Repeat("A", 800)},
				)
			}
			body, err := json.Marshal(map[string]any{"model": "test-model", "stream": stream, "input": inputItems})
			if err != nil {
				t.Fatal(err)
			}
			httpResp, err := http.Post(ts.URL+"/v1/responses", "application/json", bytes.NewReader(body))
			if err != nil {
				t.Fatalf("POST /v1/responses: %v", err)
			}
			defer httpResp.Body.Close()
			raw, _ := io.ReadAll(httpResp.Body)
			if httpResp.StatusCode != http.StatusOK {
				t.Fatalf("status=%d body=%s", httpResp.StatusCode, raw)
			}
			wire := string(raw)

			if got := httpResp.Header.Get(SubturnYieldHeader); got != "true" {
				t.Fatalf("yield header = %q, want true", got)
			}
			if planner.called {
				t.Fatal("upstream planner must not run on yield")
			}
			if !strings.Contains(wire, SubturnYieldMessage) {
				t.Fatalf("yield message missing from wire: %s", wire)
			}

			assertIncomplete := func(r responsesResponse, ctx string) {
				t.Helper()
				if r.Status == "completed" {
					t.Fatalf("%s: fabricated successful completion on yield wire (#11764): %s", ctx, wire)
				}
				if r.Status != "incomplete" {
					t.Fatalf("%s: response status = %q, want incomplete", ctx, r.Status)
				}
				if r.FinishReason != "yield" {
					t.Fatalf("%s: finish_reason = %q, want yield", ctx, r.FinishReason)
				}
				if r.IncompleteDetails == nil || r.IncompleteDetails.Reason != responsesSubturnYieldIncompleteReason {
					t.Fatalf("%s: incomplete_details = %+v, want reason %q", ctx, r.IncompleteDetails, responsesSubturnYieldIncompleteReason)
				}
			}

			if !stream {
				var resp responsesResponse
				if err := json.Unmarshal(raw, &resp); err != nil {
					t.Fatalf("decode response JSON: %v: %s", err, wire)
				}
				assertIncomplete(resp, "json")
				return
			}

			if strings.Contains(wire, "response.completed") {
				t.Fatalf("streaming yield must not emit response.completed: %s", wire)
			}
			if !strings.Contains(wire, "event: response.incomplete") {
				t.Fatalf("streaming yield must emit a response.incomplete terminal event: %s", wire)
			}
			var terminal responsesResponse
			found := false
			for _, frame := range strings.Split(wire, "\n\n") {
				if !strings.Contains(frame, "event: response.incomplete") {
					continue
				}
				idx := strings.Index(frame, "data: ")
				if idx < 0 {
					continue
				}
				var envelope struct {
					Response responsesResponse `json:"response"`
				}
				if err := json.Unmarshal([]byte(strings.TrimSpace(frame[idx+len("data: "):])), &envelope); err != nil {
					t.Fatalf("decode incomplete event: %v: %s", err, frame)
				}
				terminal = envelope.Response
				found = true
			}
			if !found {
				t.Fatalf("no response.incomplete event parsed: %s", wire)
			}
			assertIncomplete(terminal, "sse")
		})
	}
}
