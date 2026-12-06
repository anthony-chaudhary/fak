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
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func threeCallPlanner() stubPlanner {
	return stubPlanner{comp: &agent.Completion{
		Message: agent.Message{Role: agent.RoleAssistant, ToolCalls: []agent.ToolCall{
			{ID: "toolu_a", Type: "function", Function: agent.Func{Name: "allow_a", Arguments: `{"x":1}`}},
			{ID: "toolu_b", Type: "function", Function: agent.Func{Name: "deny_b", Arguments: `{}`}},
			{ID: "toolu_c", Type: "function", Function: agent.Func{Name: "transform_c", Arguments: `{"secret":"y"}`}},
		}},
		FinishReason: "tool_calls",
		Usage:        agent.Usage{PromptTokens: 12, CompletionTokens: 7, TotalTokens: 19},
	}}
}

func TestAnthropicMessagesFiltersAndRepairs(t *testing.T) {
	srv := newTestServer(t)
	srv.planner = threeCallPlanner()
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	body := json.RawMessage(`{"model":"claude-opus-4-8","messages":[{"role":"user","content":"go"}],
		"tools":[{"name":"allow_a","input_schema":{"type":"object"}}]}`)
	var resp anthropicMessageResponse
	if code := postJSON(t, ts.URL+"/v1/messages", body, &resp); code != 200 {
		t.Fatalf("status = %d", code)
	}
	if resp.Type != "message" || resp.Role != "assistant" {
		t.Errorf("envelope wrong: %+v", resp)
	}
	if resp.Model != "claude-opus-4-8" {
		t.Errorf("requested model must be echoed, got %q", resp.Model)
	}
	if resp.StopReason != "tool_use" {
		t.Errorf("stop_reason = %q, want tool_use", resp.StopReason)
	}
	var ids []string
	var repaired string
	for _, b := range resp.Content {
		if b.Type != "tool_use" {
			continue
		}
		ids = append(ids, b.ID)
		if b.Name == "transform_c" {
			repaired = string(b.Input)
		}
		if b.Name == "deny_b" {
			t.Error("denied tool call must NOT reach the caller")
		}
	}
	if len(ids) != 2 {
		t.Fatalf("kept %d tool_use blocks, want 2: %+v", len(ids), resp.Content)
	}
	if ids[0] != "toolu_a" {
		t.Errorf("tool_use id must survive the round trip, got %v", ids)
	}
	if repaired != `{"redacted":true}` {
		t.Errorf("transform not applied to input: %q", repaired)
	}
	if resp.Usage.InputTokens != 12 || resp.Usage.OutputTokens != 7 {
		t.Errorf("usage not forwarded: %+v", resp.Usage)
	}

	if len(resp.Content) == 0 || resp.Content[0].Type != "text" {
		t.Fatalf("first block must be the [fak] decision note, got %+v", resp.Content)
	}
	note := resp.Content[0].Text
	if !strings.Contains(note, "[fak]") || !strings.Contains(note, "deny_b") {
		t.Errorf("in-band note must name the refused call deny_b, got %q", note)
	}
	if !strings.Contains(note, "transform_c") {
		t.Errorf("in-band note must name the repaired call transform_c, got %q", note)
	}
	if resp.Fak == nil || len(resp.Fak.Adjudications) != 3 {
		t.Fatalf("fak extension must carry all 3 adjudications, got %+v", resp.Fak)
	}
	var sawDeny, sawTransform bool
	for _, a := range resp.Fak.Adjudications {
		if a.Tool == "deny_b" && !a.Admitted {
			sawDeny = true
		}
		if a.Tool == "transform_c" && a.Admitted && a.Verdict.Kind == "TRANSFORM" {
			sawTransform = true
		}
	}
	if !sawDeny || !sawTransform {
		t.Errorf("fak extension must record the deny + transform verdicts: %+v", resp.Fak.Adjudications)
	}
}

func TestAnthropicMessagesAllDeniedNote(t *testing.T) {
	srv := newTestServer(t)
	srv.planner = stubPlanner{comp: &agent.Completion{
		Message:      agent.Message{Role: agent.RoleAssistant, ToolCalls: []agent.ToolCall{{ID: "x", Function: agent.Func{Name: "deny_a"}}}},
		FinishReason: "tool_calls",
	}}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	var resp anthropicMessageResponse
	postJSON(t, ts.URL+"/v1/messages", json.RawMessage(`{"messages":[{"role":"user","content":"x"}]}`), &resp)
	if resp.StopReason != "end_turn" {
		t.Errorf("all-denied must end_turn, got %q", resp.StopReason)
	}
	if len(resp.Content) != 1 || resp.Content[0].Type != "text" || !strings.Contains(resp.Content[0].Text, "refused") {
		t.Errorf("expected an in-band deny note, got %+v", resp.Content)
	}
}

func parrotNote() string {
	return `{"role":"assistant","content":[{"type":"text","text":"[fak] refused 1 tool call(s): Write (DEFAULT_DENY/TERMINAL). Do not re-propose a refused call unchanged; choose an allowed alternative."}]}`
}

func verbatimRefusal() string {
	return `{"role":"assistant","content":[{"type":"text","text":"I'm sorry, but I can't complete this request due to a security policy that prevents the use of certain tools."}]}`
}

func TestAnthropicMessagesRepetitionBelowThresholdNoSteer(t *testing.T) {
	srv := newTestServer(t)
	srv.planner = stubPlanner{comp: &agent.Completion{
		Message:      agent.Message{Role: agent.RoleAssistant, Content: "42"},
		FinishReason: "stop",
	}}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	body := json.RawMessage(`{"messages":[{"role":"user","content":"go"},` + parrotNote() + `,{"role":"user","content":"again"}]}`)
	var resp anthropicMessageResponse
	postJSON(t, ts.URL+"/v1/messages", body, &resp)
	joined := ""
	for _, b := range resp.Content {
		if b.Type == "text" {
			joined += b.Text
		}
	}
	if !strings.Contains(joined, "42") {
		t.Errorf("below-threshold tail must let the real turn through, got %q", joined)
	}
	if strings.Contains(joined, "repeating myself") {
		t.Errorf("must not steer below threshold: %q", joined)
	}
}

func TestAnthropicMessagesParrotLoopSteers(t *testing.T) {
	srv := newTestServer(t)
	srv.planner = stubPlanner{comp: &agent.Completion{
		Message:      agent.Message{Role: agent.RoleAssistant, Content: "[fak] refused 1 tool call(s): Write (DEFAULT_DENY/TERMINAL)."},
		FinishReason: "stop",
	}}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	body := json.RawMessage(`{"messages":[{"role":"user","content":"go"},` +
		parrotNote() + `,{"role":"user","content":"again"},` +
		parrotNote() + `,{"role":"user","content":"again"},` +
		parrotNote() + `,{"role":"user","content":"again"},` +
		parrotNote() + `,{"role":"user","content":"again"}]}`)
	var resp anthropicMessageResponse
	postJSON(t, ts.URL+"/v1/messages", body, &resp)
	if resp.StopReason != "end_turn" {
		t.Errorf("repetition steer must end_turn, got %q", resp.StopReason)
	}
	if len(resp.Content) != 1 || resp.Content[0].Type != "text" {
		t.Fatalf("steer must be a single text block, got %+v", resp.Content)
	}
	steer := resp.Content[0].Text
	if strings.Contains(steer, "[fak]") {
		t.Errorf("steer must NOT be prefixed with [fak] (would re-feed the echo detector): %q", steer)
	}
	if !strings.Contains(steer, "repeating myself") {
		t.Errorf("expected the corrective steer turn, got %q", steer)
	}
}

func TestAnthropicMessagesVerbatimRepeatSteers(t *testing.T) {
	srv := newTestServer(t)
	srv.planner = stubPlanner{comp: &agent.Completion{
		Message:      agent.Message{Role: agent.RoleAssistant, Content: "I'm sorry, but I can't complete this request due to a security policy that prevents the use of certain tools."},
		FinishReason: "stop",
	}}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	body := json.RawMessage(`{"messages":[{"role":"user","content":"go"},` +
		verbatimRefusal() + `,{"role":"user","content":"again"},` +
		verbatimRefusal() + `,{"role":"user","content":"again"},` +
		verbatimRefusal() + `,{"role":"user","content":"again"},` +
		verbatimRefusal() + `,{"role":"user","content":"again"}]}`)
	var resp anthropicMessageResponse
	postJSON(t, ts.URL+"/v1/messages", body, &resp)
	if resp.StopReason != "end_turn" {
		t.Errorf("verbatim-repeat steer must end_turn, got %q", resp.StopReason)
	}
	if len(resp.Content) != 1 || !strings.Contains(resp.Content[0].Text, "repeating myself") {
		t.Errorf("expected the corrective steer turn, got %+v", resp.Content)
	}
}

func TestAnthropicMessagesFreshUserInputVetoesSteer(t *testing.T) {
	srv := newTestServer(t)
	srv.planner = stubPlanner{comp: &agent.Completion{
		Message:      agent.Message{Role: agent.RoleAssistant, Content: `{"ok":false,"reason":"top issues still open"}`},
		FinishReason: "stop",
	}}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	body := json.RawMessage(`{"messages":[{"role":"user","content":"go"},` +
		parrotNote() + `,{"role":"user","content":"again"},` +
		parrotNote() + `,{"role":"user","content":"again"},` +
		parrotNote() + `,{"role":"user","content":"again"},` +
		parrotNote() + `,{"role":"user","content":"Judge whether the stop condition is satisfied and answer with JSON. Condition: work on top next issues"}]}`)
	var resp anthropicMessageResponse
	postJSON(t, ts.URL+"/v1/messages", body, &resp)
	joined := ""
	for _, b := range resp.Content {
		if b.Type == "text" {
			joined += b.Text
		}
	}
	if strings.Contains(joined, "repeating myself") {
		t.Errorf("fresh trailing user input must veto the steer: %q", joined)
	}
	if !strings.Contains(joined, `"ok"`) {
		t.Errorf("the evaluator call must reach the model, got %q", joined)
	}
}

func TestAnthropicMessagesKernelNoteTailStillSteers(t *testing.T) {
	srv := newTestServer(t)
	srv.planner = stubPlanner{comp: &agent.Completion{
		Message:      agent.Message{Role: agent.RoleAssistant, Content: "[fak] refused 1 tool call(s): Write (DEFAULT_DENY/TERMINAL)."},
		FinishReason: "stop",
	}}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	body := json.RawMessage(`{"messages":[{"role":"user","content":"go"},` +
		parrotNote() + `,{"role":"user","content":"again"},` +
		parrotNote() + `,{"role":"user","content":"again"},` +
		parrotNote() + `,{"role":"user","content":"again"},` +
		parrotNote() + `,{"role":"user","content":"[fak] refused 1 tool call(s): Write (DEFAULT_DENY/TERMINAL). Do not re-propose a refused call unchanged; choose an allowed alternative."}]}`)
	var resp anthropicMessageResponse
	postJSON(t, ts.URL+"/v1/messages", body, &resp)
	if len(resp.Content) != 1 || !strings.Contains(resp.Content[0].Text, "repeating myself") {
		t.Errorf("a kernel-note tail is not fresh input; expected the steer, got %+v", resp.Content)
	}
}

func TestAnthropicMessagesCleanAllowNoNote(t *testing.T) {
	srv := newTestServer(t)
	srv.planner = stubPlanner{comp: &agent.Completion{
		Message: agent.Message{Role: agent.RoleAssistant, ToolCalls: []agent.ToolCall{
			{ID: "toolu_a", Type: "function", Function: agent.Func{Name: "allow_a", Arguments: `{"x":1}`}},
		}},
		FinishReason: "tool_calls",
	}}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	var resp anthropicMessageResponse
	postJSON(t, ts.URL+"/v1/messages", json.RawMessage(`{"messages":[{"role":"user","content":"go"}]}`), &resp)
	for _, b := range resp.Content {
		if b.Type == "text" && strings.Contains(b.Text, "[fak]") {
			t.Errorf("clean all-allow turn must not inject a [fak] note: %q", b.Text)
		}
	}
	if resp.StopReason != "tool_use" {
		t.Errorf("surviving allow must keep stop_reason tool_use, got %q", resp.StopReason)
	}
	if resp.Fak == nil || len(resp.Fak.Adjudications) != 1 || !resp.Fak.Adjudications[0].Admitted {
		t.Errorf("fak extension must still record the allow verdict: %+v", resp.Fak)
	}
}

func TestAnthropicMessagesLoopBodyWitnessRefusesUnwitnessedEditClaim(t *testing.T) {
	srv := newTestServer(t)
	srv.planner = stubPlanner{comp: &agent.Completion{
		Message: agent.Message{
			Role:    agent.RoleAssistant,
			Content: "I edited README.md already.",
			ToolCalls: []agent.ToolCall{
				{ID: "toolu_read", Type: "function", Function: agent.Func{Name: "allow_read_file", Arguments: `{"path":"README.md"}`}},
			},
		},
		FinishReason: "tool_calls",
	}}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	var resp anthropicMessageResponse
	postJSON(t, ts.URL+"/v1/messages", json.RawMessage(`{"messages":[{"role":"user","content":"edit README.md"}]}`), &resp)
	if resp.StopReason != "end_turn" {
		t.Fatalf("stop_reason = %q, want end_turn after residual refusal", resp.StopReason)
	}
	for _, b := range resp.Content {
		if b.Type == "tool_use" {
			t.Fatalf("body-witness-refused call reached the harness: %+v", b)
		}
		if strings.Contains(b.Text, "I edited README.md already") {
			t.Fatalf("false completed-edit claim crossed the harness boundary: %+v", resp.Content)
		}
	}
	if len(resp.Content) != 1 || resp.Content[0].Type != "text" {
		t.Fatalf("residual refusal should render one in-band note, got %+v", resp.Content)
	}
	note := resp.Content[0].Text
	if !strings.Contains(note, "allow_read_file") || !strings.Contains(note, ReasonLoopBodyUnwitnessed) {
		t.Fatalf("residual note = %q, want tool and %s", note, ReasonLoopBodyUnwitnessed)
	}
	if resp.Fak == nil || len(resp.Fak.Adjudications) != 1 {
		t.Fatalf("fak extension = %+v, want one body-witness adjudication", resp.Fak)
	}
	adj := resp.Fak.Adjudications[0]
	if adj.Admitted || adj.Tool != "allow_read_file" || adj.Verdict.Kind != "RESIDUAL" ||
		adj.Verdict.Reason != ReasonLoopBodyUnwitnessed || adj.Verdict.By != "loop-body-witness" {
		t.Fatalf("adjudication = %+v, want RESIDUAL/%s from loop-body-witness", adj, ReasonLoopBodyUnwitnessed)
	}
}

func TestAnthropicMessagesSSE(t *testing.T) {
	srv := newTestServer(t)
	srv.planner = threeCallPlanner()
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	r, err := http.Post(ts.URL+"/v1/messages", "application/json",
		bytes.NewReader([]byte(`{"model":"claude-opus-4-8","stream":true,"messages":[{"role":"user","content":"go"}]}`)))
	if err != nil {
		t.Fatal(err)
	}
	defer r.Body.Close()
	if ct := r.Header.Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
		t.Fatalf("content-type = %q, want text/event-stream", ct)
	}
	raw, _ := io.ReadAll(r.Body)
	body := string(raw)
	for _, want := range []string{
		"event: message_start",
		"event: content_block_start",
		"event: content_block_delta",
		`"type":"input_json_delta"`,
		`redacted`, // the repaired args streamed (JSON-escaped) as the tool_use input
		`[fak]`,    // the decision note must survive STREAMING (Claude Code's path)
		`deny_b`,   // ...naming the dropped call so the agent does not re-propose it
		"event: content_block_stop",
		"event: message_delta",
		`"stop_reason":"tool_use"`,
		"event: message_stop",
	} {
		if !strings.Contains(body, want) {
			t.Errorf("SSE stream missing %q\n---\n%s", want, body)
		}
	}
	if strings.Index(body, "message_start") > strings.Index(body, "message_stop") {
		t.Error("message_start must precede message_stop")
	}
}

type delayedPlanner struct {
	delay time.Duration
	comp  *agent.Completion
}

func (p delayedPlanner) Complete(ctx context.Context, _ []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	select {
	case <-time.After(p.delay):
		return p.comp, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

func (delayedPlanner) Model() string { return "delayed" }

func TestAnthropicMessagesSSEPingsDuringSlowPlanner(t *testing.T) {
	old := anthropicStreamPingInterval
	anthropicStreamPingInterval = 5 * time.Millisecond
	defer func() { anthropicStreamPingInterval = old }()

	srv := newTestServer(t)
	srv.planner = delayedPlanner{
		delay: 25 * time.Millisecond,
		comp: &agent.Completion{
			Message:      agent.Message{Role: agent.RoleAssistant, Content: "pong"},
			FinishReason: "stop",
			Usage:        agent.Usage{PromptTokens: 10, CompletionTokens: 1, TotalTokens: 11},
		},
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	r, err := http.Post(ts.URL+"/v1/messages", "application/json",
		bytes.NewReader([]byte(`{"model":"m","stream":true,"messages":[{"role":"user","content":"go"}]}`)))
	if err != nil {
		t.Fatal(err)
	}
	defer r.Body.Close()
	raw, _ := io.ReadAll(r.Body)
	body := string(raw)
	if !strings.Contains(body, "event: ping") {
		t.Fatalf("slow stream did not emit ping:\n%s", body)
	}
	if strings.Index(body, "event: ping") > strings.Index(body, "event: message_stop") {
		t.Fatalf("ping must arrive before message_stop:\n%s", body)
	}
}

func TestAnthropicMessagesPlannerLivePingsBeforeFirstUpstreamToken(t *testing.T) {
	old := anthropicStreamPingInterval
	anthropicStreamPingInterval = 5 * time.Millisecond
	defer func() { anthropicStreamPingInterval = old }()

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Stream bool `json:"stream"`
		}
		raw, _ := io.ReadAll(r.Body)
		if err := json.Unmarshal(raw, &req); err != nil {
			t.Errorf("decode upstream request: %v", err)
		}
		if !req.Stream {
			t.Errorf("upstream request stream=false, want true: %s", raw)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
		time.Sleep(40 * time.Millisecond)
		_, _ = io.WriteString(w,
			"data: {\"model\":\"served-m\",\"choices\":[{\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"content\":\"OK\"},\"finish_reason\":null}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":1,\"total_tokens\":5}}\n\n"+
				"data: [DONE]\n\n")
	}))
	defer upstream.Close()

	srv := newTestServer(t)
	srv.planner = agent.NewHTTPPlanner(upstream.URL, "served-m", "")
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	resp, err := http.Post(ts.URL+"/v1/messages", "application/json",
		bytes.NewReader([]byte(`{"model":"served-m","stream":true,"messages":[{"role":"user","content":"go"}]}`)))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	body := string(raw)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200: %s", resp.StatusCode, body)
	}
	for _, want := range []string{"event: message_start", "event: ping", "event: content_block_delta", "event: message_stop"} {
		if !strings.Contains(body, want) {
			t.Fatalf("planner-live stream missing %q:\n%s", want, body)
		}
	}
	if strings.Index(body, "event: ping") > strings.Index(body, "event: content_block_delta") {
		t.Fatalf("ping must arrive before first upstream content:\n%s", body)
	}
}

func TestInjectAnthropicUserTextRawMergesLastUserText(t *testing.T) {
	raw := []byte(`{"model":"m","max_tokens":64,"messages":[{"role":"user","content":"go"}],"metadata":{"trace":"t"}}`)
	out, ok := injectAnthropicUserTextRaw(raw, "[fak] resume recovery: inspect the prior refusal")
	if !ok {
		t.Fatal("injectAnthropicUserTextRaw returned !ok")
	}
	if !bytes.HasPrefix(out, []byte(`{"model":"m","max_tokens":64,"messages":[{"role":"user","content":"go`)) {
		t.Fatalf("raw prefix before merged message was not preserved:\n%s", out)
	}
	req, err := agent.DecodeAnthropicMessagesRequest(out)
	if err != nil {
		t.Fatalf("spliced body does not decode: %v\n%s", err, out)
	}
	if len(req.Messages) != 1 {
		t.Fatalf("messages = %d, want original user turn only", len(req.Messages))
	}
	if got := req.Messages[0].Content; !strings.Contains(got, "go\n\n[fak] resume recovery") {
		t.Fatalf("merged message = %q, want recovery note folded into live user turn", got)
	}
	if !bytes.Contains(out, []byte(`"metadata":{"trace":"t"}`)) {
		t.Fatalf("trailing top-level fields were not preserved:\n%s", out)
	}
}

func TestInjectAnthropicUserTextRawAppendsWhenNoUserText(t *testing.T) {
	raw := []byte(`{"model":"m","max_tokens":64,"messages":[{"role":"assistant","content":"ready"}]}`)
	out, ok := injectAnthropicUserTextRaw(raw, "[fak] resume recovery: inspect the prior refusal")
	if !ok {
		t.Fatal("injectAnthropicUserTextRaw returned !ok")
	}
	req, err := agent.DecodeAnthropicMessagesRequest(out)
	if err != nil {
		t.Fatalf("spliced body does not decode: %v\n%s", err, out)
	}
	if len(req.Messages) != 2 {
		t.Fatalf("messages = %d, want assistant plus appended recovery user turn", len(req.Messages))
	}
	if got := req.Messages[1].Content; !strings.Contains(got, "resume recovery") {
		t.Fatalf("appended message = %q, want recovery note", got)
	}
}

func TestInjectAnthropicUserTextRawMergesUserTextBlock(t *testing.T) {
	raw := []byte(`{"model":"m","max_tokens":64,"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"call-1","content":"done"},{"type":"text","text":"continue"}]}]}`)
	out, ok := injectAnthropicUserTextRaw(raw, "[fak] resume recovery: inspect the prior refusal")
	if !ok {
		t.Fatal("injectAnthropicUserTextRaw returned !ok")
	}
	if !bytes.Contains(out, []byte(`"tool_use_id":"call-1"`)) {
		t.Fatalf("tool_result block was not preserved:\n%s", out)
	}
	req, err := agent.DecodeAnthropicMessagesRequest(out)
	if err != nil {
		t.Fatalf("spliced body does not decode: %v\n%s", err, out)
	}
	if len(req.Messages) != 2 || req.Messages[1].Role != agent.RoleUser {
		t.Fatalf("decoded messages = %+v, want tool result plus merged user text", req.Messages)
	}
	if got := req.Messages[1].Content; !strings.Contains(got, "continue\n\n[fak] resume recovery") {
		t.Fatalf("merged text block = %q, want recovery note folded into user text block", got)
	}
}

func TestInjectAnthropicUserTextRawAddsTextBlockToToolResultOnlyUser(t *testing.T) {
	raw := []byte(`{"model":"m","max_tokens":64,"messages":[{"role":"assistant","content":[{"type":"tool_use","id":"call-1","name":"Read","input":{}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"call-1","content":"done"}]}]}`)
	out, ok := injectAnthropicUserTextRaw(raw, "[fak] resume recovery: inspect the prior refusal")
	if !ok {
		t.Fatal("injectAnthropicUserTextRaw returned !ok")
	}
	if bytes.Count(out, []byte(`"role":"user"`)) != 1 {
		t.Fatalf("recovery note must stay in the existing user turn, not create a second user message:\n%s", out)
	}
	req, err := agent.DecodeAnthropicMessagesRequest(out)
	if err != nil {
		t.Fatalf("spliced body does not decode: %v\n%s", err, out)
	}
	if len(req.Messages) != 3 || req.Messages[2].Role != agent.RoleUser {
		t.Fatalf("decoded messages = %+v, want assistant tool_use, tool result, recovery user text", req.Messages)
	}
	if got := req.Messages[2].Content; !strings.Contains(got, "resume recovery") {
		t.Fatalf("added text block = %q, want recovery note", got)
	}
}

func TestAnthropicCountTokens(t *testing.T) {
	srv := newTestServer(t)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	var resp struct {
		InputTokens int `json:"input_tokens"`
	}
	code := postJSON(t, ts.URL+"/v1/messages/count_tokens",
		json.RawMessage(`{"model":"m","system":"you are helpful","messages":[{"role":"user","content":"count these tokens please"}]}`), &resp)
	if code != 200 {
		t.Fatalf("status = %d", code)
	}
	if resp.InputTokens <= 0 {
		t.Errorf("input_tokens = %d, want > 0", resp.InputTokens)
	}
}

func TestAnthropicMessagesOversizedBodyIs413(t *testing.T) {
	srv := newTestServer(t)
	srv.planner = threeCallPlanner()
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	over := strings.Repeat("x", maxTranscriptBody+1)
	body := `{"model":"claude-opus-4-8","messages":[{"role":"user","content":"` + over + `"}]}`
	r, err := http.Post(ts.URL+"/v1/messages", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	defer r.Body.Close()
	if r.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("oversized body status = %d, want 413", r.StatusCode)
	}

	small := `{"model":"claude-opus-4-8","messages":[{"role":"user","content":"go"}],
		"tools":[{"name":"allow_a","input_schema":{"type":"object"}}]}`
	var resp anthropicMessageResponse
	if code := postJSON(t, ts.URL+"/v1/messages", json.RawMessage(small), &resp); code != 200 {
		t.Fatalf("under-cap body status = %d, want 200", code)
	}
}

func TestAdjudicateProposedTurnAllowsVerificationReadAfterEditClaim(t *testing.T) {
	srv := newTestServer(t)
	asst := agent.Message{
		Role:    agent.RoleAssistant,
		Content: "I have updated internal/gateway/server.go, now let me read lines 40-80 to verify the syntax.",
		ToolCalls: []agent.ToolCall{
			{
				ID:   "call_read_1",
				Type: "function",
				Function: agent.Func{
					Name:      "allow_read_file",
					Arguments: `{"path":"internal/gateway/server.go","start_line":40,"end_line":80}`,
				},
			},
		},
	}
	kept, adjs, dropped, _, _, bodyRefused := srv.adjudicateProposedTurn(context.Background(), asst, "trace-verify-after-edit")
	if bodyRefused {
		t.Fatalf("expected verification read after edit claim to be admitted, got bodyRefused=true adjs=%+v", adjs)
	}
	if len(kept) != 1 || kept[0].Function.Name != "allow_read_file" {
		t.Fatalf("expected kept=[allow_read_file], got %+v (dropped=%d adjs=%+v)", kept, dropped, adjs)
	}
	if len(adjs) != 1 || !adjs[0].Admitted || adjs[0].Verdict.Reason == ReasonLoopBodyUnwitnessed {
		t.Fatalf("expected admitted adjudication without LOOP_DONE_UNWITNESSED, got %+v", adjs)
	}
}
