package gateway

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/ctxplan"
)

func offeredWireNames(names ...string) agent.OfferedTools {
	return agent.NewOfferedTools(offeredWireDefs(names...))
}

func offeredWireDefs(names ...string) []agent.ToolDef {
	tools := make([]agent.ToolDef, len(names))
	for i, name := range names {
		tools[i] = agent.ToolDef{Type: "function", Function: agent.ToolDefFunction{Name: name, Parameters: json.RawMessage(`{"type":"object"}`)}}
	}
	return tools
}

// fak-test:runtime fast est=1s lane=default
func TestOfferedToolHTTPAndStreamBoundary(t *testing.T) {
	const content = `before <tool_call>{"name":"Bash","arguments":{}}</tool_call> after`
	// With Read offered and Bash not, the unoffered call is refused: its markup is
	// stripped from the final content and the turn is marked dropped (UNKNOWN_TOOL).
	const stripped = "before  after"
	for _, mode := range []string{"buffered", "stream-json", "stream-sse"} {
		t.Run(mode, func(t *testing.T) {
			up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				quoted, _ := json.Marshal(content)
				if mode == "stream-sse" {
					w.Header().Set("Content-Type", "text/event-stream")
					fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":%s},\"finish_reason\":null}]}\n\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n", quoted)
				} else {
					w.Header().Set("Content-Type", "application/json")
					fmt.Fprintf(w, `{"choices":[{"message":{"role":"assistant","content":%s},"finish_reason":"stop"}]}`, quoted)
				}
			}))
			defer up.Close()
			planner := agent.NewHTTPPlanner(up.URL, "model", "")
			for _, tools := range [][]agent.ToolDef{nil, offeredWireDefs("Read")} {
				var comp *agent.Completion
				var err error
				var streamed strings.Builder
				if mode == "buffered" {
					comp, err = planner.Complete(context.Background(), nil, tools)
				} else {
					comp, err = planner.CompleteStream(context.Background(), func(piece string) error { streamed.WriteString(piece); return nil }, nil, tools)
				}
				if err != nil {
					t.Fatal(err)
				}
				wantContent, wantDropped := content, false
				if tools != nil {
					wantContent, wantDropped = stripped, true
				}
				if comp.Message.Content != wantContent || len(comp.Message.ToolCalls) != 0 || comp.ToolCallsDropped != wantDropped {
					t.Fatalf("final content = %q dropped=%v, want %q dropped=%v: %+v", comp.Message.Content, comp.ToolCallsDropped, wantContent, wantDropped, comp)
				}
				if wantDropped && comp.ToolCallsDroppedReason != abi.ReasonUnknownTool {
					t.Fatalf("drop reason = %v, want UNKNOWN_TOOL", comp.ToolCallsDroppedReason)
				}
				// Planner-level streamed pieces. The SSE sink carries the upstream's raw
				// deltas: the planner does not lift, so the gateway lift guard is what holds
				// the dialect off the client wire (see TestUnofferedStreamThroughHandler). The
				// non-SSE fallback delivers the already-normalized final content as one piece.
				wantStreamed := content
				if mode == "stream-json" {
					wantStreamed = wantContent
				}
				if mode != "buffered" && streamed.String() != wantStreamed {
					t.Fatalf("stream = %q, want %q", streamed.String(), wantStreamed)
				}
			}
		})
	}
}

// fak-test:runtime fast est=1s lane=default
func TestOfferedToolGatewayExtensionSnapshot(t *testing.T) {
	name := "read_file"
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		payload, _ := json.Marshal(map[string]any{"name": name, "arguments": map[string]any{}})
		content, _ := json.Marshal("<tool_call>" + string(payload) + "</tool_call>")
		fmt.Fprintf(w, `{"choices":[{"message":{"content":%s},"finish_reason":"tool_calls"}]}`, content)
	}))
	defer up.Close()
	planner := agent.NewHTTPPlanner(up.URL, "model", "")
	tools := offeredWireDefs("read")
	bound := withTextToolOffer(context.Background(), tools)
	tools[0].Function.Name = "write"
	for _, tc := range []struct {
		name  string
		ctx   context.Context
		tools []agent.ToolDef
		calls int
	}{
		{"alias", bound, offeredWireDefs("read"), 1},
		{"duplicate target", withTextToolOffer(bound, offeredWireDefs("read", "read")), offeredWireDefs("read", "read"), 0},
		{"empty inherited", bound, nil, 0},
		{"replaced request", withTextToolOffer(bound, offeredWireDefs("write")), offeredWireDefs("write"), 0},
		{"declared exact", withTextToolOffer(bound, offeredWireDefs("read_file", "read", "read")), offeredWireDefs("read_file", "read", "read"), 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			comp, err := planner.Complete(tc.ctx, nil, tc.tools)
			if err != nil {
				t.Fatal(err)
			}
			if len(comp.Message.ToolCalls) != tc.calls {
				t.Fatalf("calls=%d want=%d", len(comp.Message.ToolCalls), tc.calls)
			}
			if tc.calls == 0 && (!comp.ToolCallsDropped || comp.ToolCallsDroppedReason != abi.ReasonUnknownTool) {
				t.Fatalf("typed refusal lost: %+v", comp)
			}
		})
	}
	name = "mcp__guard__fak_context_restore"
	comp, err := planner.Complete(withTextToolOffer(context.Background(), offeredWireDefs("bash")), nil, offeredWireDefs("bash"))
	if err != nil || comp == nil || len(comp.Message.ToolCalls) != 1 {
		t.Fatalf("served restore dialect: %+v %v", comp, err)
	}
}

// fak-test:runtime fast est=1s lane=default
func TestOfferedToolGatewayTypedRefusal(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"choices":[{"message":{"content":"<tool_call>{\"name\":\"unoffered\",\"arguments\":{}}</tool_call>"},"finish_reason":"tool_calls"}]}`)
	}))
	defer up.Close()
	srv := newTestServer(t)
	srv.planner = agent.NewHTTPPlanner(up.URL, "model", "")
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()
	body := `{"model":"model","messages":[{"role":"user","content":"inspect"}],"tools":[{"type":"function","function":{"name":"allow_a","parameters":{"type":"object"}}}]}`
	resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusBadGateway || !strings.Contains(string(raw), "UNKNOWN_TOOL") {
		t.Fatalf("status=%d body=%s", resp.StatusCode, raw)
	}
}

// fak-test:runtime fast est=1s lane=default
func TestOfferedToolAliasThroughHandler(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"choices":[{"message":{"content":"<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"go.mod\"}}</tool_call>"},"finish_reason":"stop"}]}`)
	}))
	defer up.Close()
	srv := newTestServer(t)
	registerTestAdjudicator(t, 1, readAdj{})
	srv.planner = agent.NewHTTPPlanner(up.URL, "model", "")
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()
	var resp ChatResponse
	body := json.RawMessage(`{"model":"model","messages":[{"role":"user","content":"inspect"}],"tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}]}`)
	if code := postJSON(t, ts.URL+"/v1/chat/completions", body, &resp); code != http.StatusOK {
		t.Fatalf("status=%d", code)
	}
	if len(resp.Choices) != 1 || len(resp.Choices[0].Message.ToolCalls) != 1 || resp.Choices[0].Message.ToolCalls[0].Function.Name != "read" {
		t.Fatalf("alias was not admitted under offered name: %+v", resp)
	}
}

// fak-test:runtime fast est=1s lane=default
func TestOfferedRestoreThroughResponsesContinuation(t *testing.T) {
	const trace = "offered-restore-continuation"
	const saved = "bounded saved evidence"
	id := ctxplan.Digest([]byte(saved))
	var requests atomic.Int32
	var sawRestore atomic.Bool
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		text := "Finished."
		if requests.Add(1) == 1 {
			text = `<tool_call>{"name":"mcp__guard__fak_context_restore","arguments":{"id":"` + id + `"}}</tool_call>`
		} else if strings.Contains(string(body), saved) {
			sawRestore.Store(true)
		}
		quoted, _ := json.Marshal(text)
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprintf(w, `{"choices":[{"message":{"role":"assistant","content":%s},"finish_reason":"stop"}]}`, quoted)
	}))
	defer up.Close()
	srv := newTestServer(t)
	registerTestAdjudicator(t, 1, readAdj{})
	srv.stashRestore(trace, id, "evidence", []byte(saved))
	srv.planner = agent.NewHTTPPlanner(up.URL, "model", "")
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()
	resp := postResponsesTrace(t, ts.URL, trace, map[string]any{"model": "model", "input": "Use saved evidence.", "tools": []map[string]any{{"type": "function", "name": "allow_a", "parameters": map[string]any{"type": "object"}}}})
	if requests.Load() != 2 || !sawRestore.Load() || resp.OutputText != "Finished." {
		t.Fatalf("continuation requests=%d restored=%v response=%+v", requests.Load(), sawRestore.Load(), resp)
	}
	if strings.Contains(resp.OutputText, saved) {
		t.Fatal("restored bytes escaped as answer")
	}
}

// fak-test:runtime fast est=1s lane=default
func TestUnofferedStreamThroughHandler(t *testing.T) {
	const text = `before <tool_call>{"name":"Bash","arguments":{}}</tool_call> after`
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		quoted, _ := json.Marshal(text)
		fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":%s},\"finish_reason\":null}]}\n\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n", quoted)
	}))
	defer up.Close()
	srv := newTestServer(t)
	srv.planner = agent.NewHTTPPlanner(up.URL, "model", "")
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()
	body := `{"model":"model","stream":true,"messages":[{"role":"user","content":"inspect"}],"tools":[{"type":"function","function":{"name":"Read","parameters":{"type":"object"}}}]}`
	resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status=%d body=%s", resp.StatusCode, raw)
	}
	var out strings.Builder
	var sawError bool
	for _, line := range strings.Split(string(raw), "\n") {
		if !strings.HasPrefix(line, "data: ") || line == "data: [DONE]" {
			continue
		}
		var chunk struct {
			Choices []struct {
				Delta struct {
					Content   string            `json:"content"`
					ToolCalls []json.RawMessage `json:"tool_calls"`
				} `json:"delta"`
			} `json:"choices"`
			Error *struct {
				Type string `json:"type"`
			} `json:"error"`
		}
		if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &chunk); err != nil {
			t.Fatal(err)
		}
		if chunk.Error != nil {
			sawError = true
		}
		for _, choice := range chunk.Choices {
			if len(choice.Delta.ToolCalls) != 0 {
				t.Fatal("unoffered call escaped")
			}
			out.WriteString(choice.Delta.Content)
		}
	}
	// The client receives the stripped final content, never the refused call markup,
	// and the turn ends with the typed drop frame.
	if out.String() != unofferedStripped {
		t.Fatalf("wire=%q want=%q", out.String(), unofferedStripped)
	}
	if !sawError {
		t.Fatalf("dropped turn ended without the typed terminal frame: %s", raw)
	}
}

const unofferedText = `before <tool_call>{"name":"Bash","arguments":{}}</tool_call> after`

// unofferedStripped is unofferedText with the refused call block removed: the final
// content every surface must deliver to the client.
const unofferedStripped = "before  after"

// fak-test:runtime fast est=1s lane=default
func TestUnofferedDropRemainderOnEverySSESurface(t *testing.T) {
	checkUnofferedRemainderOnSurfaces(t, unofferedText, unofferedStripped)
}

// fak-test:runtime fast est=1s lane=default
//
// A remainder that ends in a partial opener (a lone backtick or '<') must still ship:
// at terminal flush no later fragment can complete it, so withholding it would drop
// prose the client is owed. Covers chat, Responses and Anthropic SSE.
func TestUnofferedDropRemainderPartialOpenerTail(t *testing.T) {
	for _, tail := range []string{" run `ls`", " x <", " see [", " ends with ``"} {
		t.Run(strings.TrimSpace(tail), func(t *testing.T) {
			checkUnofferedRemainderOnSurfaces(t, unofferedText+tail, unofferedStripped+tail)
		})
	}
}

// checkUnofferedRemainderOnSurfaces streams text (carrying an unoffered call block)
// through every SSE surface and asserts the client receives exactly stripped plus the
// typed terminal frame, with no call markup on the wire.
func checkUnofferedRemainderOnSurfaces(t *testing.T, text, stripped string) {
	t.Helper()
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		quoted, _ := json.Marshal(text)
		fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":%s},\"finish_reason\":null}]}\n\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n", quoted)
	}))
	defer up.Close()
	registerTestAdjudicator(t, 1, readAdj{})
	srv := newTestServer(t)
	srv.planner = agent.NewHTTPPlanner(up.URL, "model", "")
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	cases := []struct {
		name, path, body string
		// text extracts the client-visible content deltas; errType extracts the typed
		// terminal frame's marker (empty when absent).
		text    func(f map[string]any) string
		errKind func(f map[string]any) bool
	}{
		{
			name: "chat",
			path: "/v1/chat/completions",
			body: `{"model":"model","stream":true,"messages":[{"role":"user","content":"inspect"}],"tools":[{"type":"function","function":{"name":"Read","parameters":{"type":"object"}}}]}`,
			text: func(f map[string]any) string {
				return chatDelta(f, "content")
			},
			errKind: func(f map[string]any) bool { _, ok := f["error"]; return ok },
		},
		{
			name: "responses",
			path: "/v1/responses",
			body: `{"model":"model","stream":true,"input":"inspect","tools":[{"type":"function","name":"Read","parameters":{"type":"object"}}]}`,
			text: func(f map[string]any) string {
				if f["type"] == "response.output_text.delta" {
					s, _ := f["delta"].(string)
					return s
				}
				return ""
			},
			errKind: func(f map[string]any) bool { return f["type"] == "response.failed" },
		},
		{
			name: "messages",
			path: "/v1/messages",
			body: `{"model":"model","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"inspect"}],"tools":[{"name":"Read","input_schema":{"type":"object"}}]}`,
			text: func(f map[string]any) string {
				if f["type"] == "content_block_delta" {
					if d, ok := f["delta"].(map[string]any); ok && d["type"] == "text_delta" {
						s, _ := d["text"].(string)
						return s
					}
				}
				return ""
			},
			errKind: func(f map[string]any) bool { return f["type"] == "error" },
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			resp, err := http.Post(ts.URL+tc.path, "application/json", strings.NewReader(tc.body))
			if err != nil {
				t.Fatal(err)
			}
			defer resp.Body.Close()
			raw, err := io.ReadAll(resp.Body)
			if err != nil {
				t.Fatal(err)
			}
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("status=%d body=%s", resp.StatusCode, raw)
			}
			var out strings.Builder
			var sawErr bool
			for _, line := range strings.Split(string(raw), "\n") {
				if !strings.HasPrefix(line, "data: ") || line == "data: [DONE]" {
					continue
				}
				var frame map[string]any
				if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &frame); err != nil {
					t.Fatal(err)
				}
				if strings.Contains(line, "tool_call") || strings.Contains(line, "function_call") {
					t.Fatalf("refused call markup or call frame escaped: %s", line)
				}
				out.WriteString(tc.text(frame))
				if tc.errKind(frame) {
					sawErr = true
				}
			}
			if out.String() != stripped {
				t.Fatalf("client text=%q want=%q\nwire=%s", out.String(), stripped, raw)
			}
			if !sawErr {
				t.Fatalf("dropped turn ended without the typed terminal frame\nwire=%s", raw)
			}
		})
	}
}

// chatDelta returns the first choice's delta field name as a string, or "".
func chatDelta(f map[string]any, field string) string {
	choices, _ := f["choices"].([]any)
	if len(choices) == 0 {
		return ""
	}
	c, _ := choices[0].(map[string]any)
	d, _ := c["delta"].(map[string]any)
	s, _ := d[field].(string)
	return s
}

// fak-test:runtime fast est=1s lane=default
//
// A mixed turn: upstream returns an offered structured Read call beside content that
// carries an unoffered Bash text-form call. The refused markup must not reach the
// client on the buffered body or the chat SSE content deltas, and the Read call survives.
func TestMixedTurnUnofferedMarkupStrippedOnWire(t *testing.T) {
	const text = `before <tool_call>{"name":"Bash","arguments":{}}</tool_call> after`
	const readArgs = `{\"path\":\"go.mod\"}`
	quoted, _ := json.Marshal(text)
	toolDelta := `{"index":0,"id":"call_read","type":"function","function":{"name":"Read","arguments":"` + readArgs + `"}}`
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Stream bool `json:"stream"`
		}
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &req)
		if req.Stream {
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":%s},\"finish_reason\":null}]}\n\n", quoted)
			fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[%s]},\"finish_reason\":null}]}\n\n", toolDelta)
			fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n")
			return
		}
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprintf(w, `{"choices":[{"message":{"role":"assistant","content":%s,"tool_calls":[%s]},"finish_reason":"tool_calls"}]}`, quoted, toolDelta)
	}))
	defer up.Close()
	registerTestAdjudicator(t, 1, readAdj{})
	srv := newTestServer(t)
	srv.planner = agent.NewHTTPPlanner(up.URL, "model", "")
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()
	tools := `"tools":[{"type":"function","function":{"name":"Read","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}]`

	var resp ChatResponse
	if code := postJSON(t, ts.URL+"/v1/chat/completions", json.RawMessage(`{"model":"model","messages":[{"role":"user","content":"inspect"}],`+tools+`}`), &resp); code != http.StatusOK {
		t.Fatalf("buffered status=%d", code)
	}
	if got := resp.Choices[0].Message.Content; strings.Contains(got, "<tool_call>") || !strings.Contains(strings.Join(strings.Fields(got), " "), "before after") {
		t.Fatalf("buffered content = %q, want the prose around the refused block", got)
	}

	sresp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"model","stream":true,"messages":[{"role":"user","content":"inspect"}],`+tools+`}`))
	if err != nil {
		t.Fatal(err)
	}
	defer sresp.Body.Close()
	raw, _ := io.ReadAll(sresp.Body)
	var out strings.Builder
	for _, line := range strings.Split(string(raw), "\n") {
		if !strings.HasPrefix(line, "data: ") || line == "data: [DONE]" {
			continue
		}
		var frame map[string]any
		if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &frame); err != nil {
			t.Fatal(err)
		}
		out.WriteString(chatDelta(frame, "content"))
	}
	if strings.Contains(out.String(), "<tool_call>") || !strings.Contains(strings.Join(strings.Fields(out.String()), " "), "before after") {
		t.Fatalf("stream content = %q, want the prose around the refused block\nwire=%s", out.String(), raw)
	}
}
