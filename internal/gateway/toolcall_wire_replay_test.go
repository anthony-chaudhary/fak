package gateway

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

// wireReplayContent is the upstream turn replayed as SSE: prose, then a Hermes call
// the offered tool set admits, then trailing prose. wireReplayChunk fragments it the
// way a real upstream does — several short delta.content frames, so every dialect
// opener is split across frame boundaries.
// The offered tool is named allowRead: the test adjudicator (toolAdj) admits only
// "allow"-prefixed tools, so an admitted call reaches the wire as a structured tool_call.
const wireReplayContent = `Checking the file now. <tool_call>{"name":"allowRead","arguments":{"path":"a.go"}}</tool_call> Done.`

const wireReplayChunk = 5

// replaySSE serves content as an OpenAI-style SSE stream in wireReplayChunk-byte
// delta.content frames, then the finish frame and [DONE].
func replaySSE(content string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		for i := 0; i < len(content); i += wireReplayChunk {
			end := i + wireReplayChunk
			if end > len(content) {
				end = len(content)
			}
			piece, _ := json.Marshal(content[i:end])
			fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":%s},\"finish_reason\":null}]}\n\n", piece)
		}
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
	}
}

// wireFrames decodes the SSE body a client received into its content text and the
// tool-call names carried on delta.tool_calls.
func wireFrames(t *testing.T, raw []byte) (content string, toolNames []string) {
	t.Helper()
	var out strings.Builder
	for _, line := range strings.Split(string(raw), "\n") {
		if !strings.HasPrefix(line, "data: ") || line == "data: [DONE]" {
			continue
		}
		var chunk struct {
			Choices []struct {
				Delta struct {
					Content   string `json:"content"`
					ToolCalls []struct {
						Function struct {
							Name string `json:"name"`
						} `json:"function"`
					} `json:"tool_calls"`
				} `json:"delta"`
			} `json:"choices"`
		}
		if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &chunk); err != nil {
			t.Fatalf("undecodable SSE frame %q: %v", line, err)
		}
		for _, choice := range chunk.Choices {
			out.WriteString(choice.Delta.Content)
			for _, tc := range choice.Delta.ToolCalls {
				toolNames = append(toolNames, tc.Function.Name)
			}
		}
	}
	return out.String(), toolNames
}

// TestSSEWireReplayLiftsOfferedCallWithoutDialectOnTheWire replays a fragmented
// upstream SSE turn through the full gateway handler. The offered call must arrive as a
// structured tool call, and no byte of its text-form dialect may appear in any content
// frame the client receives.
func TestSSEWireReplayLiftsOfferedCallWithoutDialectOnTheWire(t *testing.T) {
	up := httptest.NewServer(replaySSE(wireReplayContent))
	defer up.Close()
	// Open admission (the going-forward default): the strict legacy fixture refuses an
	// unknown write footprint before the offered call can reach the wire.
	srv := newTestServerWithConfig(t, Config{EngineID: "test", Model: "test-model", VDSO: true})
	srv.planner = agent.NewHTTPPlanner(up.URL, "model", "")
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	body := `{"model":"model","stream":true,"messages":[{"role":"user","content":"inspect"}],"tools":[{"type":"function","function":{"name":"allowRead","parameters":{"type":"object"}}}]}`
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

	content, toolNames := wireFrames(t, raw)
	for _, marker := range append(append([]string{}, delimitedToolCallTags...), `"arguments"`) {
		if strings.Contains(content, marker) {
			t.Fatalf("dialect marker %q reached the wire content: %q", marker, content)
		}
	}
	if len(toolNames) != 1 || toolNames[0] != "allowRead" {
		t.Fatalf("tool_calls on the wire = %v, want [allowRead]; body=%s", toolNames, raw)
	}
	if want := "Checking the file now.  Done."; strings.TrimSpace(content) != want {
		t.Fatalf("wire content = %q, want %q", content, want)
	}
}

// TestSSEWireReplayUnofferedCallNeverLeaksDialect replays the same fragmented turn with
// no tool offered. The refused call's markup and arguments must not reach the wire, and
// no structured tool call may be emitted.
func TestSSEWireReplayUnofferedCallNeverLeaksDialect(t *testing.T) {
	up := httptest.NewServer(replaySSE(wireReplayContent))
	defer up.Close()
	srv := newTestServer(t)
	srv.planner = agent.NewHTTPPlanner(up.URL, "model", "")
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	body := `{"model":"model","stream":true,"messages":[{"role":"user","content":"inspect"}],"tools":[{"type":"function","function":{"name":"Bash","parameters":{"type":"object"}}}]}`
	resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	content, toolNames := wireFrames(t, raw)
	if len(toolNames) != 0 {
		t.Fatalf("unoffered call escaped as tool_calls %v", toolNames)
	}
	for _, marker := range append(append([]string{}, delimitedToolCallTags...), `"arguments"`, `"path"`) {
		if strings.Contains(content, marker) {
			t.Fatalf("refused call marker %q leaked: %q", marker, content)
		}
	}
}
