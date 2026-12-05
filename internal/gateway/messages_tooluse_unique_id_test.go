package gateway

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func dupIDPlanner(turns *int) *scriptedPlannerFunc {
	return &scriptedPlannerFunc{
		completeFn: func(ctx context.Context, messages []agent.Message, tools []agent.ToolDef, opts ...agent.SampleOpt) (*agent.Completion, error) {
			*turns++
			return &agent.Completion{
				Message: agent.Message{Role: agent.RoleAssistant, ToolCalls: []agent.ToolCall{{
					ID:       "call_text_0",
					Type:     "function",
					Function: agent.Func{Name: "read_file", Arguments: `{"path":"file-` + string(rune('a'+*turns)) + `.go"}`},
				}}},
				FinishReason: "tool_calls",
			}, nil
		},
	}
}

func dupIDRequest(stream bool) []byte {
	raw, _ := json.Marshal(map[string]any{
		"model":      "qwen2.5-coder",
		"max_tokens": 512,
		"stream":     stream,
		"messages":   []map[string]any{{"role": "user", "content": "Read a file"}},
		"tools": []map[string]any{{
			"name":         "read_file",
			"input_schema": map[string]any{"type": "object"},
		}},
	})
	return raw
}

func sseToolUseIDs(t *testing.T, body io.Reader) []string {
	t.Helper()
	var ids []string
	sc := bufio.NewScanner(body)
	for sc.Scan() {
		line := sc.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		var ev struct {
			Type         string `json:"type"`
			ContentBlock struct {
				Type string `json:"type"`
				ID   string `json:"id"`
			} `json:"content_block"`
		}
		if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &ev); err != nil {
			continue
		}
		if ev.Type == "content_block_start" && ev.ContentBlock.Type == "tool_use" {
			ids = append(ids, ev.ContentBlock.ID)
		}
	}
	if err := sc.Err(); err != nil {
		t.Fatalf("scan SSE: %v", err)
	}
	return ids
}

func TestAnthropicMessagesToolUseIDsUniqueAcrossResponses(t *testing.T) {
	t.Run("non-streaming", func(t *testing.T) {
		srv := newQwenTestServer(t)
		turns := 0
		srv.planner = dupIDPlanner(&turns)
		ts := httptest.NewServer(srv.AnthropicMessagesHandler())
		defer ts.Close()

		var ids []string
		for i := 0; i < 2; i++ {
			resp, err := http.Post(ts.URL+"/v1/messages", "application/json", bytes.NewReader(dupIDRequest(false)))
			if err != nil {
				t.Fatalf("post %d: %v", i, err)
			}
			var msg anthropicMessageResponse
			if err := json.NewDecoder(resp.Body).Decode(&msg); err != nil {
				t.Fatalf("decode %d: %v", i, err)
			}
			resp.Body.Close()
			for _, b := range msg.Content {
				if b.Type == "tool_use" {
					ids = append(ids, b.ID)
				}
			}
		}
		if len(ids) != 2 || ids[0] == "" || ids[1] == "" {
			t.Fatalf("want one tool_use id per response, got %q", ids)
		}
		if ids[0] == ids[1] {
			t.Fatalf("tool_use id reused across responses: %q", ids)
		}
	})

	t.Run("streaming", func(t *testing.T) {
		srv := newQwenTestServer(t)
		turns := 0
		srv.planner = dupIDPlanner(&turns)
		ts := httptest.NewServer(srv.AnthropicMessagesHandler())
		defer ts.Close()

		var ids []string
		for i := 0; i < 2; i++ {
			resp, err := http.Post(ts.URL+"/v1/messages", "application/json", bytes.NewReader(dupIDRequest(true)))
			if err != nil {
				t.Fatalf("post %d: %v", i, err)
			}
			got := sseToolUseIDs(t, resp.Body)
			resp.Body.Close()
			if len(got) != 1 {
				t.Fatalf("response %d: want one tool_use content_block_start, got %q", i, got)
			}
			ids = append(ids, got[0])
		}
		if ids[0] == "" || ids[1] == "" {
			t.Fatalf("empty tool_use id: %q", ids)
		}
		if ids[0] == ids[1] {
			t.Fatalf("tool_use id reused across streamed responses: %q", ids)
		}
	})
}

func neutralTail(repeated string) []agent.Message {
	msgs := []agent.Message{{Role: agent.RoleUser, Content: "go"}}
	for i := 0; i < 5; i++ {
		msgs = append(msgs,
			agent.Message{Role: agent.RoleAssistant, Content: repeated},
			agent.Message{Role: agent.RoleUser, Content: "again"},
		)
	}
	return msgs
}

func TestRepetitionLoopSteerClaimsPolicyOnlyWithRefusalNote(t *testing.T) {
	t.Run("no refusal note in tail", func(t *testing.T) {
		steer := repetitionLoopSteer(neutralTail("Let me try that again."), "", "test-model")
		if steer == nil {
			t.Fatal("five identical turns must trip the steer")
		}
		text := steer.Blocks[0].Text
		if strings.Contains(text, "security policy") {
			t.Errorf("steer claims a policy block with no refusal in the tail: %q", text)
		}
		if !strings.Contains(text, "repeating myself") {
			t.Errorf("steer lost its corrective wording: %q", text)
		}
	})

	t.Run("kernel refusal note in tail", func(t *testing.T) {
		steer := repetitionLoopSteer(neutralTail("[fak] Allowed next step for 1 refused tool call(s): Write (DEFAULT_DENY/TERMINAL)."), "", "test-model")
		if steer == nil {
			t.Fatal("refusal-echo tail must trip the steer")
		}
		if text := steer.Blocks[0].Text; !strings.Contains(text, "security policy") {
			t.Errorf("a real kernel refusal must still be named as a policy block: %q", text)
		}
	})
}
