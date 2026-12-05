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

	"github.com/anthony-chaudhary/fak/internal/agent"
)

type usageStreamPlanner struct{ content string }

func (p *usageStreamPlanner) Model() string { return "test-model" }

func (p *usageStreamPlanner) StreamingSupported() bool { return true }

func (p *usageStreamPlanner) Complete(_ context.Context, _ []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	return p.completion(), nil
}

func (p *usageStreamPlanner) CompleteStream(_ context.Context, sink agent.StreamSink, _ []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	for _, seg := range segmentContent(p.content) {
		if err := sink(seg); err != nil {
			return nil, err
		}
	}
	return p.completion(), nil
}

func (p *usageStreamPlanner) completion() *agent.Completion {
	return &agent.Completion{
		Message:      agent.Message{Role: agent.RoleAssistant, Content: p.content},
		FinishReason: "stop",
		Model:        "test-model",
		Usage:        agent.Usage{PromptTokens: 6, CompletionTokens: 4, TotalTokens: 10},
	}
}

type usageBufferedPlanner struct{ content string }

func (p *usageBufferedPlanner) Model() string { return "test-model" }

func (p *usageBufferedPlanner) Complete(_ context.Context, _ []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	return (&usageStreamPlanner{content: p.content}).completion(), nil
}

var (
	_ agent.Planner          = (*usageStreamPlanner)(nil)
	_ agent.StreamingPlanner = (*usageStreamPlanner)(nil)
	_ agent.Planner          = (*usageBufferedPlanner)(nil)
	_                        = (*usageBufferedPlanner)(nil)
)

func TestChatStreamIncludeUsageContract(t *testing.T) {
	const content = "usage contract witness"

	planners := []struct {
		name    string
		planner agent.Planner
	}{
		{"live", &usageStreamPlanner{content: content}},
		{"buffered", &usageBufferedPlanner{content: content}},
	}

	options := []struct {
		name          string
		set           bool
		includeUsage  bool
		wantUsageNull bool
	}{
		{"omitted", false, false, false},
		{"false", true, false, false},
		{"true", true, true, true},
	}

	for _, pl := range planners {
		for _, opt := range options {
			t.Run(pl.name+"/"+opt.name, func(t *testing.T) {
				raw, stat := driveChatStream(t, pl.planner, opt.set, opt.includeUsage)
				if stat != http.StatusOK {
					t.Fatalf("status = %d, want 200; body: %s", stat, raw)
				}
				assertChatStreamUsageContract(t, raw, content, opt.wantUsageNull)
			})
		}
	}
}

func driveChatStream(t *testing.T, planner agent.Planner, set, includeUsage bool) (string, int) {
	t.Helper()
	srv := newTestServer(t)
	srv.planner = planner
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)

	reqBody := map[string]any{
		"model":    "test-model",
		"messages": []map[string]string{{"role": "user", "content": "go"}},
		"stream":   true,
	}
	if set {
		reqBody["stream_options"] = map[string]any{"include_usage": includeUsage}
	}
	body, err := json.Marshal(reqBody)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatalf("POST: %v", err)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	if got := resp.Header.Get("Content-Type"); !strings.Contains(got, "text/event-stream") {
		t.Fatalf("content-type = %q, want text/event-stream", got)
	}
	return string(raw), resp.StatusCode
}

func assertChatStreamUsageContract(t *testing.T, raw, wantContent string, optedIn bool) {
	t.Helper()

	var (
		frames     []map[string]json.RawMessage
		typed      []ChatStreamResponse
		sawDone    bool
		rebuilt    strings.Builder
		finishAt   = -1
		usageOnly  = -1
		usageNulls int
	)
	for _, line := range strings.Split(raw, "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		data, ok := strings.CutPrefix(line, "data: ")
		if !ok {
			t.Fatalf("non-SSE line on the wire: %q", line)
		}
		if data == "[DONE]" {
			sawDone = true
			break
		}
		var frame map[string]json.RawMessage
		if err := json.Unmarshal([]byte(data), &frame); err != nil {
			t.Fatalf("decode SSE data %q: %v", data, err)
		}
		frames = append(frames, frame)

		var chunk ChatStreamResponse
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			t.Fatalf("decode SSE chunk %q: %v", data, err)
		}
		idx := len(frames) - 1
		typed = append(typed, chunk)

		usageKey, hasUsage := frame["usage"]
		if optedIn {
			if !hasUsage {
				t.Fatalf("opted-in chunk %d omitted the usage key; want it present (%s)", idx, data)
			}
			if string(usageKey) == "null" {
				usageNulls++
			}
		} else if hasUsage {
			t.Fatalf("non-opted chunk %d carried a usage key; want it omitted (%s)", idx, data)
		}

		if len(chunk.Choices) == 0 {
			if usageOnly != -1 {
				t.Fatalf("more than one empty-choices frame (first at %d, again at %d)", usageOnly, idx)
			}
			usageOnly = idx
			if string(usageKey) == "null" || !hasUsage {
				t.Fatalf("usage-only frame %d must carry the usage object, got %s", idx, data)
			}
			if chunk.Usage == nil || chunk.Usage.TotalTokens != 10 {
				t.Fatalf("usage-only frame %d usage = %+v, want total_tokens 10", idx, chunk.Usage)
			}
			continue
		}

		rebuilt.WriteString(chunk.Choices[0].Delta.Content)
		if chunk.Choices[0].FinishReason != nil {
			if finishAt != -1 {
				t.Fatalf("more than one finish-bearing chunk (first at %d, again at %d)", finishAt, idx)
			}
			finishAt = idx
			if *chunk.Choices[0].FinishReason != "stop" {
				t.Fatalf("finish_reason = %q, want stop", *chunk.Choices[0].FinishReason)
			}
		}
	}

	if !sawDone {
		t.Fatalf("stream never terminated with [DONE]: %s", raw)
	}
	if finishAt == -1 {
		t.Fatalf("no finish-bearing chunk in the stream: %s", raw)
	}
	if got := rebuilt.String(); got != wantContent {
		t.Fatalf("reassembled content = %q, want %q", got, wantContent)
	}

	if !optedIn {
		if usageOnly != -1 {
			t.Fatalf("non-opted stream emitted a usage-only frame at %d: %s", usageOnly, raw)
		}
		if usageNulls != 0 {
			t.Fatalf("non-opted stream nulled usage %d time(s): %s", usageNulls, raw)
		}
		return
	}

	if usageOnly == -1 {
		t.Fatalf("opted-in stream emitted no usage-only frame: %s", raw)
	}
	if usageOnly != finishAt+1 {
		t.Fatalf("usage-only frame at %d must immediately follow the finish frame at %d: %s", usageOnly, finishAt, raw)
	}
	if want := len(frames) - 1; usageNulls != want {
		t.Fatalf("opted-in stream nulled usage on %d chunk(s), want every non-usage chunk (%d): %s", usageNulls, want, raw)
	}
}
