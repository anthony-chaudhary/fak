package gateway

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/macobs"
)

type holdbackStreamPlanner struct {
	text string
}

func (p *holdbackStreamPlanner) Model() string { return "claude-test" }

func (p *holdbackStreamPlanner) Complete(_ context.Context, _ []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	return &agent.Completion{
		Message:      agent.Message{Role: agent.RoleAssistant, Content: p.text},
		FinishReason: "stop",
		Usage:        agent.Usage{PromptTokens: 2, CompletionTokens: 1, TotalTokens: 3},
	}, nil
}

func (p *holdbackStreamPlanner) StreamingSupported() bool { return true }

func (p *holdbackStreamPlanner) CompleteStream(_ context.Context, sink agent.StreamSink, _ []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	if err := sink(p.text); err != nil {
		return nil, err
	}
	return &agent.Completion{
		Message:      agent.Message{Role: agent.RoleAssistant, Content: p.text},
		FinishReason: "stop",
		Usage:        agent.Usage{PromptTokens: 2, CompletionTokens: 1, TotalTokens: 3},
	}, nil
}

func newCapacityOneMemoryGovernor() *macobs.MemoryGovernor {
	cfg := macobs.HeadroomConfig{
		Layers:              1,
		KVHeads:             1,
		HeadDim:             1,
		KVBytesPerElement:   2,
		PrivateTailTokens:   100,
		SharedPrefixTokens:  100,
		RecurrentStateBytes: 100,
	}
	return macobs.NewMemoryGovernor(macobs.HardwareTelemetry{}, cfg, macobs.WithGovernorCeilingBytes(1000))
}

func TestHotPathNext100Bug13_GeminiReleasesMemoryGovernorSlot(t *testing.T) {
	srv := newTestServer(t)
	srv.planner = stubPlanner{comp: &agent.Completion{
		Message:      agent.Message{Role: agent.RoleAssistant, Content: "ok"},
		FinishReason: "stop",
		Usage:        agent.Usage{PromptTokens: 2, CompletionTokens: 1, TotalTokens: 3},
	}}
	srv.SetMemoryGovernor(newCapacityOneMemoryGovernor())

	h := srv.Handler()
	for i := 0; i < 2; i++ {
		req := httptest.NewRequest(http.MethodPost, "/v1beta/models/test:generateContent", strings.NewReader(`{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}`))
		req.Header.Set("Content-Type", "application/json")
		rr := httptest.NewRecorder()
		h.ServeHTTP(rr, req)
		if rr.Code != http.StatusOK {
			t.Fatalf("request %d status = %d, want 200; body = %s", i+1, rr.Code, rr.Body.String())
		}
	}
}

func TestHotPathNext100Bug14_MessagesStreamPlannerFlushesHoldbackWhenTextNotOpen(t *testing.T) {
	srv := newTestServer(t)
	srv.planner = &holdbackStreamPlanner{text: "Hi"}

	body, err := json.Marshal(map[string]any{
		"model":          "claude-test",
		"max_tokens":     16,
		"stream":         true,
		"stop_sequences": []string{"STOP"},
		"messages": []map[string]any{
			{"role": "user", "content": "hi"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	req := httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(string(body)))
	req.Header.Set("Content-Type", "application/json")
	rr := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rr, req)
	if rr.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200; body = %s", rr.Code, rr.Body.String())
	}

	sse := rr.Body.String()
	if !strings.Contains(sse, `"text_delta"`) || !strings.Contains(sse, `"Hi"`) {
		t.Fatalf("SSE output missing flushed text_delta %q; got:\n%s", "Hi", sse)
	}
	if !strings.Contains(sse, `"message_stop"`) {
		t.Fatalf("SSE output missing message_stop; got:\n%s", sse)
	}
}
