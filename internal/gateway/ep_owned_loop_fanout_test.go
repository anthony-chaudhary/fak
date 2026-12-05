package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
)

type epOwnedLoopPlanner struct {
	mu             sync.Mutex
	calls          int
	withToolResult int
}

func (p *epOwnedLoopPlanner) Model() string { return "ep-owned-loop" }

func (p *epOwnedLoopPlanner) Complete(_ context.Context, messages []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	sawToolResult := false
	for _, m := range messages {
		if m.Role == agent.RoleTool {
			sawToolResult = true
			break
		}
	}
	p.mu.Lock()
	p.calls++
	if sawToolResult {
		p.withToolResult++
	}
	p.mu.Unlock()

	if sawToolResult {
		return &agent.Completion{
			Message:      agent.Message{Role: agent.RoleAssistant, Content: "Booked direct."},
			FinishReason: "stop",
			Usage:        agent.Usage{PromptTokens: 8, CompletionTokens: 3, TotalTokens: 11},
		}, nil
	}
	return &agent.Completion{
		Message: agent.Message{Role: agent.RoleAssistant, ToolCalls: []agent.ToolCall{{
			ID: "call_user", Type: "function",
			Function: agent.Func{Name: "get_user_details", Arguments: `{"user_id":"mia_li_3668"}`},
		}}},
		FinishReason: "tool_calls",
		Usage:        agent.Usage{PromptTokens: 6, CompletionTokens: 2, TotalTokens: 8},
	}, nil
}

func (p *epOwnedLoopPlanner) counts() (calls, withToolResult int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.calls, p.withToolResult
}

func TestAgentSessionsHandsNoOwnedLoopToTheRequestMirror(t *testing.T) {
	srv := newTestServer(t)
	agent.Configure()
	abi.RegisterRegionBackend(inlineBackend{})
	planner := &epOwnedLoopPlanner{}
	srv.planner = planner
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)

	calls := startRecordingFollowerRank(t)

	body, _ := json.Marshal(AgentSessionRequest{Goal: "Book me a direct flight.", MaxTurns: 4})
	resp, err := http.Post(ts.URL+"/v1/fak/agent/sessions", "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatalf("POST /v1/fak/agent/sessions: %v", err)
	}
	raw, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200; body=%s", resp.StatusCode, raw)
	}

	if got, withTool := planner.counts(); got != 2 || withTool != 1 {
		t.Fatalf("leader ran %d forward pass(es), %d of them after a tool result; want 2 and 1 (a two-turn governed session)", got, withTool)
	}

	select {
	case got := <-calls:
		t.Fatalf("a follower rank was handed the owned loop at %q — the request mirror's unit is one inbound body, so a follower on an owned-loop route runs its OWN N turns and executes the session's tool calls a second time; keep this route exempt and wire model.EPDecodeCoordinator (#4835) instead (#5532)", got.path)
	case <-time.After(time.Second):
	}
}

func TestNativeMessagesFanoutDoesNotDuplicateTheOwnedLoop(t *testing.T) {
	agent.Configure()
	abi.RegisterRegionBackend(inlineBackend{})

	planner := &epOwnedLoopPlanner{}
	srv, err := New(Config{EngineID: "localtools", Model: "test-model", VDSO: true, Native: true, NativeMaxTurns: 8})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(srv.Close)
	srv.planner = planner

	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)
	t.Setenv("FAK_EP_FANOUT_ADDRS", ts.URL)

	body, _ := json.Marshal(map[string]any{
		"model":      "test-model",
		"max_tokens": 256,
		"messages":   []map[string]string{{"role": "user", "content": "Book me a direct flight."}},
	})
	resp, err := http.Post(ts.URL+"/v1/messages", "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatalf("POST /v1/messages: %v", err)
	}
	raw, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200; body=%s", resp.StatusCode, raw)
	}
	var got anthropicMessageResponse
	if err := json.Unmarshal(raw, &got); err != nil {
		t.Fatalf("decode response: %v; body=%s", err, raw)
	}
	if got.Fak == nil || got.Fak.NativeArm == nil {
		t.Fatalf("response carried no fak.native_arm — the leader did not drive the owned loop, so this test asserts nothing; body=%s", raw)
	}

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if _, withTool := planner.counts(); withTool > 1 {
			calls, wt := planner.counts()
			t.Fatalf("a follower rank ran the owned loop too: %d forward passes and %d tool-result turns across the ranks, want 2 and 1 — configuring an EP follower multiplied the governed loop's tool dispatches by the world size (#5532)", calls, wt)
		}
		time.Sleep(20 * time.Millisecond)
	}
	if calls, wt := planner.counts(); calls != 2 || wt != 1 {
		t.Fatalf("planner served %d forward passes, %d after a tool result; want exactly the leader's 2 and 1", calls, wt)
	}
}
