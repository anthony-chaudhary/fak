package gateway

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/adjudicator"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/cachemeta"
	"github.com/anthony-chaudhary/fak/internal/policy"
	"github.com/anthony-chaudhary/fak/pkg/deadlineadmit"
)

func TestTaskHeaderPassthroughDepthAndPrefixReuse(t *testing.T) {
	cases := []struct {
		name      string
		headers   map[string]string
		wantDepth int
		wantSess  string
	}{
		{
			name:      "task id only",
			headers:   map[string]string{TaskIDHeader: "task-1"},
			wantDepth: 0,
			wantSess:  "task-1",
		},
		{
			name:      "parent task implies depth 1 and groups prefix reuse",
			headers:   map[string]string{TaskIDHeader: "task-1-child", ParentTaskHeader: "task-1", "X-Trace-Id": "trace-9"},
			wantDepth: 1,
			wantSess:  "task-1",
		},
		{
			name:      "explicit session id and depth take precedence",
			headers:   map[string]string{"X-Fak-Session-Id": "sess-9", SessionDepthHeader: "2", TaskIDHeader: "task-1-child", ParentTaskHeader: "task-1"},
			wantDepth: 2,
			wantSess:  "sess-9",
		},
		{
			name:      "trace id fallback when task and session headers absent",
			headers:   map[string]string{"X-Trace-Id": "trace-only"},
			wantDepth: 0,
			wantSess:  "trace-only",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodPost, "/v1/messages", nil)
			for k, v := range tc.headers {
				req.Header.Set(k, v)
			}
			if got := sessionDepthFromRequest(req); got != tc.wantDepth {
				t.Fatalf("sessionDepthFromRequest = %d, want %d", got, tc.wantDepth)
			}
			if got := harnessSessionID(req); got != tc.wantSess {
				t.Fatalf("harnessSessionID = %q, want %q", got, tc.wantSess)
			}
		})
	}
}

func TestTaskHeaderPassthroughServedBoundary(t *testing.T) {
	inKernelMeta := func(prompt, cached int) *cachemeta.Entry {
		entry := cachemeta.FromProviderCache(cachemeta.ProviderCache{
			Provider:     inKernelProducer,
			ModelID:      "claude-local",
			PromptTokens: int64(prompt),
			CachedTokens: int64(cached),
		})
		return &entry
	}

	planner := &scriptedAnthropicSubagentPlanner{
		turns: []*agent.Completion{
			{
				Model: "claude-local",
				Message: agent.Message{
					Role: agent.RoleAssistant,
					ToolCalls: []agent.ToolCall{
						{ID: "toolu_spawn_1", Type: "function", Function: agent.Func{Name: "task", Arguments: `{"prompt":"leaf"}`}},
					},
				},
				FinishReason:  "tool_calls",
				ProviderCache: inKernelMeta(100, 0),
				Usage:         agent.Usage{PromptTokens: 20, CompletionTokens: 15, CacheCreationInputTokens: 80},
			},
			{
				Model: "claude-local",
				Message: agent.Message{
					Role: agent.RoleAssistant,
					ToolCalls: []agent.ToolCall{
						{ID: "toolu_nested_spawn", Type: "function", Function: agent.Func{Name: "task", Arguments: `{}`}},
						{ID: "toolu_read_1", Type: "function", Function: agent.Func{Name: "fak_read", Arguments: `{"path":"README.md"}`}},
					},
				},
				FinishReason:  "tool_calls",
				ProviderCache: inKernelMeta(90, 70),
				Usage:         agent.Usage{PromptTokens: 20, CompletionTokens: 10, CacheReadInputTokens: 70},
			},
		},
	}

	rt := policy.Runtime{
		SubagentDepth: &policy.SubagentDepthRule{MaxDepth: 1},
		Adjudicator:   adjudicator.Policy{Allow: map[string]bool{"task": true, "fak_read": true}},
	}
	registerTestAdjudicator(t, 0, adjudicator.New(rt.Adjudicator))
	srv, err := New(Config{EngineID: "mock", Model: "claude-local", PolicyRuntime: &rt})
	if err != nil {
		t.Fatalf("New server: %v", err)
	}
	t.Cleanup(srv.Close)
	srv.planner = planner

	h := srv.Handler()
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			r = r.WithContext(WithPrincipal(r.Context(), "tenant-task"))
		}
		h.ServeHTTP(w, r)
	}))
	t.Cleanup(ts.Close)

	postMsg := func(body string, headers map[string]string) anthropicMessageResponse {
		t.Helper()
		req, err := http.NewRequest(http.MethodPost, ts.URL+"/v1/messages", bytes.NewBufferString(body))
		if err != nil {
			t.Fatal(err)
		}
		req.Header.Set("Content-Type", "application/json")
		for k, v := range headers {
			req.Header.Set(k, v)
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("POST /v1/messages: %v", err)
		}
		raw, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("POST /v1/messages status=%d body=%s", resp.StatusCode, raw)
		}
		var out anthropicMessageResponse
		if err := json.Unmarshal(raw, &out); err != nil {
			t.Fatalf("decode response: %v", err)
		}
		return out
	}

	const toolsJSON = `[{"name":"task","input_schema":{"type":"object"}},{"name":"fak_read","input_schema":{"type":"object"}}]`
	_ = postMsg(`{"model":"claude-local","max_tokens":128,"system":"shared instructions","messages":[{"role":"user","content":"root task"}],"tools":`+toolsJSON+`}`, map[string]string{
		TaskIDHeader: "task-42",
	})

	turn2 := postMsg(`{"model":"claude-local","max_tokens":128,"system":"shared instructions","messages":[{"role":"user","content":"child task"}],"tools":`+toolsJSON+`}`, map[string]string{
		TaskIDHeader:     "task-42-child",
		ParentTaskHeader: "task-42",
	})

	var sawDepthRefusal, sawRead bool
	for _, b := range turn2.Content {
		if b.Type == "tool_use" && b.Name == "task" {
			t.Fatalf("child task at depth 1 allowed nested task spawn")
		}
		if b.Type == "tool_use" && b.Name == "fak_read" {
			sawRead = true
		}
	}
	if !sawRead {
		t.Fatalf("child task dropped allowed fak_read")
	}
	if turn2.Fak == nil {
		t.Fatalf("child task missing fak extension")
	}
	for _, adj := range turn2.Fak.Adjudications {
		if adj.Tool == "task" && !adj.Admitted && adj.Verdict.Kind == "DENY" && adj.Verdict.Reason == ReasonSubagentDepthExceeded {
			sawDepthRefusal = true
		}
	}
	if !sawDepthRefusal {
		t.Fatalf("child task missing DENY/%s adjudication: %+v", ReasonSubagentDepthExceeded, turn2.Fak.Adjudications)
	}

	mResp, err := http.Get(ts.URL + "/metrics")
	if err != nil {
		t.Fatal(err)
	}
	metricsBody, _ := io.ReadAll(mResp.Body)
	_ = mResp.Body.Close()
	if mResp.StatusCode != http.StatusOK {
		t.Fatalf("GET /metrics status=%d", mResp.StatusCode)
	}
	lines := map[string]bool{}
	for _, l := range strings.Split(string(metricsBody), "\n") {
		lines[strings.TrimSpace(l)] = true
	}
	for _, want := range []string{
		`fak_gateway_kv_prefix_reused_tokens_by_origin_total{origin="cross_session"} 70`,
		`fak_gateway_kv_prefix_cross_agent_coordinators 1`,
		`fak_gateway_kv_prefix_cross_agent_subagent_turns 1`,
		`fak_gateway_kv_prefix_cross_agent_shared_tokens 70`,
	} {
		if !lines[want] {
			t.Fatalf("/metrics missing %q", want)
		}
	}

	tsDeadline := httptest.NewServer(saturatedDeadlineServer(t).Handler())
	defer tsDeadline.Close()
	resp := postDeadlineChat(t, tsDeadline, map[string]string{
		deadlineadmit.HeaderFakTaskDeadlineMs: "300000",
	})
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("task deadline status = %d, want 503", resp.StatusCode)
	}
	if got := resp.Header.Get(deadlineadmit.HeaderReject); got != string(deadlineadmit.ReasonDeadlineInfeasible) {
		t.Fatalf("%s = %q, want %q", deadlineadmit.HeaderReject, got, deadlineadmit.ReasonDeadlineInfeasible)
	}
}
