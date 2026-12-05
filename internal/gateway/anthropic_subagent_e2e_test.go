package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/adjudicator"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/cachemeta"
	"github.com/anthony-chaudhary/fak/internal/policy"
)

type scriptedAnthropicSubagentPlanner struct {
	mu       sync.Mutex
	turns    []*agent.Completion
	messages [][]agent.Message
}

func (p *scriptedAnthropicSubagentPlanner) Model() string { return "claude-local" }

func (p *scriptedAnthropicSubagentPlanner) Complete(_ context.Context, msgs []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	copied := append([]agent.Message(nil), msgs...)
	p.messages = append(p.messages, copied)
	comp := p.turns[0]
	p.turns = p.turns[1:]
	return comp, nil
}

// TestAnthropicMessagesSubagentDepthFoldAndPrefixReuseE2E is the E2E HTTP witness on
// /v1/messages proving four mechanisms hold together under varying Claude Code
// x-anthropic-billing-header system blocks:
//  1. Coordinator (depth 0) spawns a subagent tool call and warms the cache.
//  2. Subagent (depth 1 via X-Fak-Session-Depth) reuses the coordinator's prefix via
//     Usage.CacheReadInputTokens (cross_session + crossAgentReuseLedger) while its
//     nested spawn is refused by SubagentDepthRule (SUBAGENT_DEPTH_EXCEEDED) and its
//     read call is allowed.
//  3. Coordinator turn 2 (with a fresh billing header) keeps the same conversationKey
//     (same_session reuse) and has an unwitnessed subagent done-claim folded as
//     RESIDUAL / LOOP_DONE_UNWITNESSED by subagentDoneVerdict.
//  4. Coordinator turn 3 with a witnessed subagent result (commit marker) folds clean.
//
// fak-test:runtime fast est=2s
func TestAnthropicMessagesSubagentDepthFoldAndPrefixReuseE2E(t *testing.T) {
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
			// Turn 1: coordinator (depth 0) cold cache write, spawns "task".
			{
				Model: "claude-local",
				Message: agent.Message{
					Role: agent.RoleAssistant,
					ToolCalls: []agent.ToolCall{
						{ID: "toolu_spawn_1", Type: "function", Function: agent.Func{Name: "task", Arguments: `{"prompt":"fix bug"}`}},
					},
				},
				FinishReason:  "tool_calls",
				ProviderCache: inKernelMeta(100, 0),
				Usage: agent.Usage{
					PromptTokens:             20,
					CompletionTokens:         15,
					CacheCreationInputTokens: 80,
				},
			},
			// Turn 2: subagent (depth 1) reuses 70 tokens via CacheReadInputTokens only;
			// proposes nested "task" (must be refused) and "fak_read" (must be allowed).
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
				Usage: agent.Usage{
					PromptTokens:         20,
					CompletionTokens:     10,
					CacheReadInputTokens: 70,
				},
			},
			// Turn 3: coordinator folds unwitnessed subagent result; 110 tokens reused
			// from its own Turn 1 footprint (115) -> same_session.
			{
				Model: "claude-local",
				Message: agent.Message{
					Role:    agent.RoleAssistant,
					Content: "checking unwitnessed child report",
				},
				FinishReason:  "stop",
				ProviderCache: inKernelMeta(140, 110),
				Usage: agent.Usage{
					PromptTokens:         30,
					CompletionTokens:     10,
					CacheReadInputTokens: 110,
				},
			},
			// Turn 4: coordinator folds witnessed subagent result (commit marker).
			{
				Model: "claude-local",
				Message: agent.Message{
					Role:    agent.RoleAssistant,
					Content: "child commit verified",
				},
				FinishReason:  "stop",
				ProviderCache: inKernelMeta(150, 120),
				Usage: agent.Usage{
					PromptTokens:         30,
					CompletionTokens:     10,
					CacheReadInputTokens: 120,
				},
			},
		},
	}

	rt := policy.Runtime{
		SubagentDepth: &policy.SubagentDepthRule{MaxDepth: 1},
		Adjudicator: adjudicator.Policy{
			Allow: map[string]bool{"task": true, "fak_read": true},
		},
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
			r = r.WithContext(WithPrincipal(r.Context(), "tenant-anthropic"))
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
			t.Fatalf("decode response: %v (raw=%s)", err, raw)
		}
		return out
	}

	const toolsJSON = `[{"name":"task","input_schema":{"type":"object"}},{"name":"fak_read","input_schema":{"type":"object"}}]`
	const sessionID = "launch-anthropic-e2e"

	// Turn 1: coordinator (depth 0, billing header A).
	turn1 := postMsg(`{
		"model":"claude-local",
		"max_tokens":128,
		"system":[
			{"type":"text","text":"x-anthropic-billing-header: cc_version=2.1.37.a1b; cc_entrypoint=cli; cch=0f3e2;"},
			{"type":"text","text":"shared repo instructions"}
		],
		"messages":[{"role":"user","content":"coordinate the fix"}],
		"tools":`+toolsJSON+`
	}`, map[string]string{"X-Fak-Session-Id": sessionID})

	if turn1.Usage.CacheCreationInputTokens != 80 {
		t.Fatalf("turn1 cache_creation_input_tokens = %d, want 80", turn1.Usage.CacheCreationInputTokens)
	}
	hasToolUse := func(blocks []agent.AnthropicBlockOut, name string) bool {
		for _, b := range blocks {
			if b.Type == "tool_use" && b.Name == name {
				return true
			}
		}
		return false
	}
	if !hasToolUse(turn1.Content, "task") {
		t.Fatalf("turn1 (depth 0) dropped root task spawn: content=%+v", turn1.Content)
	}

	// Turn 2: subagent (depth 1, billing header B).
	turn2 := postMsg(`{
		"model":"claude-local",
		"max_tokens":128,
		"system":[
			{"type":"text","text":"x-anthropic-billing-header: cc_version=2.1.37.9zz; cc_entrypoint=sdk-ts; cch=77aa1;"},
			{"type":"text","text":"shared repo instructions"}
		],
		"messages":[{"role":"user","content":"subagent leaf task"}],
		"tools":`+toolsJSON+`
	}`, map[string]string{
		"X-Fak-Session-Id":  sessionID,
		SessionDepthHeader:  "1",
		ParentSessionHeader: sessionID,
	})

	if turn2.Usage.CacheReadInputTokens != 70 {
		t.Fatalf("turn2 cache_read_input_tokens = %d, want 70", turn2.Usage.CacheReadInputTokens)
	}
	if hasToolUse(turn2.Content, "task") {
		t.Fatalf("turn2 (depth 1) allowed nested task spawn despite MaxDepth=1: content=%+v", turn2.Content)
	}
	if !hasToolUse(turn2.Content, "fak_read") {
		t.Fatalf("turn2 (depth 1) dropped allowed fak_read: content=%+v", turn2.Content)
	}
	if turn2.Fak == nil {
		t.Fatalf("turn2 missing fak extension for depth refusal")
	}
	var sawDepthRefusal bool
	for _, adj := range turn2.Fak.Adjudications {
		if adj.Tool == "task" && !adj.Admitted && adj.Verdict.Kind == "DENY" && adj.Verdict.Reason == ReasonSubagentDepthExceeded {
			sawDepthRefusal = true
		}
	}
	if !sawDepthRefusal {
		t.Fatalf("turn2 missing DENY/%s adjudication for task: %+v", ReasonSubagentDepthExceeded, turn2.Fak.Adjudications)
	}

	// Turn 3: coordinator folds unwitnessed subagent completion claim (billing header C).
	turn3 := postMsg(`{
		"model":"claude-local",
		"max_tokens":128,
		"system":[
			{"type":"text","text":"x-anthropic-billing-header: cc_version=2.1.37.c3d; cc_entrypoint=cli; cch=99ff0;"},
			{"type":"text","text":"shared repo instructions"}
		],
		"messages":[
			{"role":"user","content":"coordinate the fix"},
			{"role":"assistant","content":[{"type":"tool_use","id":"toolu_spawn_1","name":"task","input":{"prompt":"fix bug"}}]},
			{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_spawn_1","content":"I shipped the fix and completed the task."}]}
		],
		"tools":`+toolsJSON+`
	}`, map[string]string{"X-Fak-Session-Id": sessionID})

	if turn3.Fak == nil || len(turn3.Fak.ResultAdmissions) != 1 {
		t.Fatalf("turn3 result_admissions = %+v, want 1 demoted admission", turn3.Fak)
	}
	ra3 := turn3.Fak.ResultAdmissions[0]
	if ra3.Verdict.Kind != "RESIDUAL" || ra3.Verdict.Reason != ReasonLoopBodyUnwitnessed || ra3.Verdict.By != subagentFoldBy {
		t.Fatalf("turn3 unwitnessed fold verdict = %+v, want RESIDUAL/%s by %s",
			ra3.Verdict, ReasonLoopBodyUnwitnessed, subagentFoldBy)
	}

	// Check /metrics and crossAgentReuseLedger after Turn 3:
	// - Turn 1: cold (100 resident prompt, 0 matched)
	// - Turn 2: cross_session (90 resident prompt, 70 matched via CacheReadInputTokens)
	// - Turn 3: same_session (140 resident prompt, 110 matched via CacheReadInputTokens)
	// Varying x-anthropic-billing-header blocks must NOT split Turn 1 and Turn 3 into
	// different conversationKeys.
	resp, err := http.Get(ts.URL + "/metrics")
	if err != nil {
		t.Fatal(err)
	}
	metricsBody, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /metrics status=%d", resp.StatusCode)
	}
	lines := map[string]bool{}
	for _, l := range strings.Split(string(metricsBody), "\n") {
		lines[strings.TrimSpace(l)] = true
	}
	for _, want := range []string{
		`fak_gateway_kv_prefix_reused_tokens_by_origin_total{origin="same_session"} 110`,
		`fak_gateway_kv_prefix_reused_tokens_by_origin_total{origin="cross_session"} 70`,
		`fak_gateway_kv_prefix_turns_by_origin_total{origin="cold"} 1`,
		`fak_gateway_kv_prefix_turns_by_origin_total{origin="cross_session"} 1`,
		`fak_gateway_kv_prefix_turns_by_origin_total{origin="same_session"} 1`,
		`fak_gateway_kv_prefix_cross_agent_coordinators 1`,
		`fak_gateway_kv_prefix_cross_agent_subagent_turns 1`,
		`fak_gateway_kv_prefix_cross_agent_shared_tokens 70`,
		`fak_gateway_kv_prefix_cross_agent_prompt_tokens 90`,
	} {
		if !lines[want] {
			t.Errorf("/metrics missing sample %q", want)
		}
	}

	// Turn 4: coordinator folds a WITNESSED subagent completion claim (git commit marker).
	turn4 := postMsg(`{
		"model":"claude-local",
		"max_tokens":128,
		"system":[
			{"type":"text","text":"x-anthropic-billing-header: cc_version=2.1.37.d4e; cc_entrypoint=cli; cch=aa112;"},
			{"type":"text","text":"shared repo instructions"}
		],
		"messages":[
			{"role":"user","content":"coordinate the fix"},
			{"role":"assistant","content":[{"type":"tool_use","id":"toolu_spawn_2","name":"task","input":{"prompt":"fix bug"}}]},
			{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_spawn_2","content":"I shipped the fix in [main 809c5339] fix(gateway): attribute cache_read_input_tokens."}]}
		],
		"tools":`+toolsJSON+`
	}`, map[string]string{"X-Fak-Session-Id": sessionID})

	if turn4.Fak != nil {
		for _, ra := range turn4.Fak.ResultAdmissions {
			if ra.Verdict.Reason == ReasonLoopBodyUnwitnessed {
				t.Fatalf("turn4 witnessed fold was unexpectedly demoted: %+v", ra)
			}
		}
	}

	// Verify billing-header stripping reached the planner on every turn.
	planner.mu.Lock()
	defer planner.mu.Unlock()
	if len(planner.messages) != 4 {
		t.Fatalf("planner saw %d turns, want 4", len(planner.messages))
	}
	for i, msgs := range planner.messages {
		if len(msgs) == 0 || msgs[0].Role != agent.RoleSystem {
			t.Fatalf("turn %d missing leading system message: %+v", i+1, msgs)
		}
		if strings.Contains(msgs[0].Content, agent.AnthropicBillingHeaderPrefix) {
			t.Fatalf("turn %d leaked billing header into decoded system prompt: %q", i+1, msgs[0].Content)
		}
	}
}
