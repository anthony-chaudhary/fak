package gateway

// subagent_depth_test.go — the #12631 witness: the depth-1 leaf subagent recursion
// cap is enforced at the gateway adjudication seam. A spawn-shaped tool proposed by
// a session whose child would exceed policy.SubagentDepthRule is refused with a
// structured SUBAGENT_DEPTH_EXCEEDED denial BEFORE any spend or backend forwarding.
//
// The tests drive the REAL adjudicateProposed seam and the REAL policy rule (not
// doubles), and assert the depth gate specifically (Reason == ReasonSubagentDepthExceeded)
// rather than the whole verdict, since the kernel may deny `task` for unrelated policy
// reasons.

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/adjudicator"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/engine"
	"github.com/anthony-chaudhary/fak/internal/policy"
	"github.com/anthony-chaudhary/fak/internal/vdso"
)

// depthServer builds a server whose subagent_depth cap is 1, wiring the same abi
// fixture chain other gateway tests use.
func depthServer(t *testing.T) *Server {
	t.Helper()
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("mock", engine.MockEngine)
	rt := policy.Runtime{SubagentDepth: &policy.SubagentDepthRule{MaxDepth: 1}}
	registerTestAdjudicator(t, 0, adjudicator.New(adjudicator.Policy{}))
	srv, err := New(Config{EngineID: "mock", Model: "fixture", PolicyRuntime: &rt})
	if err != nil {
		t.Fatalf("New server: %v", err)
	}
	t.Cleanup(srv.Close)
	return srv
}

func depthCall(id, tool string) agent.ToolCall {
	return agent.ToolCall{ID: id, Type: "function", Function: agent.Func{Name: tool, Arguments: `{}`}}
}

// TestGatewaySubagentDepthAdjudicationDepthZeroAllowsChild: a root coordinator
// (depth 0) may spawn a child under a cap of 1; the depth gate must not fire.
func TestGatewaySubagentDepthAdjudicationDepthZeroAllowsChild(t *testing.T) {
	srv := depthServer(t)
	ctx := WithSessionDepth(context.Background(), 0)
	_, adjs, _ := srv.adjudicateProposed(ctx, []agent.ToolCall{depthCall("c1", "task")}, "trace-depth0")
	if len(adjs) != 1 {
		t.Fatalf("adjs = %d, want 1", len(adjs))
	}
	if adjs[0].Verdict.Reason == ReasonSubagentDepthExceeded {
		t.Fatalf("depth-0 child was refused by the depth gate: %+v", adjs[0].Verdict)
	}
}

// TestGatewaySubagentDepthAdjudicationDepthOneRefusesChild: a depth-1 worker's child
// would be depth 2 > cap 1, so the spawn must be refused and dropped.
func TestGatewaySubagentDepthAdjudicationDepthOneRefusesChild(t *testing.T) {
	srv := depthServer(t)
	ctx := WithSessionDepth(context.Background(), 1)
	kept, adjs, dropped := srv.adjudicateProposed(ctx, []agent.ToolCall{depthCall("c1", "task")}, "trace-depth1")
	if len(kept) != 0 {
		t.Fatalf("kept = %d, want 0 (refused spawn must not reach the wire)", len(kept))
	}
	if dropped != 1 {
		t.Fatalf("dropped = %d, want 1", dropped)
	}
	if len(adjs) != 1 {
		t.Fatalf("adjs = %d, want 1", len(adjs))
	}
	v := adjs[0].Verdict
	if adjs[0].Admitted {
		t.Fatalf("refused spawn marked admitted: %+v", adjs[0])
	}
	if v.Kind != "DENY" || v.Reason != ReasonSubagentDepthExceeded {
		t.Fatalf("verdict = %+v, want DENY/%s", v, ReasonSubagentDepthExceeded)
	}
	if v.By != "subagent-depth-cap" {
		t.Fatalf("By = %q, want subagent-depth-cap", v.By)
	}
	if v.Detail["parent_depth"] != "1" || v.Detail["cap"] != "1" {
		t.Fatalf("Detail = %v, want parent_depth=1 cap=1", v.Detail)
	}
}

// TestGatewaySubagentDepthAdjudicationRefusalPayloadStructure: the refusal must be a
// RETRYABLE, inspectable per-tool denial, not a bare string.
func TestGatewaySubagentDepthAdjudicationRefusalPayloadStructure(t *testing.T) {
	srv := depthServer(t)
	ctx := WithSessionDepth(context.Background(), 1)
	_, adjs, _ := srv.adjudicateProposed(ctx, []agent.ToolCall{depthCall("c1", "task")}, "trace-payload")
	if len(adjs) != 1 || adjs[0].Verdict.Reason != ReasonSubagentDepthExceeded {
		t.Fatalf("adjs = %+v, want one SUBAGENT_DEPTH_EXCEEDED refusal", adjs)
	}
	v := adjs[0].Verdict
	if v.Disposition != "RETRYABLE" {
		t.Fatalf("Disposition = %q, want RETRYABLE", v.Disposition)
	}
	if len(v.Detail) == 0 {
		t.Fatalf("Detail is empty; refusal must be inspectable")
	}
	if _, ok := v.Detail["parent_depth"]; !ok {
		t.Fatalf("Detail missing parent_depth: %v", v.Detail)
	}
	if _, ok := v.Detail["cap"]; !ok {
		t.Fatalf("Detail missing cap: %v", v.Detail)
	}
}

// TestGatewaySubagentDepthAdjudicationNonSpawnToolUnaffected: the gate only fires on
// spawn-shaped tools; a normal tool at depth 5 is not refused for depth.
func TestGatewaySubagentDepthAdjudicationNonSpawnToolUnaffected(t *testing.T) {
	srv := depthServer(t)
	ctx := WithSessionDepth(context.Background(), 5)
	_, adjs, _ := srv.adjudicateProposed(ctx, []agent.ToolCall{depthCall("c1", "fak_read")}, "trace-nonspawn")
	if len(adjs) != 1 {
		t.Fatalf("adjs = %d, want 1", len(adjs))
	}
	if adjs[0].Verdict.Reason == ReasonSubagentDepthExceeded {
		t.Fatalf("non-spawn tool was refused by the depth gate: %+v", adjs[0].Verdict)
	}
}

// TestGatewaySubagentDepthAdjudicationSpawnShapes: every recognized spawn shape is
// refused at depth 1 under a cap of 1.
func TestGatewaySubagentDepthAdjudicationSpawnShapes(t *testing.T) {
	srv := depthServer(t)
	ctx := WithSessionDepth(context.Background(), 1)
	for _, tool := range []string{"task", "spawn_agent", "subagent", "dispatch", "task_spawn"} {
		_, adjs, _ := srv.adjudicateProposed(ctx, []agent.ToolCall{depthCall("c1", tool)}, "trace-shape-"+tool)
		if len(adjs) != 1 || adjs[0].Verdict.Reason != ReasonSubagentDepthExceeded {
			t.Fatalf("tool %q: verdict = %+v, want %s", tool, adjs, ReasonSubagentDepthExceeded)
		}
	}
}

// Admission distinguishes child creation from child inspection; the fold witness
// deliberately remains conservative for both families' unwitnessed done claims.
// fak-test:runtime fast est=100ms lane=default
func TestGatewaySubagentDepthAdjudicationOperationNames(t *testing.T) {
	srv := depthServer(t)
	ctx := WithSessionDepth(context.Background(), 1)
	for _, tc := range []struct {
		tool  string
		spawn bool
	}{
		{"Task", true},
		{"Agent", true},
		{"Workflow", true},
		{"subagent", true},
		{"dispatch", true},
		{"spawn", true},
		{"task_spawn", true},
		{"spawn_task", true},
		{"spawn_agent", true},
		{"spawn_subagent", true},
		{"agent_spawn", true},
		{"subagent_spawn", true},
		{"create_agent", true},
		{"create_subagent", true},
		{"functions.spawn_agent", true},
		{"agent.task_spawn", true},
		{"mcp__workers__spawn_agent", true},
		{"mcp:workers:create_subagent", true},
		{"get_worker.spawn_agent", true},
		{" TASK ", true},
		{"list_agents", false},
		{"get_task", false},
		{"get_subagent_result", false},
		{"search_dispatches", false},
		{"dispatching_help", false},
		{"task_wait", false},
		{"task_status", false},
		{"task_cancel", false},
		{"TaskCreate", false},
		{"TaskGet", false},
		{"wait_agent", false},
		{"close_agent", false},
		{"respawn_status", false},
		{"functions.get_task", false},
		{"mcp__agents__get_config", false},
		{"mcp:tasks:get_config", false},
		{"agents.get_config", false},
	} {
		t.Run(tc.tool, func(t *testing.T) {
			kept, adjs, dropped := srv.adjudicateProposed(ctx, []agent.ToolCall{depthCall("op", tc.tool)}, "depth-operation-"+tc.tool)
			if len(adjs) != 1 {
				t.Fatalf("adjudications = %+v, want one", adjs)
			}
			v := adjs[0].Verdict
			if refused := v.Reason == ReasonSubagentDepthExceeded; refused != tc.spawn {
				t.Fatalf("depth refusal = %v, want %v; verdict = %+v", refused, tc.spawn, v)
			}
			if tc.spawn && (len(kept) != 0 || dropped != 1 || adjs[0].Admitted || v.Kind != "DENY" || v.Disposition != "RETRYABLE") {
				t.Fatalf("spawn escaped depth admission: kept=%v dropped=%d adjudication=%+v", kept, dropped, adjs[0])
			}
		})
	}
	if _, tainted := subagentDoneVerdict("list_agents", "I shipped the change.", WireVerdict{Kind: "ALLOW"}); !tainted {
		t.Fatal("the conservative fold witness must still taint an unbacked look-alike claim")
	}
	// A policy-backed single-underscore alias must retain the same classification
	// as buildCall. An explicitly declared get_task is not an alias for task.
	srv.SetPolicyRuntime(&policy.Runtime{
		SubagentDepth: &policy.SubagentDepthRule{MaxDepth: 1},
		Adjudicator: adjudicator.Policy{Allow: map[string]bool{
			"task": true, "spawn_agent": true, "get_task": true,
		}},
	})
	for tool, want := range map[string]bool{"worker_task": true, "get_spawn_agent": true, "get_task": false} {
		if verdict, refused := srv.subagentDepthRefusal(ctx, tool); refused != want {
			t.Errorf("policy alias %q: depth refusal=%v, want %v; verdict=%+v", tool, refused, want, verdict)
		}
	}
}

// Exercise a real vDSO hit rather than only the served path's miss fall-through.
// A read-shaped namespace must not hide a spawn, but an actual read stays usable
// at the cap. Warming uses the fixture echo engine, never a child-task executor.
// fak-test:runtime fast est=100ms lane=default
func TestGatewaySubagentDepthAdjudicationServedOperationNames(t *testing.T) {
	installEmptyTestLeaseAuthority(t)
	for _, tc := range []struct {
		tool  string
		spawn bool
	}{
		{"list_agents", false},
		{"get_task", false},
		{"get_worker.spawn_agent", true},
		{"get_spawn_agent", true},
	} {
		t.Run(tc.tool, func(t *testing.T) {
			srv, _ := newSharingServer(t, vdso.Global)
			srv.SetPolicyRuntime(&policy.Runtime{
				SubagentDepth: &policy.SubagentDepthRule{MaxDepth: 1},
				Adjudicator:   adjudicator.Policy{Allow: map[string]bool{"spawn_agent": true}},
			})
			const args = `{}`
			warmServedRead(t, srv, tc.tool, args)
			ctx := WithSessionDepth(context.Background(), 1)
			call, err := srv.buildCall(ctx, tc.tool, args, true, "", "served-depth")
			if err != nil {
				t.Fatal(err)
			}
			if result, hit, _ := fastPathLookupReceipt(ctx, call); !hit || result == nil {
				t.Fatal("fixture must have a real vDSO hit before testing depth admission")
			}
			before := srv.k.Counters().EngineCalls
			if tc.spawn {
				rootKept, rootAdjs, rootDropped, rootText, rootHits := srv.adjudicateProposedServed(context.Background(), []agent.ToolCall{depthCall("root-op", tc.tool)}, "served-root")
				if len(rootKept) != 1 || len(rootAdjs) != 1 || !rootAdjs[0].Admitted || rootDropped != 0 || rootText != "" || rootHits != 0 {
					t.Fatalf("root spawn must reach ordinary adjudication: kept=%v adjudications=%+v dropped=%d text=%q hits=%d", rootKept, rootAdjs, rootDropped, rootText, rootHits)
				}
			}
			kept, adjs, dropped, text, hits := srv.adjudicateProposedServed(ctx, []agent.ToolCall{depthCall("served-op", tc.tool)}, "served-depth")
			if len(adjs) != 1 || len(kept) != 0 {
				t.Fatalf("kept=%v adjudications=%+v, want exactly one resolved call", kept, adjs)
			}
			if tc.spawn {
				if hits != 0 || text != "" || dropped != 1 || adjs[0].Admitted || adjs[0].Verdict.Reason != ReasonSubagentDepthExceeded {
					t.Fatalf("cached spawn escaped depth admission: hits=%d text=%q dropped=%d adjudication=%+v", hits, text, dropped, adjs[0])
				}
			} else if hits != 1 || text == "" || dropped != 0 || !adjs[0].Admitted || adjs[0].Verdict.Reason != "SERVED_INLINE" {
				t.Fatalf("cached read refused at cap: hits=%d text=%q dropped=%d adjudication=%+v", hits, text, dropped, adjs[0])
			}
			if after := srv.k.Counters().EngineCalls; after != before {
				t.Fatalf("admission dispatched the fixture engine: calls %d -> %d", before, after)
			}
		})
	}
}

// TestSessionDepthFromRequest verifies header extraction precedence and monotonic
// context preservation at the HTTP boundary (#14534).
// fak-test:runtime fast est=50ms lane=default
func TestSessionDepthFromRequest(t *testing.T) {
	if got := sessionDepthFromRequest(nil); got != 0 {
		t.Fatalf("nil request depth = %d, want 0", got)
	}
	for _, tc := range []struct {
		name   string
		depth  string
		parent string
		want   int
	}{
		{name: "no_headers", want: 0},
		{name: "explicit_zero", depth: "0", want: 0},
		{name: "explicit_one", depth: "1", want: 1},
		{name: "explicit_whitespace", depth: "  3 ", want: 3},
		{name: "parent_fallback", parent: "sess-root-42", want: 1},
		{name: "explicit_overrides_parent", depth: "2", parent: "sess-child-1", want: 2},
		{name: "negative_ignored_no_parent", depth: "-1", want: 0},
		{name: "negative_falls_back_to_parent", depth: "-1", parent: "sess-root", want: 1},
		{name: "malformed_falls_back_to_parent", depth: "abc", parent: "sess-root", want: 1},
		{name: "whitespace_parent_ignored", parent: "   ", want: 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
			if tc.depth != "" {
				req.Header.Set(SessionDepthHeader, tc.depth)
			}
			if tc.parent != "" {
				req.Header.Set(ParentSessionHeader, tc.parent)
			}
			if got := sessionDepthFromRequest(req); got != tc.want {
				t.Fatalf("sessionDepthFromRequest() = %d, want %d", got, tc.want)
			}
		})
	}

	preStamped := WithSessionDepth(context.Background(), 2)
	reqLow := httptest.NewRequest(http.MethodPost, "/v1/messages", nil)
	reqLow.Header.Set(SessionDepthHeader, "0")
	if got := sessionDepthFrom(withSessionDepthFromRequest(preStamped, reqLow)); got != 2 {
		t.Fatalf("pre-stamped depth downgraded to %d, want 2", got)
	}
	reqHigh := httptest.NewRequest(http.MethodPost, "/v1/messages", nil)
	reqHigh.Header.Set(SessionDepthHeader, "3")
	if got := sessionDepthFrom(withSessionDepthFromRequest(preStamped, reqHigh)); got != 3 {
		t.Fatalf("higher header depth = %d, want 3", got)
	}
}

// TestHTTPServedBoundarySubagentDepthRule proves X-Fak-Session-Depth and
// X-Fak-Parent-Session-Id enforce SubagentDepthRule end-to-end across every HTTP
// served-request wire — buffered and streaming OpenAI Chat Completions, OpenAI
// Responses, buffered and planner-streaming Anthropic Messages, and buffered and
// streaming Gemini generateContent (#14534).
// fak-test:runtime fast est=200ms lane=default
func TestHTTPServedBoundarySubagentDepthRule(t *testing.T) {
	newHTTPDepthServer := func(t *testing.T, maxDepth int, stream bool) *Server {
		t.Helper()
		abi.ResetForTest()
		abi.RegisterRegionBackend(inlineBackend{})
		abi.RegisterEngine("mock", engine.MockEngine)
		adjPolicy := adjudicator.Policy{Allow: map[string]bool{"task": true, "fak_read": true}}
		registerTestAdjudicator(t, 0, adjudicator.New(adjPolicy))
		rt := policy.Runtime{
			SubagentDepth: &policy.SubagentDepthRule{MaxDepth: maxDepth},
			Adjudicator:   adjPolicy,
		}
		srv, err := New(Config{EngineID: "mock", Model: "fixture", PolicyRuntime: &rt})
		if err != nil {
			t.Fatalf("New server: %v", err)
		}
		t.Cleanup(srv.Close)
		comp := &agent.Completion{
			Message: agent.Message{
				Role: agent.RoleAssistant,
				ToolCalls: []agent.ToolCall{
					{ID: "call_spawn", Type: "function", Function: agent.Func{Name: "task", Arguments: `{}`}},
					{ID: "call_read", Type: "function", Function: agent.Func{Name: "fak_read", Arguments: `{"path":"README.md"}`}},
				},
			},
			FinishReason: "tool_calls",
		}
		if stream {
			srv.planner = &recordingStreamingPlanner{recordingPlanner: recordingPlanner{comp: comp}}
		} else {
			srv.planner = &recordingPlanner{comp: comp}
		}
		return srv
	}

	type wireCase struct {
		name   string
		path   string
		stream bool
		body   string
	}
	wires := []wireCase{
		{
			name: "chat_completions_buffered",
			path: "/v1/chat/completions",
			body: `{"model":"fixture","messages":[{"role":"user","content":"go"}],"tools":[{"type":"function","function":{"name":"task","parameters":{"type":"object"}}},{"type":"function","function":{"name":"fak_read","parameters":{"type":"object"}}}]}`,
		},
		{
			name:   "chat_completions_stream",
			path:   "/v1/chat/completions",
			stream: true,
			body:   `{"model":"fixture","stream":true,"messages":[{"role":"user","content":"go"}],"tools":[{"type":"function","function":{"name":"task","parameters":{"type":"object"}}},{"type":"function","function":{"name":"fak_read","parameters":{"type":"object"}}}]}`,
		},
		{
			name: "responses_buffered",
			path: "/v1/responses",
			body: `{"model":"fixture","input":"go","tools":[{"type":"function","name":"task","parameters":{"type":"object"}},{"type":"function","name":"fak_read","parameters":{"type":"object"}}]}`,
		},
		{
			name: "anthropic_messages_buffered",
			path: "/v1/messages",
			body: `{"model":"fixture","max_tokens":256,"messages":[{"role":"user","content":"go"}],"tools":[{"name":"task","input_schema":{"type":"object"}},{"name":"fak_read","input_schema":{"type":"object"}}]}`,
		},
		{
			name:   "anthropic_messages_planner_stream",
			path:   "/v1/messages",
			stream: true,
			body:   `{"model":"fixture","max_tokens":256,"stream":true,"messages":[{"role":"user","content":"go"}],"tools":[{"name":"task","input_schema":{"type":"object"}},{"name":"fak_read","input_schema":{"type":"object"}}]}`,
		},
		{
			name: "gemini_generate_content_buffered",
			path: "/v1beta/models/fixture:generateContent",
			body: `{"contents":[{"role":"user","parts":[{"text":"go"}]}],"tools":[{"functionDeclarations":[{"name":"task","parameters":{"type":"object"}},{"name":"fak_read","parameters":{"type":"object"}}]}]}`,
		},
		{
			name: "gemini_stream_generate_content",
			path: "/v1beta/models/fixture:streamGenerateContent",
			body: `{"contents":[{"role":"user","parts":[{"text":"go"}]}],"tools":[{"functionDeclarations":[{"name":"task","parameters":{"type":"object"}},{"name":"fak_read","parameters":{"type":"object"}}]}]}`,
		},
	}

	for _, wc := range wires {
		t.Run(wc.name, func(t *testing.T) {
			for _, hc := range []struct {
				name      string
				maxDepth  int
				headers   map[string]string
				wantSpawn bool
			}{
				{
					name:      "root_allows_spawn",
					maxDepth:  1,
					wantSpawn: true,
				},
				{
					name:      "explicit_depth_1_refuses_spawn",
					maxDepth:  1,
					headers:   map[string]string{SessionDepthHeader: "1"},
					wantSpawn: false,
				},
				{
					name:      "parent_session_fallback_refuses_spawn",
					maxDepth:  1,
					headers:   map[string]string{ParentSessionHeader: "sess-parent-opencode"},
					wantSpawn: false,
				},
				{
					name:      "parent_session_depth_1_allowed_under_cap_2",
					maxDepth:  2,
					headers:   map[string]string{ParentSessionHeader: "sess-parent-opencode"},
					wantSpawn: true,
				},
				{
					name:      "explicit_depth_2_overrides_parent_and_refuses_under_cap_2",
					maxDepth:  2,
					headers:   map[string]string{SessionDepthHeader: "2", ParentSessionHeader: "sess-child-1"},
					wantSpawn: false,
				},
			} {
				t.Run(hc.name, func(t *testing.T) {
					srv := newHTTPDepthServer(t, hc.maxDepth, wc.stream)
					ts := httptest.NewServer(srv.Handler())
					defer ts.Close()

					req, err := http.NewRequest(http.MethodPost, ts.URL+wc.path, strings.NewReader(wc.body))
					if err != nil {
						t.Fatal(err)
					}
					req.Header.Set("Content-Type", "application/json")
					for k, v := range hc.headers {
						req.Header.Set(k, v)
					}
					resp, err := http.DefaultClient.Do(req)
					if err != nil {
						t.Fatalf("POST %s: %v", wc.path, err)
					}
					rawBytes, _ := io.ReadAll(resp.Body)
					resp.Body.Close()
					if resp.StatusCode != http.StatusOK {
						t.Fatalf("status = %d, body = %s", resp.StatusCode, rawBytes)
					}
					body := string(rawBytes)
					survived := responseSurvivedTools(t, wc.path, wc.stream, body)
					if !survived["fak_read"] {
						t.Fatalf("non-spawn tool fak_read missing from surviving tool calls (%v): %s", survived, body)
					}
					hasCallSpawn := survived["task"]
					if hasCallSpawn != hc.wantSpawn {
						t.Fatalf("spawn survival = %v, want %v (survived=%v); body = %s", hasCallSpawn, hc.wantSpawn, survived, body)
					}
					if !hc.wantSpawn && !strings.Contains(body, ReasonSubagentDepthExceeded) {
						t.Fatalf("refused response missing %s witness; body = %s", ReasonSubagentDepthExceeded, body)
					}
				})
			}
		})
	}
}

// responseSurvivedTools extracts the set of tool names that actually survived to
// the client-facing response wire (excluding the fak.adjudications audit block).
func responseSurvivedTools(t *testing.T, path string, stream bool, raw string) map[string]bool {
	t.Helper()
	out := make(map[string]bool)
	switch {
	case path == "/v1/chat/completions" && !stream:
		var doc struct {
			Choices []struct {
				Message struct {
					ToolCalls []struct {
						Function struct {
							Name string `json:"name"`
						} `json:"function"`
					} `json:"tool_calls"`
				} `json:"message"`
			} `json:"choices"`
		}
		if err := json.Unmarshal([]byte(raw), &doc); err != nil {
			t.Fatalf("unmarshal chat response: %v\n%s", err, raw)
		}
		for _, c := range doc.Choices {
			for _, tc := range c.Message.ToolCalls {
				if tc.Function.Name != "" {
					out[tc.Function.Name] = true
				}
			}
		}
	case path == "/v1/chat/completions" && stream:
		for _, line := range strings.Split(raw, "\n") {
			line = strings.TrimSpace(line)
			if !strings.HasPrefix(line, "data:") {
				continue
			}
			payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
			if payload == "" || payload == "[DONE]" {
				continue
			}
			var chunk struct {
				Choices []struct {
					Delta struct {
						ToolCalls []struct {
							Function struct {
								Name string `json:"name"`
							} `json:"function"`
						} `json:"tool_calls"`
					} `json:"delta"`
				} `json:"choices"`
			}
			if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
				t.Fatalf("unmarshal chat stream chunk %q: %v", payload, err)
			}
			for _, c := range chunk.Choices {
				for _, tc := range c.Delta.ToolCalls {
					if tc.Function.Name != "" {
						out[tc.Function.Name] = true
					}
				}
			}
		}
	case path == "/v1/responses":
		var doc struct {
			Output []struct {
				Type string `json:"type"`
				Name string `json:"name"`
			} `json:"output"`
		}
		if err := json.Unmarshal([]byte(raw), &doc); err != nil {
			t.Fatalf("unmarshal responses body: %v\n%s", err, raw)
		}
		for _, item := range doc.Output {
			if item.Type == "function_call" && item.Name != "" {
				out[item.Name] = true
			}
		}
	case path == "/v1/messages" && !stream:
		var doc struct {
			Content []struct {
				Type string `json:"type"`
				Name string `json:"name"`
			} `json:"content"`
		}
		if err := json.Unmarshal([]byte(raw), &doc); err != nil {
			t.Fatalf("unmarshal anthropic response: %v\n%s", err, raw)
		}
		for _, b := range doc.Content {
			if b.Type == "tool_use" && b.Name != "" {
				out[b.Name] = true
			}
		}
	case path == "/v1/messages" && stream:
		for _, frame := range readAnthropicSSE(t, strings.NewReader(raw)) {
			var ev struct {
				Type         string `json:"type"`
				ContentBlock struct {
					Type string `json:"type"`
					Name string `json:"name"`
				} `json:"content_block"`
			}
			if err := json.Unmarshal([]byte(frame.data), &ev); err == nil &&
				ev.Type == "content_block_start" && ev.ContentBlock.Type == "tool_use" && ev.ContentBlock.Name != "" {
				out[ev.ContentBlock.Name] = true
			}
		}
	case strings.HasPrefix(path, "/v1beta/"):
		payload := strings.TrimSpace(raw)
		if strings.HasPrefix(payload, "data:") {
			payload = strings.TrimSpace(strings.TrimPrefix(payload, "data:"))
		}
		var doc struct {
			Candidates []struct {
				Content struct {
					Parts []struct {
						FunctionCall *struct {
							Name string `json:"name"`
						} `json:"functionCall"`
					} `json:"parts"`
				} `json:"content"`
			} `json:"candidates"`
		}
		if err := json.Unmarshal([]byte(payload), &doc); err != nil {
			t.Fatalf("unmarshal gemini payload %q: %v", payload, err)
		}
		for _, c := range doc.Candidates {
			for _, p := range c.Content.Parts {
				if p.FunctionCall != nil && p.FunctionCall.Name != "" {
					out[p.FunctionCall.Name] = true
				}
			}
		}
	default:
		t.Fatalf("unhandled wire path %q stream=%v", path, stream)
	}
	return out
}

// TestAnthropicPassthroughLiveStreamSubagentDepthHeaders verifies the flagship
// Claude Code / OpenCode live SSE passthrough (/v1/messages stream:true fronting an
// Anthropic upstream) enforces SubagentDepthRule from both X-Fak-Session-Depth and
// X-Fak-Parent-Session-Id (#14534).
// fak-test:runtime fast est=100ms lane=default
func TestAnthropicPassthroughLiveStreamSubagentDepthHeaders(t *testing.T) {
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("mock", engine.MockEngine)
	adjPolicy := adjudicator.Policy{Allow: map[string]bool{"task": true, "fak_read": true}}
	registerTestAdjudicator(t, 0, adjudicator.New(adjPolicy))

	upstreamSSE := strings.Join([]string{
		`event: message_start`,
		`data: {"type":"message_start","message":{"id":"msg_depth","type":"message","role":"assistant","model":"claude-test","content":[],"stop_reason":null,"usage":{"input_tokens":8,"output_tokens":0}}}`,
		``,
		`event: content_block_start`,
		`data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"tu_spawn","name":"task","input":{}}}`,
		``,
		`event: content_block_delta`,
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{}"}}`,
		``,
		`event: content_block_stop`,
		`data: {"type":"content_block_stop","index":0}`,
		``,
		`event: content_block_start`,
		`data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"tu_read","name":"fak_read","input":{}}}`,
		``,
		`event: content_block_delta`,
		`data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"path\":\"README.md\"}"}}`,
		``,
		`event: content_block_stop`,
		`data: {"type":"content_block_stop","index":1}`,
		``,
		`event: message_delta`,
		`data: {"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":4}}`,
		``,
		`event: message_stop`,
		`data: {"type":"message_stop"}`,
		``,
	}, "\n")

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, upstreamSSE)
	}))
	defer upstream.Close()

	rt := policy.Runtime{
		SubagentDepth: &policy.SubagentDepthRule{MaxDepth: 1},
		Adjudicator:   adjPolicy,
	}
	srv, err := New(Config{
		EngineID:      "mock",
		Model:         "claude-test",
		BaseURL:       upstream.URL,
		Provider:      "anthropic",
		APIKey:        "configured-key",
		PolicyRuntime: &rt,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	inbound := []byte(`{"model":"claude-test","max_tokens":256,"stream":true,` +
		`"tools":[{"name":"task","input_schema":{"type":"object"}},{"name":"fak_read","input_schema":{"type":"object"}}],` +
		`"messages":[{"role":"user","content":"go"}]}`)

	for _, tc := range []struct {
		name      string
		headers   map[string]string
		wantSpawn bool
	}{
		{name: "root_relays_spawn", wantSpawn: true},
		{name: "session_depth_1_drops_spawn", headers: map[string]string{SessionDepthHeader: "1"}, wantSpawn: false},
		{name: "parent_session_id_drops_spawn", headers: map[string]string{ParentSessionHeader: "claude-ultra-parent"}, wantSpawn: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req, _ := http.NewRequest(http.MethodPost, ts.URL+"/v1/messages", bytes.NewReader(inbound))
			req.Header.Set("Content-Type", "application/json")
			req.Header.Set("x-api-key", "caller-key")
			for k, v := range tc.headers {
				req.Header.Set(k, v)
			}
			resp, err := http.DefaultClient.Do(req)
			if err != nil {
				t.Fatalf("POST /v1/messages: %v", err)
			}
			frames := readAnthropicSSE(t, resp.Body)
			resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("status = %d", resp.StatusCode)
			}
			var all strings.Builder
			for _, f := range frames {
				all.WriteString(f.data)
				all.WriteByte('\n')
			}
			got := all.String()
			if !strings.Contains(got, `"name":"fak_read"`) {
				t.Fatalf("non-spawn fak_read tool_use missing from passthrough stream: %s", got)
			}
			hasSpawnBlock := strings.Contains(got, `"name":"task"`)
			if hasSpawnBlock != tc.wantSpawn {
				t.Fatalf("task tool_use block present = %v, want %v; stream = %s", hasSpawnBlock, tc.wantSpawn, got)
			}
			if !tc.wantSpawn && !strings.Contains(got, ReasonSubagentDepthExceeded) {
				t.Fatalf("passthrough stream missing %s refusal note: %s", ReasonSubagentDepthExceeded, got)
			}
		})
	}
}
