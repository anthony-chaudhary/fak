package gateway

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
)

type sequencePlanner struct {
	mu    sync.Mutex
	comps []*agent.Completion
	seen  [][]agent.Message
}

func (p *sequencePlanner) Complete(ctx context.Context, m []agent.Message, t []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.seen = append(p.seen, append([]agent.Message(nil), m...))
	if len(p.comps) == 0 {
		return &agent.Completion{Message: agent.Message{Role: agent.RoleAssistant}, FinishReason: "stop"}, nil
	}
	comp := p.comps[0]
	if len(p.comps) > 1 {
		p.comps = p.comps[1:]
	}
	return comp, nil
}

func (*sequencePlanner) Model() string { return "sequence" }

func (p *sequencePlanner) calls() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.seen)
}

func (p *sequencePlanner) request(i int) []agent.Message {
	p.mu.Lock()
	defer p.mu.Unlock()
	if i >= len(p.seen) {
		return nil
	}
	return p.seen[i]
}

func toolCallTurn(id, name, args string) *agent.Completion {
	return &agent.Completion{
		Message: agent.Message{Role: agent.RoleAssistant, ToolCalls: []agent.ToolCall{
			{ID: id, Type: "function", Function: agent.Func{Name: name, Arguments: args}},
		}},
		FinishReason: "tool_calls",
	}
}

func TestResponsesDenialReturnsControlToTheModel(t *testing.T) {
	srv := newTestServer(t)
	planner := &sequencePlanner{comps: []*agent.Completion{
		toolCallTurn("call_denied", "deny_shell", `{"command":"bash install-openssh-linux.sh"}`),
		toolCallTurn("call_safe", "allow_read", `{"path":"AGENTS.md"}`),
	}}
	srv.planner = planner
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	code, resp := postResponses(t, ts.URL, map[string]any{
		"model": "m",
		"input": "fix the install script, then copy the setup concept over",
		"tools": []map[string]any{
			{"type": "function", "name": "deny_shell"},
			{"type": "function", "name": "allow_read"},
		},
	})
	if code != http.StatusOK {
		t.Fatalf("status = %d, want 200", code)
	}

	if got := planner.calls(); got != 2 {
		t.Fatalf("planner calls = %d, want 2 (the denial must return control to the model, not end the turn)", got)
	}

	recovery := planner.request(1)
	var denialResult *agent.Message
	for i := range recovery {
		if recovery[i].Role == agent.RoleTool && recovery[i].ToolCallID == "call_denied" {
			denialResult = &recovery[i]
			break
		}
	}
	if denialResult == nil {
		t.Fatalf("recovery request carried no tool result for the refused call: %+v", recovery)
	}
	for _, want := range []string{"FAK_DENIED", "POLICY_BLOCK", "call_id=call_denied", "remains OPEN"} {
		if !strings.Contains(denialResult.Content, want) {
			t.Errorf("denial tool result missing %q:\n%s", want, denialResult.Content)
		}
	}

	calls := functionCallItems(resp.Output)
	if _, ok := calls["allow_read"]; !ok {
		t.Fatalf("recovered turn did not reach the client as a function_call: %+v", resp.Output)
	}
	if _, leaked := calls["deny_shell"]; leaked {
		t.Errorf("refused call leaked to the client: %+v", resp.Output)
	}
	if resp.Status != "completed" || resp.IncompleteDetails != nil {
		t.Errorf("recovered turn = %q/%+v, want a plain completed turn", resp.Status, resp.IncompleteDetails)
	}
	if strings.Contains(messageText(resp.Output), "BLOCKED_BY_GUARD") {
		t.Errorf("a recovered turn must not report itself blocked: %q", messageText(resp.Output))
	}
	if resp.Fak == nil || len(resp.Fak.Adjudications) != 2 {
		t.Fatalf("fak.adjudications = %+v, want both the refusal and the recovered call", resp.Fak)
	}
}

func TestResponsesDenialUnrecoverableIsTypedBlockedState(t *testing.T) {
	srv := newTestServer(t)
	planner := &sequencePlanner{comps: []*agent.Completion{
		toolCallTurn("call_one", "deny_shell", `{"command":"bash install-openssh-linux.sh"}`),
		toolCallTurn("call_two", "selfmod_edit", `{"path":"internal/abi/abi.go"}`),
	}}
	srv.planner = planner
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	code, resp := postResponses(t, ts.URL, map[string]any{
		"model": "m",
		"input": "fix the install script",
		"tools": []map[string]any{
			{"type": "function", "name": "deny_shell"},
			{"type": "function", "name": "selfmod_edit"},
		},
	})
	if code != http.StatusOK {
		t.Fatalf("status = %d, want 200", code)
	}
	if got := planner.calls(); got != 2 {
		t.Fatalf("planner calls = %d, want 2 (recovery is attempted exactly once)", got)
	}
	if resp.Status != "incomplete" {
		t.Errorf("status = %q, want incomplete — a guard-blocked turn is not a completed one", resp.Status)
	}
	if resp.IncompleteDetails == nil || resp.IncompleteDetails.Reason != deniedGuardIncompleteReason {
		t.Errorf("incomplete_details = %+v, want reason %q", resp.IncompleteDetails, deniedGuardIncompleteReason)
	}
	text := messageText(resp.Output)
	for _, want := range []string{"BLOCKED_BY_GUARD", "needs_operator=true", "call_one", "call_two", "POLICY_BLOCK", "SELF_MODIFY"} {
		if !strings.Contains(text, want) {
			t.Errorf("blocked note missing %q:\n%s", want, text)
		}
	}
	if len(functionCallItems(resp.Output)) != 0 {
		t.Errorf("a blocked turn must actuate nothing: %+v", resp.Output)
	}
	if stops, _ := srv.metrics.denyAllSnapshot(); stops != 1 {
		t.Errorf("deny-all stops = %d, want exactly 1 for one denial→terminal turn", stops)
	}
}

func TestResponsesDenialThenModelAuthoredAnswerStaysCompleted(t *testing.T) {
	srv := newTestServer(t)
	planner := &sequencePlanner{comps: []*agent.Completion{
		toolCallTurn("call_denied", "deny_shell", `{"command":"bash install-openssh-linux.sh"}`),
		{
			Message:      agent.Message{Role: agent.RoleAssistant, Content: "I cannot run that command; here is the manual step instead."},
			FinishReason: "stop",
		},
	}}
	srv.planner = planner
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	code, resp := postResponses(t, ts.URL, map[string]any{
		"model": "m",
		"input": "fix the install script",
		"tools": []map[string]any{{"type": "function", "name": "deny_shell"}},
	})
	if code != http.StatusOK {
		t.Fatalf("status = %d, want 200", code)
	}
	if resp.Status != "completed" || resp.IncompleteDetails != nil {
		t.Fatalf("status = %q/%+v, want completed — the model authored this answer", resp.Status, resp.IncompleteDetails)
	}
	text := messageText(resp.Output)
	if !strings.Contains(text, "here is the manual step instead") {
		t.Errorf("model-authored answer missing from output: %q", text)
	}
	if strings.Contains(text, "BLOCKED_BY_GUARD") {
		t.Errorf("model-authored answer wrongly reported blocked: %q", text)
	}
}

func TestResponsesDenialRecoveryStandsDownOnOptOut(t *testing.T) {
	srv := newTestServer(t)
	wired, err := New(Config{EngineID: "test", Model: "test-model", DenialRecoveryOff: true})
	if err != nil {
		t.Fatalf("New with the stand-down declared: %v", err)
	}
	if wired.denialRecoveryEnabled() {
		t.Fatal("Config.DenialRecoveryOff never reached the server: recovery is still armed")
	}
	if !srv.denialRecoveryEnabled() {
		t.Fatal("an undeclared Config must leave recovery ARMED — that is the shipped default")
	}
	srv.denialRecoveryOff = true
	planner := &sequencePlanner{comps: []*agent.Completion{
		toolCallTurn("call_denied", "deny_shell", `{"command":"bash install-openssh-linux.sh"}`),
	}}
	srv.planner = planner
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	code, resp := postResponses(t, ts.URL, map[string]any{
		"model": "m",
		"input": "fix the install script",
		"tools": []map[string]any{{"type": "function", "name": "deny_shell"}},
	})
	if code != http.StatusOK {
		t.Fatalf("status = %d, want 200", code)
	}
	if got := planner.calls(); got != 1 {
		t.Fatalf("planner calls = %d, want 1 (the opt-out must spend no recovery sample)", got)
	}
	if resp.Status != "completed" {
		t.Errorf("status = %q: with recovery stood down the turn keeps its prior shape", resp.Status)
	}
}

func TestResponsesDenialOnlyPredicate(t *testing.T) {
	call := []agent.ToolCall{{ID: "c1"}}
	cases := []struct {
		name        string
		kept        []agent.ToolCall
		dropped     int
		content     string
		bodyRefused bool
		servedText  string
		want        bool
	}{
		{name: "all refused, no prose", dropped: 1, want: true},
		{name: "all refused, whitespace prose", dropped: 1, content: "  \n ", want: true},
		{name: "all refused, body blanked by the guard", dropped: 1, content: "", bodyRefused: true, want: true},
		{name: "a call survived", kept: call, dropped: 1},
		{name: "nothing was refused", dropped: 0, content: "done"},
		{name: "model authored prose", dropped: 1, content: "here is the answer"},
		{name: "vdso served the read inline", dropped: 1, servedText: "cached bytes"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := turnIsDenialOnly(tc.kept, tc.dropped, tc.content, tc.bodyRefused, tc.servedText); got != tc.want {
				t.Fatalf("turnIsDenialOnly = %v, want %v", got, tc.want)
			}
		})
	}
}

type gitgateResetAdj struct{}

func (gitgateResetAdj) Caps() []abi.Capability { return nil }
func (gitgateResetAdj) Adjudicate(ctx context.Context, c *abi.ToolCall) abi.Verdict {
	return abi.Verdict{
		Kind:        abi.VerdictDeny,
		Reason:      abi.ReasonPolicyBlock,
		Disposition: "RETRYABLE",
		By:          "gitgate",
		Payload:     abi.WitnessPayload{Claim: "reset-hard refused: `git reset --hard` discards every working-tree change"},
		Meta: map[string]string{
			"fix": "reset-hard refused: `git reset --hard` discards every working-tree change",
		},
	}
}

func TestResponsesDenialRetryableEmitsNeedsOperatorFalse(t *testing.T) {
	srv := newTestServer(t)
	registerTestAdjudicator(t, 0, gitgateResetAdj{})
	planner := &sequencePlanner{comps: []*agent.Completion{
		toolCallTurn("call_reset1", "git_reset", `{"args":"--hard"}`),
		toolCallTurn("call_reset2", "deny_shell", `{"command":"git reset --hard"}`),
	}}
	srv.planner = planner
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	code, resp := postResponses(t, ts.URL, map[string]any{
		"model": "m",
		"input": "reset the branch",
		"tools": []map[string]any{
			{"type": "function", "name": "git_reset"},
			{"type": "function", "name": "deny_shell"},
		},
	})
	if code != http.StatusOK {
		t.Fatalf("status = %d, want 200", code)
	}
	if got := planner.calls(); got != 2 {
		t.Fatalf("planner calls = %d, want 2", got)
	}

	if resp.Status != "incomplete" {
		t.Errorf("status = %q, want incomplete", resp.Status)
	}
	if resp.IncompleteDetails == nil || resp.IncompleteDetails.Reason != deniedGuardIncompleteReason {
		t.Errorf("incomplete_details = %+v, want reason %q", resp.IncompleteDetails, deniedGuardIncompleteReason)
	}

	text := messageText(resp.Output)

	if !strings.Contains(text, "BLOCKED_BY_GUARD") {
		t.Errorf("output missing BLOCKED_BY_GUARD:\n%s", text)
	}

	if !strings.Contains(text, "needs_operator=false") {
		t.Errorf("output missing needs_operator=false:\n%s", text)
	}

	if !strings.Contains(text, "autonomous_retryable") {
		t.Errorf("output missing autonomous_retryable:\n%s", text)
	}

	if !strings.Contains(text, `suggested_recovery="fak recover RESET_HARD"`) {
		t.Errorf("output missing suggested_recovery=\"fak recover RESET_HARD\":\n%s", text)
	}

	recovery := planner.request(1)
	var denialResult *agent.Message
	for i := range recovery {
		if recovery[i].Role == agent.RoleTool && recovery[i].ToolCallID == "call_reset1" {
			denialResult = &recovery[i]
			break
		}
	}
	if denialResult == nil {
		t.Fatalf("recovery request carried no tool result for call_reset1: %+v", recovery)
	}
	if !strings.Contains(denialResult.Content, `recovery="fak recover RESET_HARD"`) {
		t.Errorf("denial tool result missing recovery=\"fak recover RESET_HARD\":\n%s", denialResult.Content)
	}

	if stops, _ := srv.metrics.denyAllSnapshot(); stops != 0 {
		t.Errorf("deny-all stops = %d, want 0 for retryable turn", stops)
	}
}

func TestRecoveryHintAndTokenMapping(t *testing.T) {
	cases := []struct {
		detail map[string]string
		reason string
		kind   string
		want   string
	}{
		{detail: map[string]string{"deny_rule": "reset_hard"}, want: "RESET_HARD"},
		{detail: map[string]string{"deny_rule": "skip_hooks"}, want: "SKIP_HOOKS"},
		{detail: map[string]string{"deny_rule": "commit_by_explicit_path"}, want: "COMMIT_BY_EXPLICIT_PATH"},
		{detail: map[string]string{"deny_rule": "clean_force"}, want: "CLEAN_FORCE"},
		{detail: map[string]string{"deny_rule": "off_trunk"}, want: "OFF_TRUNK"},
		{detail: map[string]string{"deny_rule": "never_amend_shared"}, want: "NEVER_AMEND_SHARED"},
		{detail: map[string]string{"remedy": "reset-hard refused: test"}, want: "RESET_HARD"},
		{detail: map[string]string{"claim": "skip-hooks refused: test"}, want: "SKIP_HOOKS"},
		{reason: "POLICY_BLOCK", want: "POLICY_BLOCK"},
		{reason: "DEFAULT_DENY", want: "DEFAULT_DENY"},
		{kind: "SELF_MODIFY", want: "SELF_MODIFY"},
		{want: ""},
	}
	for i, tc := range cases {
		adj := ToolAdjudication{
			Verdict: WireVerdict{
				Kind:   tc.kind,
				Reason: tc.reason,
				Detail: tc.detail,
			},
		}
		got := recoveryTokenForAdjudication(adj)
		if got != tc.want {
			t.Errorf("case %d: got %q, want %q", i, got, tc.want)
		}
	}

	if hint := recoveryHint(nil); hint != "" {
		t.Errorf("recoveryHint(nil) = %q, want empty", hint)
	}
	single := []ToolAdjudication{{
		Verdict: WireVerdict{
			Detail: map[string]string{"deny_rule": "reset_hard"},
		},
	}}
	wantSingle := " Run `fak recover RESET_HARD` for structured, actionable recovery steps."
	if got := recoveryHint(single); got != wantSingle {
		t.Errorf("recoveryHint(single) = %q, want %q", got, wantSingle)
	}

	multiple := []ToolAdjudication{
		{Verdict: WireVerdict{Detail: map[string]string{"deny_rule": "reset_hard"}}},
		{Verdict: WireVerdict{Detail: map[string]string{"deny_rule": "skip_hooks"}}},
	}
	wantMultiple := " Run `fak recover <TOKEN>` for structured, actionable recovery steps (applicable tokens: RESET_HARD, SKIP_HOOKS)."
	if got := recoveryHint(multiple); got != wantMultiple {
		t.Errorf("recoveryHint(multiple) = %q, want %q", got, wantMultiple)
	}
}
