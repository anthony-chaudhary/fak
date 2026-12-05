package gateway

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/guardvars"
)

const allHotBody = `{"model":"claude-x","system":"SYS-PROMPT","messages":[{"role":"user","content":"hello"}],` +
	`"tools":[` +
	`{"name":"Read","description":"read a file","input_schema":{"type":"object"}},` +
	`{"name":"Bash","description":"run a command","input_schema":{"type":"object"}}` +
	`]}`

const preDeferredBody = `{"model":"claude-x","system":"SYS-PROMPT","messages":[{"role":"user","content":"hello"}],` +
	`"tools":[` +
	`{"name":"Read","description":"read a file","input_schema":{"type":"object"}},` +
	`{"name":"mcp__fak__fak_syscall","description":"adjudicate","input_schema":{"type":"object"},"defer_loading":true},` +
	`{"type":"tool_search_tool_20250917","name":"tool_search_tool"}` +
	`]}`

func runDeferTurns(srv *Server, body string, n int) AdjudicationSummary {
	for i := 0; i < n; i++ {
		req := &agent.AnthropicMessagesRequest{Model: "claude-x", Raw: []byte(body)}
		srv.maybeDeferColdTools(req, "trace-inert")
	}
	return srv.metrics.adjudicationSummary()
}

func deferFindingOnDebugVars(t *testing.T, sum AdjudicationSummary) string {
	t.Helper()
	block := cacheAttributionVars(sum, 0, 0)
	if block == nil {
		return ""
	}
	raw, err := json.Marshal(block)
	if err != nil {
		t.Fatalf("marshal cache_attribution block: %v", err)
	}
	var decoded struct {
		Finding string `json:"fak_defer_finding"`
	}
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("decode cache_attribution block: %v", err)
	}
	return decoded.Finding
}

func TestDeferEnabledButInertRaisesOnArmedZeroDeferSession(t *testing.T) {
	srv := armedDefaultDeferServer()
	sum := runDeferTurns(srv, allHotBody, deferInertMinTurns)

	if sum.DeferColdCount != 0 {
		t.Fatalf("all-hot body deferred %d cold def(s); want 0", sum.DeferColdCount)
	}
	if got := sum.DeferStandDownTurns; got != uint64(deferInertMinTurns) {
		t.Fatalf("stand-down turns=%d, want %d — the denominator must accrue past the eligibility gate", got, deferInertMinTurns)
	}
	if got := sum.DeferStandDownReasons["no_cold_tools"]; got != uint64(deferInertMinTurns) {
		t.Errorf("stand-down reason no_cold_tools=x%d, want x%d (breakdown: %v)", got, deferInertMinTurns, sum.DeferStandDownReasons)
	}
	if got := sum.DeferAttempts(); got != uint64(deferInertMinTurns) {
		t.Errorf("DeferAttempts()=%d, want %d", got, deferInertMinTurns)
	}
	if !sum.DeferEnabledButInert() {
		t.Fatalf("armed session with 0 cold defers across %d eligible turns did not raise the finding", deferInertMinTurns)
	}
	if got := deferFindingOnDebugVars(t, sum); got != guardvars.FindingDeferEnabledButInert {
		t.Errorf("/debug/vars cache_attribution.fak_defer_finding=%q, want %q", got, guardvars.FindingDeferEnabledButInert)
	}
}

func TestDeferEnabledButInertQuietOnHealthyDeferSession(t *testing.T) {
	srv := armedDefaultDeferServer()
	sum := runDeferTurns(srv, deferBody, deferInertMinTurns+2)

	if sum.DeferColdCount == 0 {
		t.Fatalf("healthy defer body deferred nothing — fixture no longer exercises the lever")
	}
	if sum.DeferStandDownTurns != 0 {
		t.Errorf("healthy session booked %d stand-down turn(s); want 0", sum.DeferStandDownTurns)
	}
	if sum.DeferEnabledButInert() {
		t.Fatalf("healthy defer session (cold=%d over %d turns) raised DEFER_ENABLED_BUT_INERT",
			sum.DeferColdCount, sum.DeferColdTurns)
	}
	if got := deferFindingOnDebugVars(t, sum); got != "" {
		t.Errorf("healthy session carries fak_defer_finding=%q; the field's presence is the alarm, so it must be absent", got)
	}
}

func TestDeferEnabledButInertClearedByOneFiredDeferral(t *testing.T) {
	srv := armedDefaultDeferServer()
	runDeferTurns(srv, allHotBody, deferInertMinTurns+3)
	sum := runDeferTurns(srv, deferBody, 1)

	if sum.DeferColdCount == 0 {
		t.Fatalf("mixed session never fired; fixture broken")
	}
	if sum.DeferAttempts() <= uint64(deferInertMinTurns) {
		t.Fatalf("DeferAttempts()=%d must exceed the floor for this case to be meaningful", sum.DeferAttempts())
	}
	if sum.DeferEnabledButInert() {
		t.Fatalf("one fired deferral did not clear the finding (cold=%d, standdown=%d)",
			sum.DeferColdCount, sum.DeferStandDownTurns)
	}
}

func TestDeferEnabledButInertQuietBelowTurnFloor(t *testing.T) {
	srv := armedDefaultDeferServer()
	sum := runDeferTurns(srv, allHotBody, deferInertMinTurns-1)

	if sum.DeferStandDownTurns != uint64(deferInertMinTurns-1) {
		t.Fatalf("stand-down turns=%d, want %d", sum.DeferStandDownTurns, deferInertMinTurns-1)
	}
	if sum.DeferEnabledButInert() {
		t.Fatalf("a %d-turn session tripped the finding; the floor is %d", deferInertMinTurns-1, deferInertMinTurns)
	}
}

func TestDeferEnabledButInertNamesAlreadyDeferredStandDown(t *testing.T) {
	srv := armedDefaultDeferServer()
	sum := runDeferTurns(srv, preDeferredBody, deferInertMinTurns)

	if !sum.DeferEnabledButInert() {
		t.Fatalf("armed session standing down on an already-deferred body did not raise the finding")
	}
	if got := sum.DeferStandDownReasons["already_deferred"]; got != uint64(deferInertMinTurns) {
		t.Errorf("reason already_deferred=x%d, want x%d (breakdown: %v)", got, deferInertMinTurns, sum.DeferStandDownReasons)
	}
}

func TestDeferEnabledButInertUnreachableWhenLeverNotArmed(t *testing.T) {
	turns := deferInertMinTurns + 2
	cases := []struct {
		name string
		srv  func(t *testing.T) *Server
	}{
		{
			name: "lever off (--defer-cold-tools=false)",
			srv: func(t *testing.T) *Server {
				s := armedDefaultDeferServer()
				s.deferColdTools = false
				return s
			},
		},
		{
			name: "ablation arm (FAK_ABLATE_DEFER_TOOLS=1)",
			srv: func(t *testing.T) *Server {
				t.Setenv("FAK_ABLATE_DEFER_TOOLS", "1")
				return armedDefaultDeferServer()
			},
		},
		{
			name: "non-Anthropic wire",
			srv: func(t *testing.T) *Server {
				s := armedDefaultDeferServer()
				s.planner = &agent.HTTPPlanner{Provider: agent.ProviderOpenAI}
				return s
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			sum := runDeferTurns(tc.srv(t), deferBody, turns)
			if sum.DeferStandDownTurns != 0 {
				t.Errorf("booked %d stand-down turn(s) before the eligibility gate; the denominator must stay 0", sum.DeferStandDownTurns)
			}
			if sum.DeferAttempts() != 0 {
				t.Errorf("DeferAttempts()=%d, want 0 — nothing was eligible", sum.DeferAttempts())
			}
			if sum.DeferEnabledButInert() {
				t.Fatalf("raised DEFER_ENABLED_BUT_INERT on a session where the lever was never armed")
			}
			if got := deferFindingOnDebugVars(t, sum); got != "" {
				t.Errorf("/debug/vars carries fak_defer_finding=%q on an unarmed session", got)
			}
		})
	}
}

func TestDeferInertBlockRendersOnOtherwiseQuietSession(t *testing.T) {
	srv := armedDefaultDeferServer()
	sum := runDeferTurns(srv, allHotBody, deferInertMinTurns)

	block := cacheAttributionVars(sum, 0, 0)
	if block == nil {
		t.Fatalf("cache_attribution block omitted on an inert defer session — the finding has no carrier")
	}
	if block.FakDeferStandDownTurns != uint64(deferInertMinTurns) {
		t.Errorf("block fak_defer_stand_down_turns=%d, want %d", block.FakDeferStandDownTurns, deferInertMinTurns)
	}
	raw, err := json.Marshal(block)
	if err != nil {
		t.Fatalf("marshal block: %v", err)
	}
	if !strings.Contains(string(raw), guardvars.FindingDeferEnabledButInert) {
		t.Errorf("rendered block does not carry the finding token: %s", raw)
	}
}

func TestDeferStandDownCounterRendersOnMetrics(t *testing.T) {
	srv := armedDefaultDeferServer()
	runDeferTurns(srv, allHotBody, deferInertMinTurns)

	turns, reasons := srv.metrics.toolDeferStandDownSnapshot()
	if turns != uint64(deferInertMinTurns) {
		t.Fatalf("snapshot turns=%d, want %d", turns, deferInertMinTurns)
	}
	reasons["no_cold_tools"] = 999
	if _, again := srv.metrics.toolDeferStandDownSnapshot(); again["no_cold_tools"] != uint64(deferInertMinTurns) {
		t.Errorf("mutating the snapshot leaked into the live reason map: %v", again)
	}
}
