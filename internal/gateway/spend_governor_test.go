package gateway

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func TestSpendGovernorHardStopsSessionAtBudget(t *testing.T) {
	srv := newTestServer(t)

	gov := NewSpendGovernor()
	gov.SetDefaultBudget(SpendScopeSession, SpendBudget{TokenCap: 5, Action: SpendActionKill})
	breaches := make(chan SpendBreach, 4)
	gov.OnBreach(func(b SpendBreach) { breaches <- b })
	srv.SetSpendGovernor(gov, nil) // nil resolver ⇒ session-only, Session=trace

	srv.planner = stubPlanner{comp: &agent.Completion{
		Message:      agent.Message{Role: agent.RoleAssistant, Content: "ok"},
		FinishReason: "stop",
		Usage:        agent.Usage{PromptTokens: 8, CompletionTokens: 1, TotalTokens: 9},
	}}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	resp := chatPostWithTrace(t, ts.URL, "spend-1")
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("first turn status = %d, want 200 (admitted, then crosses the cap on debit)", resp.StatusCode)
	}

	select {
	case b := <-breaches:
		if b.Scope != SpendScopeSession || b.ID != "spend-1" || b.Action != SpendActionKill || b.Reason != SpendReasonExceeded {
			t.Fatalf("webhook breach = %+v, want session/spend-1/kill/%s", b, SpendReasonExceeded)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("spend breach webhook never fired on the crossing turn")
	}

	resp = chatPostWithTrace(t, ts.URL, "spend-1")
	raw, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusConflict {
		t.Fatalf("second turn status = %d, want 409 (hard spend stop); body=%s", resp.StatusCode, raw)
	}
	body := string(raw)
	for _, want := range []string{SpendReasonExceeded, "session_stopped"} {
		if !strings.Contains(body, want) {
			t.Fatalf("spend refusal body missing %q: %s", want, body)
		}
	}

	if got := spendBreachCountIn(gov.Snapshot(), SpendScopeSession, SpendActionKill); got != 1 {
		t.Fatalf("session/kill breach count = %d, want 1", got)
	}
	if m := srv.renderMetrics(); !strings.Contains(m, `fak_gateway_spend_breaches_total{scope="session",action="kill"} 1`) {
		t.Fatalf("/metrics missing the spend-breach counter row:\n%s", m)
	}
}

func TestSpendGovernorTenantCapBoundsSumOfSessions(t *testing.T) {
	gov := NewSpendGovernor()
	gov.SetDefaultBudget(SpendScopeTenant, SpendBudget{TokenCap: 10, Action: SpendActionPause})
	breaches := make(chan SpendBreach, 4)
	gov.OnBreach(func(b SpendBreach) { breaches <- b })

	key1 := ScopeKey{Tenant: "acme", Session: "acme-s1"}
	key2 := ScopeKey{Tenant: "acme", Session: "acme-s2"}
	cost := SpendCost{InputTokens: 6} // 6 tokens each — neither alone reaches 10

	gov.Charge(key1, cost)
	if br := gov.Evaluate(key1); br != nil {
		t.Fatalf("session 1 alone must not breach a 10-token tenant cap (spent 6); got %+v", br)
	}

	gov.Charge(key2, cost)
	select {
	case b := <-breaches:
		if b.Scope != SpendScopeTenant || b.ID != "acme" || b.Action != SpendActionPause {
			t.Fatalf("tenant breach = %+v, want tenant/acme/pause", b)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("tenant-sum breach webhook never fired")
	}

	for _, k := range []ScopeKey{key1, key2} {
		br := gov.Evaluate(k)
		if br == nil {
			t.Fatalf("session %q must be refused once its tenant cap is crossed by the sum", k.Session)
		}
		if br.Scope != SpendScopeTenant || br.Reason != SpendReasonExceeded {
			t.Fatalf("evaluate(%q) = %+v, want tenant-scope %s breach", k.Session, br, SpendReasonExceeded)
		}
	}

	if got := spendBreachCountIn(gov.Snapshot(), SpendScopeTenant, SpendActionPause); got != 1 {
		t.Fatalf("tenant/pause breach count = %d, want 1 (one crossing)", got)
	}
}

func TestSpendGovernorUnattachedIsHistorical(t *testing.T) {
	srv := newTestServer(t)
	if br := srv.spendBreach("nobody"); br != nil {
		t.Fatalf("unattached governor must admit; got %+v", br)
	}
	srv.chargeSpend("nobody", agent.Usage{PromptTokens: 1_000_000, CompletionTokens: 1_000_000})
	if br := srv.spendBreach("nobody"); br != nil {
		t.Fatalf("charging an unattached governor must not create a breach; got %+v", br)
	}
}

func TestSpendGovernorPerScopeOverrideAndAxes(t *testing.T) {
	gov := NewSpendGovernor()
	gov.SetDefaultBudget(SpendScopeSession, SpendBudget{TokenCap: 100})
	gov.SetBudget(SpendScopeSession, "vip", SpendBudget{TokenCap: 1000}) // override: bigger cap

	gov.Charge(ScopeKey{Session: "plain"}, SpendCost{InputTokens: 100})
	gov.Charge(ScopeKey{Session: "vip"}, SpendCost{InputTokens: 100})
	if gov.Evaluate(ScopeKey{Session: "plain"}) == nil {
		t.Fatal("default-capped session must breach at its 100-token cap")
	}
	if br := gov.Evaluate(ScopeKey{Session: "vip"}); br != nil {
		t.Fatalf("VIP-override session (cap 1000) must not breach at 100 tokens; got %+v", br)
	}

	gov.SetBudget(SpendScopeAgent, "billing", SpendBudget{USDMicros: 5_000_000, Action: SpendActionKill})
	gov.Charge(ScopeKey{Agent: "billing"}, SpendCost{USDMicros: 5_000_000})
	br := gov.Evaluate(ScopeKey{Agent: "billing"})
	if br == nil || br.Action != SpendActionKill || br.USDCap != 5_000_000 {
		t.Fatalf("dollar-axis breach = %+v, want a kill at the $5 cap", br)
	}
}

func TestServeSpendUSDCapEnforcedWithPricing(t *testing.T) {
	srv, err := New(Config{ExposeProfile: "headless"})
	if err != nil {
		t.Fatalf("gateway.New: %v", err)
	}
	defer srv.Close()

	gov := NewSpendGovernor()
	gov.SetDefaultBudget(SpendScopeSession, SpendBudget{USDMicros: 100, Action: SpendActionKill})
	srv.SetSpendGovernor(gov, nil)
	srv.SetSpendPricing(CachePricing{InputPerMTokUSD: 5, OutputPerMTokUSD: 25})

	srv.chargeSpend("usd-sess-1", agent.Usage{PromptTokens: 100, CompletionTokens: 1000})
	br := srv.spendBreach("usd-sess-1")
	if br == nil || br.Action != SpendActionKill || br.SpentUSD <= 0 {
		t.Fatalf("expected USD breach with armed pricing, got %+v", br)
	}
}

func spendBreachCountIn(rows []SpendBreachCount, scope SpendScope, action SpendAction) uint64 {
	for _, r := range rows {
		if r.Scope == scope && r.Action == action {
			return r.Count
		}
	}
	return 0
}
