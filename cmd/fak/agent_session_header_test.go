package main

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func TestBuildAgentPlannerSetsConversationSessionHeaders(t *testing.T) {
	var runOpts []agent.RunOption
	af := &agentFlags{
		provider:      strPtr("openai"),
		baseURL:       strPtr("http://127.0.0.1:18101/v1"),
		model:         strPtr("aegis/inkling2-mini"),
		apiKeyEnv:     strPtr("OPENAI_API_KEY"),
		anthropicAuth: strPtr("auto"),
		session:       strPtr("ticket-affinity-123"),
	}
	p, _ := resolveAgentPlanner(af, agentExplicitFlags{baseURL: true}, nil, &runOpts)
	hp, ok := p.(*agent.HTTPPlanner)
	if !ok {
		t.Fatalf("planner type = %T, want *agent.HTTPPlanner", p)
	}
	if got := hp.ExtraHeaders["X-Opencode-Session"]; got != "ticket-affinity-123" {
		t.Fatalf("X-Opencode-Session = %q, want ticket-affinity-123", got)
	}
	if got := hp.ExtraHeaders["X-Fak-Session-Id"]; got != "ticket-affinity-123" {
		t.Fatalf("X-Fak-Session-Id = %q, want ticket-affinity-123", got)
	}

	var runOptsAuto []agent.RunOption
	afAuto := &agentFlags{
		provider:      strPtr("openai"),
		baseURL:       strPtr("http://127.0.0.1:18101/v1"),
		model:         strPtr("aegis/inkling2-mini"),
		apiKeyEnv:     strPtr("OPENAI_API_KEY"),
		anthropicAuth: strPtr("auto"),
		session:       strPtr(""),
	}
	pAuto, _ := resolveAgentPlanner(afAuto, agentExplicitFlags{baseURL: true}, nil, &runOptsAuto)
	hpAuto := pAuto.(*agent.HTTPPlanner)
	if hpAuto.ExtraHeaders["X-Opencode-Session"] == "" {
		t.Fatal("expected generated X-Opencode-Session when --session is empty")
	}
	if hpAuto.ExtraHeaders["X-Opencode-Session"] != hpAuto.ExtraHeaders["X-Fak-Session-Id"] {
		t.Fatalf("session headers mismatch: %v", hpAuto.ExtraHeaders)
	}
}
