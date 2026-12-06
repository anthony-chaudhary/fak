package policy

import (
	"os"
	"path/filepath"
	"testing"
)

func TestMatchWildcardAndEvaluateLastWins(t *testing.T) {
	if !MatchWildcard("read*", "read_file") {
		t.Fatal("expected prefix wildcard match")
	}
	if !MatchWildcard("internal/**", "internal/policy/ruleset.go") {
		t.Fatal("expected double-star recursive match")
	}
	if MatchWildcard("internal/*", "internal/policy/ruleset.go") {
		t.Fatal("single star must not cross directory boundary")
	}

	base := Ruleset{
		{Action: "*", Resource: "*", Effect: RuleAsk},
		{Action: "read*", Resource: "internal/**", Effect: RuleAllow},
		{Action: "read*", Resource: "internal/secrets/**", Effect: RuleDeny},
	}

	r1 := EvaluateRulesets("read_file", "internal/policy/ruleset.go", base)
	if !r1.Matched || r1.Effect != RuleAllow {
		t.Fatalf("r1 = %+v, want allow", r1)
	}

	r2 := EvaluateRulesets("read_file", "internal/secrets/key.pem", base)
	if !r2.Matched || r2.Effect != RuleDeny {
		t.Fatalf("r2 = %+v, want deny (last matching rule wins)", r2)
	}

	r3 := EvaluateRulesets("write_file", "README.md", base)
	if !r3.Matched || r3.Effect != RuleAsk {
		t.Fatalf("r3 = %+v, want ask", r3)
	}
}

func TestPermissionSavedServicePersistAndAgentScopedEval(t *testing.T) {
	projectRoot := t.TempDir()
	svc, err := NewPermissionSavedService(projectRoot)
	if err != nil {
		t.Fatalf("NewPermissionSavedService: %v", err)
	}
	if len(svc.Ruleset()) != 0 {
		t.Fatalf("expected empty initial saved rules, got %+v", svc.Ruleset())
	}

	if err := svc.SaveAlways("edit", "docs/**"); err != nil {
		t.Fatalf("SaveAlways: %v", err)
	}
	if _, err := os.Stat(filepath.Join(projectRoot, ".fak", "permissions-saved.json")); err != nil {
		t.Fatalf("expected persisted permissions file: %v", err)
	}

	reloaded, err := NewPermissionSavedService(projectRoot)
	if err != nil {
		t.Fatalf("reload NewPermissionSavedService: %v", err)
	}
	if len(reloaded.Ruleset()) != 1 {
		t.Fatalf("reloaded rules = %+v, want 1", reloaded.Ruleset())
	}

	base := Ruleset{{Action: "*", Resource: "*", Effect: RuleAsk}}
	agentCfg := &AgentRulesetConfig{
		AgentID: "docs-agent",
		Rules: Ruleset{
			{Action: "edit", Resource: "docs/private/**", Effect: RuleDeny},
		},
	}
	session := Ruleset{
		{Action: "run_test", Resource: "internal/policy/...", Effect: RuleAllow},
	}

	if got := EvaluateForAgent("edit", "docs/guide.md", base, reloaded.Ruleset(), agentCfg, session); !got.Matched || got.Effect != RuleAllow {
		t.Fatalf("saved project allow = %+v, want allow", got)
	}
	if got := EvaluateForAgent("edit", "docs/private/secret.md", base, reloaded.Ruleset(), agentCfg, session); !got.Matched || got.Effect != RuleDeny {
		t.Fatalf("agent override deny = %+v, want deny", got)
	}
	if got := EvaluateForAgent("run_test", "internal/policy/...", base, reloaded.Ruleset(), agentCfg, session); !got.Matched || got.Effect != RuleAllow {
		t.Fatalf("session allow = %+v, want allow", got)
	}
}
