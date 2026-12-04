package agent

import (
	"context"
	"encoding/json"
	"testing"
	"time"
)

func TestIdleEngineManagerFromEnv(t *testing.T) {
	if got := NewIdleEngineManagerFromEnv(time.Now(), nil, nil); got != nil {
		t.Fatalf("expected nil when FAK_AGENT_IDLE_PARK is unset")
	}
	t.Setenv("FAK_AGENT_IDLE_PARK", "1")
	mgr := NewIdleEngineManagerFromEnv(time.Now(), func() error { return nil }, func() error { return nil })
	if mgr == nil {
		t.Fatal("expected non-nil IdleEngineManager when FAK_AGENT_IDLE_PARK=1")
	}
	defer mgr.Stop()
	if mgr.State() != IdleEngineResident {
		t.Fatalf("state = %v, want IdleEngineResident", mgr.State())
	}
	p := &InKernelPlanner{}
	ext := p.getOrCreateExtras()
	if ext == nil || ext.idleEngine == nil {
		t.Fatal("expected InKernelPlanner extras to wire idleEngine when FAK_AGENT_IDLE_PARK=1")
	}
	p.Close()
	if ext.idleEngine != nil {
		t.Fatal("expected Close to stop and clear idleEngine")
	}
}

func TestConversationStateEnvFallback(t *testing.T) {
	t.Setenv("FAK_AGENT_CONVERSATION_STATE", "1")
	p := &InKernelPlanner{}
	p.SetWarmDiskConfig(WarmDiskConfig{Dir: t.TempDir(), MaxEntries: 4, MaxBytes: 1 << 20})
	rec := p.persistWarmPrefixDisk(context.Background(), WarmPrefixSpec{}, nil, nil)
	if rec.Outcome == WarmDiskOutcomeStaged {
		t.Fatalf("unexpected staged outcome on empty planner")
	}
}

func TestGrammarBudgetEnvFallback(t *testing.T) {
	t.Setenv("FAK_AGENT_GRAMMAR_BUDGET", "1")
	g, err := parseNativeGuided(map[string]json.RawMessage{
		"guided_json": json.RawMessage(`{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}`),
	})
	if err != nil {
		t.Fatal(err)
	}
	if g.budget {
		t.Fatal("expected parsed guided.budget to stay false until compile")
	}
}
