package gateway

import (
	"errors"
	"testing"
)

func intPtr(v int) *int { return &v }

func TestPortkeyResolveTargetsInheritance(t *testing.T) {
	root := &TargetNode{
		ID:       "root",
		Strategy: StrategyFallback,
		Config: TargetConfig{
			RetryAttempts: intPtr(3),
			TimeoutMS:     intPtr(5000),
			CacheMode:     "semantic",
			Metadata:      map[string]string{"env": "prod", "tier": "gold"},
		},
		Targets: []*TargetNode{
			{
				ID: "primary",
				Config: TargetConfig{
					Provider: "openai",
					Model:    "gpt-4o",
					Metadata: map[string]string{"tier": "platinum"},
				},
			},
			{
				ID: "backup",
				Config: TargetConfig{
					Provider:      "anthropic",
					Model:         "claude-sonnet",
					RetryAttempts: intPtr(1),
				},
			},
		},
	}

	got, err := ResolveTargets(root)
	if err != nil {
		t.Fatalf("ResolveTargets: %v", err)
	}
	if len(got) != 2 {
		t.Fatalf("len = %d, want 2", len(got))
	}
	if got[0].RetryAttempts != 3 || got[0].TimeoutMS != 5000 || got[0].CacheMode != "semantic" {
		t.Fatalf("primary inherited mismatch: %+v", got[0])
	}
	if got[0].Metadata["env"] != "prod" || got[0].Metadata["tier"] != "platinum" {
		t.Fatalf("primary metadata mismatch: %+v", got[0].Metadata)
	}
	if got[1].RetryAttempts != 1 || got[1].TimeoutMS != 5000 {
		t.Fatalf("backup override mismatch: %+v", got[1])
	}
}

func TestPortkeyResolveTargetsCycleRejected(t *testing.T) {
	a := &TargetNode{ID: "a"}
	b := &TargetNode{ID: "b", Targets: []*TargetNode{a}}
	a.Targets = []*TargetNode{b}

	_, err := ResolveTargets(a)
	if !errors.Is(err, ErrTargetCycle) {
		t.Fatalf("err = %v, want ErrTargetCycle", err)
	}
}
