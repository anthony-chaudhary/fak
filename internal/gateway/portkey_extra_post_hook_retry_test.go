package gateway

import (
	"context"
	"errors"
	"testing"
)

func TestPortkeyExtraPostHookRetry(t *testing.T) {
	reg := NewHookRegistry()
	var hookCalls int
	if err := reg.Register(HookSpec{
		Name:  "stamp-attempt",
		Stage: HookBeforeRequest,
		Run: func(_ context.Context, _ HookStage, p map[string]any) (HookVerdict, error) {
			hookCalls++
			out := make(map[string]any, len(p)+1)
			for k, v := range p {
				out[k] = v
			}
			out["hook_pass"] = hookCalls
			return HookVerdict{Allow: true, Mutated: out}, nil
		},
	}); err != nil {
		t.Fatal(err)
	}

	var seenPass int
	attempts, err := ExecuteWithPostHookRetry(context.Background(), reg, RetryPolicy{MaxAttempts: 3}, map[string]any{"q": "hi"},
		func(_ context.Context, attempt int, transformed map[string]any) error {
			seenPass = transformed["hook_pass"].(int)
			if attempt < 2 {
				return errors.New("transient")
			}
			return nil
		})
	if err != nil {
		t.Fatalf("ExecuteWithPostHookRetry: %v", err)
	}
	if attempts != 2 || hookCalls != 2 || seenPass != 2 {
		t.Fatalf("got attempts=%d hookCalls=%d seenPass=%d, want 2/2/2", attempts, hookCalls, seenPass)
	}
}
