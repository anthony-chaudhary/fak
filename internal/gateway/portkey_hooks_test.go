package gateway

import (
	"context"
	"errors"
	"testing"
)

func TestPortkeyHookRegistrySequential(t *testing.T) {
	reg := NewHookRegistry()
	if err := reg.Register(HookSpec{
		Name:  "redact-pii",
		Stage: HookBeforeRequest,
		Run: func(_ context.Context, _ HookStage, p map[string]any) (HookVerdict, error) {
			out := map[string]any{"prompt": "[REDACTED]"}
			return HookVerdict{Allow: true, Mutated: out}, nil
		},
	}); err != nil {
		t.Fatal(err)
	}
	if err := reg.Register(HookSpec{
		Name:     "optional-telemetry",
		Stage:    HookBeforeRequest,
		FailOpen: true,
		Run: func(_ context.Context, _ HookStage, _ map[string]any) (HookVerdict, error) {
			return HookVerdict{}, errors.New("collector down")
		},
	}); err != nil {
		t.Fatal(err)
	}

	got, err := reg.ExecuteSequential(context.Background(), HookBeforeRequest, map[string]any{"prompt": "secret"})
	if err != nil {
		t.Fatalf("ExecuteSequential: %v", err)
	}
	if got["prompt"] != "[REDACTED]" {
		t.Fatalf("prompt = %v, want [REDACTED]", got["prompt"])
	}

	if err := reg.Register(HookSpec{
		Name:  "strict-policy",
		Stage: HookBeforeRequest,
		Run: func(_ context.Context, _ HookStage, _ map[string]any) (HookVerdict, error) {
			return HookVerdict{Allow: false, Reason: "blocked"}, nil
		},
	}); err != nil {
		t.Fatal(err)
	}

	_, err = reg.ExecuteSequential(context.Background(), HookBeforeRequest, map[string]any{"prompt": "secret"})
	if !errors.Is(err, ErrHookDenied) {
		t.Fatalf("err = %v, want ErrHookDenied", err)
	}
}
