package gateway

import (
	"context"
	"errors"
	"fmt"
	"sync"
)

// HookStage identifies when a guardrail hook executes.
type HookStage string

const (
	HookBeforeRequest HookStage = "before_request"
	HookAfterRequest  HookStage = "after_request"
)

// HookVerdict is the outcome of a single guardrail hook invocation.
type HookVerdict struct {
	Allow   bool
	Mutated map[string]any
	Reason  string
}

// GuardrailHook evaluates a request or response payload and returns a verdict.
type GuardrailHook func(ctx context.Context, stage HookStage, payload map[string]any) (HookVerdict, error)

// HookSpec registers a named guardrail hook with failure policy.
type HookSpec struct {
	Name     string
	Stage    HookStage
	FailOpen bool
	Run      GuardrailHook
}

// ErrHookDenied is returned when a guardrail hook denies a request/response or
// fails closed on an execution error.
var ErrHookDenied = errors.New("gateway: guardrail hook denied")

// HookRegistry stores named guardrail hooks and executes them by stage.
type HookRegistry struct {
	mu    sync.RWMutex
	hooks []HookSpec
}

// NewHookRegistry creates an empty HookRegistry.
func NewHookRegistry() *HookRegistry {
	return &HookRegistry{}
}

// Register adds a HookSpec to the registry.
func (r *HookRegistry) Register(spec HookSpec) error {
	if spec.Name == "" || spec.Run == nil {
		return fmt.Errorf("%w: hook name and runner required", ErrHookDenied)
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.hooks = append(r.hooks, spec)
	return nil
}

// ExecuteSequential runs all hooks for stage in registration order, threading
// payload mutations and halting on the first denial or fail-closed error.
func (r *HookRegistry) ExecuteSequential(ctx context.Context, stage HookStage, payload map[string]any) (map[string]any, error) {
	r.mu.RLock()
	specs := make([]HookSpec, 0, len(r.hooks))
	for _, h := range r.hooks {
		if h.Stage == stage {
			specs = append(specs, h)
		}
	}
	r.mu.RUnlock()

	cur := payload
	for _, h := range specs {
		verdict, err := h.Run(ctx, stage, cur)
		if err != nil {
			if h.FailOpen {
				continue
			}
			return cur, fmt.Errorf("%w (%s): %v", ErrHookDenied, h.Name, err)
		}
		if !verdict.Allow {
			return cur, fmt.Errorf("%w (%s): %s", ErrHookDenied, h.Name, verdict.Reason)
		}
		if verdict.Mutated != nil {
			cur = verdict.Mutated
		}
	}
	return cur, nil
}
