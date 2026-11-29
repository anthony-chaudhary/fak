package agent

import (
	"errors"
	"testing"
)

func TestUnrealWALDispatchAbortsOnPersistFailure(t *testing.T) {
	var trace []string
	boom := errors.New("disk full")

	// Failing persist must prevent LLM call and op dispatch.
	failing := NewUnrealWALDispatcher(func(ev UnrealWALEvent) error {
		return boom
	})
	if err := failing.ExecuteTurn("t1", func() error {
		trace = append(trace, "llm")
		return nil
	}); !errors.Is(err, ErrWALPersistFailed) {
		t.Fatalf("expected ErrWALPersistFailed on turn, got %v", err)
	}
	if err := failing.DispatchToolOps("t1", "c1", func() error {
		trace = append(trace, "dispatch")
		return nil
	}); !errors.Is(err, ErrWALPersistFailed) {
		t.Fatalf("expected ErrWALPersistFailed on tool ops, got %v", err)
	}
	if len(trace) != 0 {
		t.Fatalf("expected zero side effects on persist failure, got %v", trace)
	}

	// Succeeding persist records persist before side effect.
	okDisp := NewUnrealWALDispatcher(func(ev UnrealWALEvent) error {
		trace = append(trace, ev.Kind)
		return nil
	})
	if err := okDisp.ExecuteTurn("t1", func() error {
		trace = append(trace, "call_llm")
		return nil
	}); err != nil {
		t.Fatalf("unexpected turn error: %v", err)
	}
	if err := okDisp.DispatchToolOps("t1", "c1", func() error {
		trace = append(trace, "dispatch_op")
		return nil
	}); err != nil {
		t.Fatalf("unexpected dispatch error: %v", err)
	}
	want := []string{"persist_turn", "call_llm", "persist_tool_ops", "dispatch_op"}
	if len(trace) != len(want) {
		t.Fatalf("trace len mismatch: got %v want %v", trace, want)
	}
	for i := range want {
		if trace[i] != want[i] {
			t.Fatalf("trace[%d] = %q, want %q", i, trace[i], want[i])
		}
	}
}
