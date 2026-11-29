package agent

import "errors"

var ErrWALPersistFailed = errors.New("agent: write-ahead persistence failed; dispatch aborted")

// UnrealWALEvent records the strict write-ahead ordering of turn and tool
// dispatch steps.
type UnrealWALEvent struct {
	Kind   string // "persist_turn", "call_llm", "persist_tool_ops", "dispatch_op"
	TurnID string
	CallID string
}

// UnrealWALDispatcher enforces write-ahead persistence before LLM invocation
// and before tool operation dispatch.
type UnrealWALDispatcher struct {
	persist func(ev UnrealWALEvent) error
}

func NewUnrealWALDispatcher(persist func(ev UnrealWALEvent) error) *UnrealWALDispatcher {
	return &UnrealWALDispatcher{persist: persist}
}

// ExecuteTurn persists the turn record before invoking callLLM.
func (d *UnrealWALDispatcher) ExecuteTurn(turnID string, callLLM func() error) error {
	if err := d.persist(UnrealWALEvent{Kind: "persist_turn", TurnID: turnID}); err != nil {
		return errors.Join(ErrWALPersistFailed, err)
	}
	return callLLM()
}

// DispatchToolOps persists the tool-call status and its operation IDs in one
// record before invoking dispatch.
func (d *UnrealWALDispatcher) DispatchToolOps(turnID, callID string, dispatch func() error) error {
	if err := d.persist(UnrealWALEvent{Kind: "persist_tool_ops", TurnID: turnID, CallID: callID}); err != nil {
		return errors.Join(ErrWALPersistFailed, err)
	}
	return dispatch()
}
