package gateway

import (
	"context"
	"sync/atomic"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
)

type inflightSiblingAdj struct {
	srv       *Server
	calls     *atomic.Int32
	transform *atomic.Bool
	armed     *atomic.Bool
}

func (a *inflightSiblingAdj) Caps() []abi.Capability { return nil }

func (a *inflightSiblingAdj) Adjudicate(ctx context.Context, c *abi.ToolCall) abi.Verdict {
	a.calls.Add(1)
	if a.armed.CompareAndSwap(true, false) {
		a.srv.noteAdjudicationDone()
	}
	if !a.transform.Load() {
		return abi.Verdict{Kind: abi.VerdictAllow, By: "test-inflight"}
	}
	ref, _ := abi.ActiveResolver().Put(ctx, []byte(`{"redacted":true}`))
	return abi.Verdict{Kind: abi.VerdictTransform, By: "test-inflight", Payload: abi.TransformPayload{NewArgs: ref}}
}

func TestServedHitMemoReadjudicatesAfterInflightAdjudication(t *testing.T) {
	calls := &atomic.Int32{}
	transform := &atomic.Bool{}
	armed := &atomic.Bool{}
	adj := &inflightSiblingAdj{calls: calls, transform: transform, armed: armed}
	srv := newCountingServedServer(t, adj)
	adj.srv = srv
	const tool, args = "get_doc", `{"id":"refund-policy"}`

	warmServedRead(t, srv, tool, args) // fills tier-2; adjudicated while ALLOW.

	transform.Store(true)
	calls.Store(0)
	proposeMessagesTurn(t, srv, []agent.ToolCall{
		{ID: "cold", Type: "function", Function: agent.Func{Name: "get_cold", Arguments: `{"id":"cold"}`}},
	})
	perAdjudication := calls.Load()
	if perAdjudication == 0 {
		t.Fatalf("cold TRANSFORM baseline: adjudicator never invoked")
	}

	calls.Store(0)
	armed.Store(true)
	proposeMessagesTurn(t, srv, []agent.ToolCall{
		{ID: "c1", Type: "function", Function: agent.Func{Name: tool, Arguments: args}},
	})
	if armed.Load() {
		t.Fatalf("sibling injection never fired: the served hit did not reach the adjudicator")
	}
	if got := calls.Load(); got != 2*perAdjudication {
		t.Fatalf("served-hit TRANSFORM with a sibling adjudication in flight: adjudicator invoked %d times, want %d (probe, then a fresh re-adjudication; the probe verdict predates the sibling)", got, 2*perAdjudication)
	}
}
