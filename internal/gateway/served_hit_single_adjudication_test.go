package gateway

// served_hit_single_adjudication_test.go — follow-up of #3941 (fak-private #3947).
//
// A served vDSO/reuse hit whose adjudicator chain answers TRANSFORM (a non-redirect
// rewrite) used to be adjudicated twice: once by admitServedHit while deciding whether
// the cached bytes may be served inline, and again by adjudicateProposed when the call
// fell through to the ordinary path. Stateful adjudicators advanced twice per hit and
// the adjudicate metrics were doubled. This pins the contract: one served-hit
// TRANSFORM runs exactly one adjudicator invocation.

import (
	"context"
	"sync/atomic"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/vdso"
)

// countingServedAdj counts Adjudicate invocations and, once transform is set, answers
// every call with a TRANSFORM rewrite (the verdict class under test). Before that it
// ALLOWs, so the warm read that fills the vDSO is a plain admitted call.
type countingServedAdj struct {
	calls     *atomic.Int32
	transform *atomic.Bool
}

func (a countingServedAdj) Caps() []abi.Capability { return nil }

func (a countingServedAdj) Adjudicate(ctx context.Context, c *abi.ToolCall) abi.Verdict {
	a.calls.Add(1)
	if !a.transform.Load() {
		return abi.Verdict{Kind: abi.VerdictAllow, By: "test-count"}
	}
	ref, _ := abi.ActiveResolver().Put(ctx, []byte(`{"redacted":true}`))
	return abi.Verdict{Kind: abi.VerdictTransform, By: "test-count", Payload: abi.TransformPayload{NewArgs: ref}}
}

// TestServedHitTransformAdjudicatesOnce proves a TRANSFORM verdict on a served vDSO hit
// runs the adjudicator chain exactly once for that hit. The kernel's own fold of a
// TRANSFORM costs a fixed number of Adjudicate invocations per adjudication, so the
// yardstick is a cold (non-served) TRANSFORM call of the same shape: a served hit must
// cost no more than one such adjudication, not two.
func TestServedHitTransformAdjudicatesOnce(t *testing.T) {
	calls := &atomic.Int32{}
	transform := &atomic.Bool{}
	srv := newCountingServedServer(t, countingServedAdj{calls: calls, transform: transform})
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
	proposeMessagesTurn(t, srv, []agent.ToolCall{
		{ID: "c1", Type: "function", Function: agent.Func{Name: tool, Arguments: args}},
	})
	if got := calls.Load(); got != perAdjudication {
		t.Fatalf("served-hit TRANSFORM: adjudicator invoked %d times for one hit, want %d (one adjudication, as a cold call)", got, perAdjudication)
	}
}

// newCountingServedServer wires an isolated chain with the given adjudicator in place of
// the allow-all adjudicator newSharingServer registers, plus a fresh vDSO.
func newCountingServedServer(t *testing.T, adj abi.Adjudicator) *Server {
	t.Helper()
	abi.ResetForTest()
	t.Cleanup(abi.ResetForTest)
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, adj)

	v := vdso.New(vdso.DefaultCacheSize)
	v.SetGranularity(vdso.Global)
	abi.RegisterFastPath(1, v)
	abi.RegisterEmitter(v)

	srv, err := New(Config{EngineID: "test", Model: "test", VDSO: true})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(srv.Close)
	return srv
}
