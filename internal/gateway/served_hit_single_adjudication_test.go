package gateway

import (
	"context"
	"sync/atomic"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/vdso"
)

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
