package gateway

// served_memo_position_test.go — #3947 escape regression.
//
// The served-hit verdict memo used to key a call by its tool-call id, falling back to
// tool+args when the id was empty. A call that was never probed could then consume the
// verdict of a different call that shared its id (or its empty id and its post-strip
// arguments), and be admitted on that verdict with zero adjudication of its own. The
// memo is now keyed by the call's position in the turn, so only the exact call that
// was probed can reuse its verdict. Every case below sends a probed call followed by a
// model-cache-control call (_fak_max_age_ms: 0 strips to the probe's arguments) that must
// be adjudicated fresh.

import (
	"context"
	"encoding/json"
	"sync/atomic"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

// withModelCacheMarker returns args with one _fak_* marker set, as a model would send it.
func withModelCacheMarker(t *testing.T, args, key string, val any) string {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal([]byte(args), &m); err != nil {
		t.Fatalf("args %q: %v", args, err)
	}
	m[key] = val
	b, err := json.Marshal(m)
	if err != nil {
		t.Fatalf("marshal args: %v", err)
	}
	return string(b)
}

// assertProbedAndFreshAdjudicated runs one probed restore and one forced-fresh restore
// on the same handle and asserts the fresh call is adjudicated on its own: the probe
// costs one adjudicate call and the fresh call costs another.
func assertProbedAndFreshAdjudicated(t *testing.T, probeID, freshID string) {
	t.Helper()
	srv := newTestServer(t)
	registerTestAdjudicator(t, 0, toolIdentityAdj{})
	const trace = "served-memo-position"
	handle := wireGateTombstone(t, srv, trace, "the dropped originating task (position memo)")

	probe := wireGateRestoreCall(probeID, handle)
	fresh := wireGateRestoreCall(freshID, handle)
	fresh.Function.Arguments = withModelCacheMarker(t, fresh.Function.Arguments, fakMaxAgeMSMarker, 0)

	before := adjudicateOpCount(srv)
	_, _, _, _, hits := srv.adjudicateProposedServed(context.Background(), []agent.ToolCall{probe, fresh}, trace)
	if hits != 1 {
		t.Fatalf("served hits = %d, want 1 (the probed restore is served inline)", hits)
	}
	if got := adjudicateOpCount(srv) - before; got != 2 {
		t.Fatalf("adjudicate calls = %d, want 2 (one probe for the served restore, one fresh adjudication for the forced-fresh call)", got)
	}
}

// TestServedMemoEmptyIDForceFreshIsAdjudicated: both calls have an empty id. The
// forced-fresh call never probed, so it must not consume the probe's verdict.
func TestServedMemoEmptyIDForceFreshIsAdjudicated(t *testing.T) {
	assertProbedAndFreshAdjudicated(t, "", "")
}

// TestServedMemoDuplicateIDForceFreshIsAdjudicated: both calls share the non-empty id
// "dup" the model reused. The forced-fresh call never probed, so the id must not hand it
// the probe's verdict.
func TestServedMemoDuplicateIDForceFreshIsAdjudicated(t *testing.T) {
	assertProbedAndFreshAdjudicated(t, "dup", "dup")
}

// TestServedMemoMaxAgeDeclineIsAdjudicated: a warm vDSO read is served for the first
// call. The second, identical call carries _fak_max_age_ms: 1 against a fill older than
// that, so its inline serve is declined before any probe. It must be adjudicated fresh
// rather than admitted on the first call's probe verdict.
func TestServedMemoMaxAgeDeclineIsAdjudicated(t *testing.T) {
	calls := &atomic.Int32{}
	transform := &atomic.Bool{}
	srv := newCountingServedServer(t, countingServedAdj{calls: calls, transform: transform})
	const tool, args = "get_doc", `{"id":"refund-policy"}`

	warmServedRead(t, srv, tool, args) // fills tier-2 while ALLOW.
	time.Sleep(20 * time.Millisecond)  // the fill is now older than the 1 ms max age below.

	calls.Store(0)
	proposeMessagesTurn(t, srv, []agent.ToolCall{
		{ID: "", Type: "function", Function: agent.Func{Name: "get_cold", Arguments: `{"id":"cold"}`}},
	})
	perAdjudication := calls.Load()
	if perAdjudication == 0 {
		t.Fatalf("baseline: adjudicator never invoked for a cold call")
	}

	declined := withModelCacheMarker(t, args, fakMaxAgeMSMarker, 1)
	calls.Store(0)
	proposeMessagesTurn(t, srv, []agent.ToolCall{
		{ID: "", Type: "function", Function: agent.Func{Name: tool, Arguments: args}},
		{ID: "", Type: "function", Function: agent.Func{Name: tool, Arguments: declined}},
	})
	if got, want := calls.Load(), 2*perAdjudication; got != want {
		t.Fatalf("adjudicator invocations = %d, want %d (the probed hit once, the max-age-declined call adjudicated fresh)", got, want)
	}
}
