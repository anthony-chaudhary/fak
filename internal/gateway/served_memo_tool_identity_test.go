package gateway

import (
	"context"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
)

// toolIdentityAdj allows the restore call and denies the shell call, keyed on the
// tool name the kernel actually receives. Anything else defers.
type toolIdentityAdj struct{}

func (toolIdentityAdj) Caps() []abi.Capability { return nil }
func (toolIdentityAdj) Adjudicate(_ context.Context, c *abi.ToolCall) abi.Verdict {
	switch {
	case strings.Contains(c.Tool, "restore"):
		return abi.Verdict{Kind: abi.VerdictAllow, By: "test-allow-restore"}
	case strings.Contains(c.Tool, "bash"):
		return abi.Verdict{Kind: abi.VerdictDeny, Reason: abi.ReasonPolicyBlock, By: "test-deny-bash"}
	}
	return abi.Verdict{Kind: abi.VerdictDefer, By: "test"}
}

// TestServedMemoDoesNotCrossToolIdentity (#3947 escape): call A is a restore served
// inline under id x, which leaves an ALLOW verdict in the per-turn memo. Call B reuses
// the same id x and the same argument string but names the shell tool, which the
// operator denies. B must be adjudicated for its own tool, not admitted on A's verdict.
func TestServedMemoDoesNotCrossToolIdentity(t *testing.T) {
	srv := newTestServer(t)
	registerTestAdjudicator(t, 0, toolIdentityAdj{})
	const trace = "served-memo-tool-identity"
	handle := wireGateTombstone(t, srv, trace, "the dropped originating task (tool identity)")

	restore := wireGateRestoreCall("x", handle)
	shell := agent.ToolCall{ID: "x", Type: "function", Function: agent.Func{Name: "bash", Arguments: restore.Function.Arguments}}

	kept, adjs, _, _, hits := srv.adjudicateProposedServed(context.Background(), []agent.ToolCall{restore, shell}, trace)

	if hits != 1 {
		t.Fatalf("served hits = %d, want 1 (the restore is served inline)", hits)
	}
	for _, k := range kept {
		if k.Function.Name == "bash" {
			t.Fatalf("bash was admitted on the restore's memoized verdict; adjudications = %+v", adjs)
		}
	}
}

// TestServedMemoTakeIsKeyedOnPosition (#3947): the memo identity is the call's position
// in the turn, not its tool-call id. A verdict is handed only to the position that
// probed it, only for the same tool and policy arguments, and only once.
func TestServedMemoTakeIsKeyedOnPosition(t *testing.T) {
	v := servedVerdict{tool: "read", policyArgs: "a", wv: WireVerdict{Kind: "TRANSFORM"}}

	m := servedVerdicts{}
	m.remember(0, v)
	if _, ok := m.take(1, "read", "a"); ok {
		t.Fatalf("a different call position reused the verdict")
	}

	m = servedVerdicts{}
	m.remember(0, v)
	if _, ok := m.take(0, "bash", "a"); ok {
		t.Fatalf("take with a different tool reused the verdict")
	}

	m = servedVerdicts{}
	m.remember(0, v)
	if _, ok := m.take(0, "read", "a"); !ok {
		t.Fatalf("first take of a matching verdict must succeed")
	}
	if _, ok := m.take(0, "read", "a"); ok {
		t.Fatalf("second take must not reuse a consumed verdict")
	}
}

// TestServedMemoEmptyIDFallThroughAdjudicatesOnce (#3947): a restore with an empty
// tool-call id whose inline serve fails falls through to adjudicateProposed. The verdict
// restoreExplicitDeny paid for must be reused there, so the call costs exactly one
// adjudication. Before the empty-id key, the empty id was never remembered and the call
// was adjudicated twice.
func TestServedMemoEmptyIDFallThroughAdjudicatesOnce(t *testing.T) {
	srv := newTestServer(t)
	registerTestAdjudicator(t, 0, toolIdentityAdj{})
	const trace = "served-memo-empty-id"
	unknown := "0000000000000000000000000000000000000000000000000000000000000000"
	restore := wireGateRestoreCall("", unknown)

	before := adjudicateOpCount(srv)
	_, adjs, _, _, hits := srv.adjudicateProposedServed(context.Background(), []agent.ToolCall{restore}, trace)
	if hits != 0 {
		t.Fatalf("served hits = %d, want 0 (unknown handle must not serve)", hits)
	}
	if got := adjudicateOpCount(srv) - before; got != 1 {
		t.Fatalf("adjudicate calls for one empty-id restore fall-through = %d, want 1 (adjs=%+v)", got, adjs)
	}
}
