package gateway

import (
	"context"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func adjudicateOpCount(srv *Server) uint64 {
	_, ops := srv.metrics.snapshot()
	var n uint64
	for _, op := range ops {
		if op.key.operation == "adjudicate" {
			n += op.val.count
		}
	}
	return n
}

func TestRestoreFallThroughAdjudicatesOnce(t *testing.T) {
	srv := newTestServer(t)
	const trace = "restore-fallthrough-once"
	calls := []agent.ToolCall{wireGateRestoreCall("c-fallthrough", "0000000000000000000000000000000000000000000000000000000000000000")}

	before := adjudicateOpCount(srv)
	_, adjs, _, served, hits := srv.adjudicateProposedServed(context.Background(), calls, trace)

	if hits != 0 {
		t.Fatalf("served hits = %d, want 0 (unknown handle must not serve); served=%q", hits, served)
	}
	if len(adjs) != 1 {
		t.Fatalf("adjudications = %+v, want exactly one for the restore call", adjs)
	}
	if got := adjudicateOpCount(srv) - before; got != 1 {
		t.Fatalf("adjudicate calls for one restore fall-through = %d, want 1", got)
	}
}

func TestRestoreServedInlineAdjudicatesOnce(t *testing.T) {
	srv := newTestServer(t)
	registerTestAdjudicator(t, 0, restoreDeferAdj{})
	const trace = "restore-served-inline-once"
	id := wireGateTombstone(t, srv, trace, "the dropped originating task (served once)")

	before := adjudicateOpCount(srv)
	calls := []agent.ToolCall{wireGateRestoreCall("c-served-once", id)}
	_, adjs, _, served, hits := srv.adjudicateProposedServed(context.Background(), calls, trace)

	if hits != 1 {
		t.Fatalf("served hits = %d, want 1: a deferring adjudicator must keep the restore served; served=%q", hits, served)
	}
	if len(adjs) != 1 || adjs[0].Verdict.Reason != "SERVED_INLINE" {
		t.Fatalf("adjudications = %+v, want one SERVED_INLINE", adjs)
	}
	if got := adjudicateOpCount(srv) - before; got != 1 {
		t.Fatalf("adjudicate calls for one inline-served restore = %d, want 1", got)
	}
}
