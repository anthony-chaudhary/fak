package gateway

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
)

type restoreDenyAllAdj struct{}

func (restoreDenyAllAdj) Caps() []abi.Capability { return nil }
func (restoreDenyAllAdj) Adjudicate(_ context.Context, _ *abi.ToolCall) abi.Verdict {
	return abi.Verdict{Kind: abi.VerdictDeny, Reason: abi.ReasonPolicyBlock, By: "deny-all"}
}

type restoreDeferAdj struct{}

func (restoreDeferAdj) Caps() []abi.Capability { return nil }
func (restoreDeferAdj) Adjudicate(_ context.Context, _ *abi.ToolCall) abi.Verdict {
	return abi.Verdict{Kind: abi.VerdictDefer, By: "test"}
}

type restorePutFailResolver struct{}

func (restorePutFailResolver) Resolve(context.Context, abi.Ref) ([]byte, error) {
	return nil, errors.New("restore resolver unavailable")
}
func (restorePutFailResolver) Put(context.Context, []byte) (abi.Ref, error) {
	return abi.Ref{}, errors.New("restore resolver put unavailable")
}

type restorePutFailBackend struct{}

func (restorePutFailBackend) Resolver() abi.Resolver { return restorePutFailResolver{} }
func (restorePutFailBackend) Caps() []abi.Capability { return nil }

func TestRestoreExplicitDenyDefaultPostureKeepsServing(t *testing.T) {
	srv := newTestServer(t)
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	t.Cleanup(abi.ResetForTest)
	if n := len(abi.Adjudicators()); n != 0 {
		t.Fatalf("precondition: %d adjudicators registered, want none", n)
	}
	const trace = "restore-default-posture"
	id := wireGateTombstone(t, srv, trace, "the dropped originating task (default posture)")

	before := srv.AdjudicationSummary().CompactionRestoredTurns

	calls := []agent.ToolCall{wireGateRestoreCall("c-default", id)}
	_, adjs, _, served, hits := srv.adjudicateProposedServed(context.Background(), calls, trace)

	if hits != 1 {
		t.Fatalf("served hits = %d, want 1: the default posture must keep serving the restore", hits)
	}
	if !strings.Contains(served, "[fak: restored context id="+id+"]") {
		t.Fatalf("served text %q must carry the restore banner for %s", served, id)
	}
	if got := srv.AdjudicationSummary().CompactionRestoredTurns; got != before+1 {
		t.Fatalf("CompactionRestoredTurns = %d, want %d (one genuine restore)", got, before+1)
	}
	if len(adjs) != 1 || adjs[0].Verdict.Reason != "SERVED_INLINE" {
		t.Fatalf("adjudication = %+v, want one SERVED_INLINE", adjs)
	}
}

func TestRestoreExplicitDenyDenyAllAdjudicatorRefusesInlineServe(t *testing.T) {
	srv := newTestServer(t)
	registerTestAdjudicator(t, 0, restoreDenyAllAdj{})
	t.Cleanup(abi.ResetForTest)
	const trace = "restore-deny-all"
	id := wireGateTombstone(t, srv, trace, "the dropped originating task (deny-all)")

	before := srv.AdjudicationSummary().CompactionRestoredTurns

	calls := []agent.ToolCall{wireGateRestoreCall("c-denyall", id)}
	_, adjs, _, served, hits := srv.adjudicateProposedServed(context.Background(), calls, trace)

	if hits != 0 {
		t.Fatalf("served hits = %d, want 0: a deny-all adjudicator must refuse the restore serve", hits)
	}
	if strings.Contains(served, "[fak: restored context") {
		t.Fatalf("served text %q carries a restore banner under a deny-all adjudicator", served)
	}
	if got := srv.AdjudicationSummary().CompactionRestoredTurns; got != before {
		t.Fatalf("CompactionRestoredTurns = %d, want %d (restoreContext must not run)", got, before)
	}
	if len(adjs) != 1 || adjs[0].Admitted || adjs[0].Verdict.Kind != "DENY" || adjs[0].Verdict.Reason != "POLICY_BLOCK" {
		t.Fatalf("adjudication = %+v, want one POLICY_BLOCK DENY refusal", adjs)
	}
}

func TestRestoreExplicitDenyAdjudicateErrorFailsClosed(t *testing.T) {
	srv := newTestServer(t)
	registerTestAdjudicator(t, 0, restoreDeferAdj{})
	abi.RegisterRegionBackend(restorePutFailBackend{})
	t.Cleanup(abi.ResetForTest)
	const trace = "restore-adjudicate-error-closed"
	id := wireGateTombstone(t, srv, trace, "the dropped originating task (adjudicate error)")

	before := srv.AdjudicationSummary().CompactionRestoredTurns

	calls := []agent.ToolCall{wireGateRestoreCall("c-err-closed", id)}
	_, adjs, _, served, hits := srv.adjudicateProposedServed(context.Background(), calls, trace)

	if hits != 0 {
		t.Fatalf("served hits = %d, want 0: an adjudicate error with a configured rule must fail closed", hits)
	}
	if strings.Contains(served, "[fak: restored context") {
		t.Fatalf("served text %q carries a restore banner after an adjudicate error", served)
	}
	if got := srv.AdjudicationSummary().CompactionRestoredTurns; got != before {
		t.Fatalf("CompactionRestoredTurns = %d, want %d (restoreContext must not run)", got, before)
	}
	if len(adjs) != 1 || adjs[0].Admitted || adjs[0].Verdict.Kind != "DENY" || adjs[0].Verdict.Reason != "RESTORE_ADJUDICATE_ERROR" {
		t.Fatalf("adjudication = %+v, want one RESTORE_ADJUDICATE_ERROR DENY refusal", adjs)
	}
}

func TestRestoreExplicitDenyAdjudicateErrorKeepsServingWithoutAdjudicator(t *testing.T) {
	srv := newTestServer(t)
	abi.ResetForTest()
	abi.RegisterRegionBackend(restorePutFailBackend{})
	t.Cleanup(abi.ResetForTest)
	const trace = "restore-adjudicate-error-open"
	id := wireGateTombstone(t, srv, trace, "the dropped originating task (no adjudicator)")

	calls := []agent.ToolCall{wireGateRestoreCall("c-err-open", id)}
	_, _, _, served, hits := srv.adjudicateProposedServed(context.Background(), calls, trace)

	if hits != 1 {
		t.Fatalf("served hits = %d, want 1: with no adjudicator registered the restore keeps serving", hits)
	}
	if !strings.Contains(served, "[fak: restored context id="+id+"]") {
		t.Fatalf("served text %q must carry the restore banner for %s", served, id)
	}
}
