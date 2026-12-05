package gateway

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/ctxplan"
)

type operatorRestoreDenyAdj struct{}

func (operatorRestoreDenyAdj) Caps() []abi.Capability { return nil }
func (operatorRestoreDenyAdj) Adjudicate(_ context.Context, c *abi.ToolCall) abi.Verdict {
	if c.Tool == "fak_context_restore" {
		return abi.Verdict{Kind: abi.VerdictDeny, Reason: abi.ReasonPolicyBlock, By: "operator-deny"}
	}
	return abi.Verdict{Kind: abi.VerdictDefer, By: "test"}
}

func TestRestoreExplicitDenyRefusesInlineServe(t *testing.T) {
	srv := newTestServer(t)
	registerTestAdjudicator(t, 0, operatorRestoreDenyAdj{})
	t.Cleanup(abi.ResetForTest)
	const trace = "restore-explicit-deny"
	id := wireGateTombstone(t, srv, trace, "the dropped originating task (explicit deny)")

	before := srv.AdjudicationSummary().CompactionRestoredTurns

	calls := []agent.ToolCall{wireGateRestoreCall("c-deny", id)}
	_, adjs, _, served, hits := srv.adjudicateProposedServed(context.Background(), calls, trace)

	if hits != 0 {
		t.Fatalf("served hits = %d, want 0: an explicit Deny must refuse the restore serve", hits)
	}
	if strings.Contains(served, "[fak: restored context") {
		t.Fatalf("served text %q carries a restore banner despite an explicit Deny", served)
	}
	if got := srv.AdjudicationSummary().CompactionRestoredTurns; got != before {
		t.Fatalf("CompactionRestoredTurns = %d, want %d (restoreContext must not run)", got, before)
	}
	if len(adjs) != 1 || adjs[0].Admitted || adjs[0].Verdict.Kind != "DENY" || adjs[0].Verdict.Reason != "POLICY_BLOCK" {
		t.Fatalf("adjudication = %+v, want one POLICY_BLOCK DENY refusal", adjs)
	}
}

func wireGateRestoreCall(callID, handle string) agent.ToolCall {
	args, err := json.Marshal(ContextRestoreRequest{ID: handle})
	if err != nil {
		panic(err) // marshal of a plain struct cannot fail
	}
	return agent.ToolCall{
		ID: callID, Type: "function",
		Function: agent.Func{Name: "fak_context_restore", Arguments: string(args)},
	}
}

func wireGateToolDefs(withRestore bool) []agent.ToolDef {
	defs := []agent.ToolDef{
		{Type: "function", Function: agent.ToolDefFunction{Name: "read", Description: "read a file"}},
		{Type: "function", Function: agent.ToolDefFunction{Name: "bash", Description: "run a shell command"}},
		{Type: "function", Function: agent.ToolDefFunction{Name: "edit", Description: "edit a file"}},
	}
	if withRestore {
		defs = append(defs, agent.ToolDef{
			Type: "function",
			Function: agent.ToolDefFunction{
				Name:        "mcp__fak_guard__fak_context_restore",
				Description: "restore a tombstoned context span by id",
			},
		})
	}
	return defs
}

func wireGateTombstone(t *testing.T, srv *Server, trace, seed string) string {
	t.Helper()
	taskBytes := []byte(seed)
	id := ctxplan.Digest(taskBytes)
	srv.stashRestore(trace, id, seed, taskBytes)
	return id
}

func TestRestoreWireGateInertWireDeclinesBanner(t *testing.T) {
	srv := newTestServer(t)
	const trace = "wire-gate-inert-decline"
	const invented = "d43f9a170e2f039d7170365c7b964c0af76033d6a43440f9d3fd6f15f7b15893"

	before := srv.AdjudicationSummary().CompactionRestoredTurns

	ctx := withClientToolSchemas(context.Background(), wireGateToolDefs(false))
	calls := []agent.ToolCall{wireGateRestoreCall("c-inert", invented)}

	kept, adjs, _, served, hits := srv.adjudicateProposedServed(ctx, calls, trace)

	if hits != 0 {
		t.Fatalf("served hits = %d, want 0 on a wire with no restore affordance", hits)
	}
	if strings.Contains(served, "[fak: restored context") {
		t.Fatalf("served text fabricated a restore banner on a non-restore wire: %q", served)
	}
	if !strings.Contains(served, "tool call") || !strings.Contains(served, "not a shell command") {
		t.Fatalf("served text %q lacks a tool-call-not-shell-command correction", served)
	}
	if strings.Contains(served, invented) {
		t.Fatalf("declined restore leaked the invented handle %s into served text: %q", invented, served)
	}
	if got := srv.AdjudicationSummary().CompactionRestoredTurns; got != before {
		t.Fatalf("CompactionRestoredTurns moved %d -> %d on a declined restore; want unchanged", before, got)
	}
	if len(kept) != 0 {
		t.Fatalf("kept = %d calls, want 0 (the guard served the correction inline instead of forwarding)", len(kept))
	}
	if len(adjs) != 1 {
		t.Fatalf("adjudications = %d, want 1", len(adjs))
	}
	if adjs[0].Admitted {
		t.Fatalf("verdict %+v: a declined restore must not be admitted", adjs[0])
	}
}

func TestRestoreWireGateAdvertisedWireStillServes(t *testing.T) {
	srv := newTestServer(t)
	const trace = "wire-gate-advertised-serve"
	id := wireGateTombstone(t, srv, trace, "the dropped originating task (advertised wire)")

	before := srv.AdjudicationSummary().CompactionRestoredTurns

	ctx := withClientToolSchemas(context.Background(), wireGateToolDefs(true))
	calls := []agent.ToolCall{wireGateRestoreCall("c-adv", id)}

	kept, adjs, _, served, hits := srv.adjudicateProposedServed(ctx, calls, trace)

	if hits != 1 {
		t.Fatalf("served hits = %d, want 1 on a wire that advertises the restore affordance", hits)
	}
	if !strings.Contains(served, "[fak: restored context id="+id+"]") {
		t.Fatalf("served text %q must carry the banner naming the requested handle %s", served, id)
	}
	if len(kept) != 0 {
		t.Fatalf("kept = %d calls, want 0 (a served hit is not forwarded)", len(kept))
	}
	if got := srv.AdjudicationSummary().CompactionRestoredTurns; got != before+1 {
		t.Fatalf("CompactionRestoredTurns = %d, want %d (one genuine restore)", got, before+1)
	}
	if len(adjs) != 1 || adjs[0].Verdict.Reason != "SERVED_INLINE" {
		t.Fatalf("adjudication = %+v, want one SERVED_INLINE", adjs)
	}
}

func TestRestoreWireGateFailOpenOnAbsentSchemas(t *testing.T) {
	srv := newTestServer(t)
	const trace = "wire-gate-fail-open"
	id := wireGateTombstone(t, srv, trace, "the dropped originating task (no schemas ctx)")

	before := srv.AdjudicationSummary().CompactionRestoredTurns

	calls := []agent.ToolCall{wireGateRestoreCall("c-failopen", id)}

	kept, _, _, served, hits := srv.adjudicateProposedServed(context.Background(), calls, trace)

	if hits != 1 {
		t.Fatalf("served hits = %d, want 1 (fail-open: no schemas ctx keeps the historical serve)", hits)
	}
	if !strings.Contains(served, "[fak: restored context id="+id+"]") {
		t.Fatalf("served text %q must carry the banner naming the requested handle %s", served, id)
	}
	if len(kept) != 0 {
		t.Fatalf("kept = %d calls, want 0 (a served hit is not forwarded)", len(kept))
	}
	if got := srv.AdjudicationSummary().CompactionRestoredTurns; got != before+1 {
		t.Fatalf("CompactionRestoredTurns = %d, want %d (one genuine restore)", got, before+1)
	}
}

func TestRestoreWireGateShellShapedCallNeverBanners(t *testing.T) {
	srv := newTestServer(t)
	const trace = "wire-gate-shell-shape"
	id := wireGateTombstone(t, srv, trace, "a stashed span the model never legitimately asked for")

	before := srv.AdjudicationSummary().CompactionRestoredTurns

	ctx := withClientToolSchemas(context.Background(), wireGateToolDefs(false))
	calls := []agent.ToolCall{{
		ID: "c-bash", Type: "function",
		Function: agent.Func{
			Name:      "bash",
			Arguments: `{"command":"go run ./cmd/fak-sync context restore ` + id + ` 2>&1 | head -120"}`,
		},
	}}

	_, adjs, _, served, hits := srv.adjudicateProposedServed(ctx, calls, trace)

	if hits != 0 {
		t.Fatalf("served hits = %d, want 0: a bash call is not a guard-served restore", hits)
	}
	if strings.Contains(served, "[fak: restored context") {
		t.Fatalf("guard fabricated a restore banner for a shell call on the openai wire: %q", served)
	}
	for _, a := range adjs {
		if a.Verdict.Reason == "SERVED_INLINE" {
			t.Fatalf("adjudication %+v cites SERVED_INLINE: a bash call must never be served inline as a restore", a)
		}
	}
	if got := srv.AdjudicationSummary().CompactionRestoredTurns; got != before {
		t.Fatalf("CompactionRestoredTurns moved %d -> %d for a shell-shaped call; want unchanged", before, got)
	}
}

func TestRestoreWireGateCorrectionNeverNamesInventedHandle(t *testing.T) {
	srv := newTestServer(t)
	const trace = "wire-gate-no-invented-handle"
	const invented = "d43f9a170e2f039d7170365c7b964c0af76033d6a43440f9d3fd6f15f7b15893"

	ctx := withClientToolSchemas(context.Background(), wireGateToolDefs(false))
	calls := []agent.ToolCall{wireGateRestoreCall("c-invent", invented)}

	_, _, _, served, hits := srv.adjudicateProposedServed(ctx, calls, trace)

	if hits != 0 {
		t.Fatalf("served hits = %d, want 0 for an invented handle on a non-restore wire", hits)
	}
	if strings.Contains(served, invented) {
		t.Fatalf("served text %q names the invented handle %s — a declined restore must never read as a success for that id", served, invented)
	}
	if strings.Contains(served, "[fak: restored context") {
		t.Fatalf("served text %q carries a restore banner for an invented handle", served)
	}
}
