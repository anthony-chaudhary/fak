package gateway

import (
	"context"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
	"github.com/anthony-chaudhary/fak/internal/vdso"
)

func vdsoFills(v *vdso.VDSO) int64 {
	_, _, fills, _ := v.Stats()
	return fills
}

func newProxyFillServer(t *testing.T) (*Server, *vdso.VDSO) {
	t.Helper()
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, allowAllAdj{})
	abi.RegisterResultAdmitter(10, ctxmmu.New())

	v := vdso.New(vdso.DefaultCacheSize)
	v.SetGranularity(vdso.Global)
	abi.RegisterFastPath(1, v) // the served probe reads this via abi.FastPaths()
	abi.RegisterEmitter(v)     // fillVDSOFromResult emits EvComplete to this instance

	srv, err := New(Config{EngineID: "test", Model: "test", VDSO: true, VDSOProxyFill: true})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(srv.Close)
	return srv, v
}

func inboundTurn(id, tool, args, result string) []agent.Message {
	return inboundTurnWitness(id, tool, args, result, "witness-v1")
}

func inboundTurnWitness(id, tool, args, result, witness string) []agent.Message {
	return []agent.Message{
		{Role: agent.RoleUser, Content: "go"},
		{Role: agent.RoleAssistant, ToolCalls: []agent.ToolCall{
			{ID: id, Type: "function", Function: agent.Func{Name: tool, Arguments: args}},
		}},
		{Role: agent.RoleTool, ToolCallID: id, Name: tool, Content: result, Witness: witness},
	}
}

func reproposeServed(srv *Server, ctx context.Context, tool, args string) (servedHits, kept int) {
	calls := []agent.ToolCall{{ID: "re", Type: "function", Function: agent.Func{Name: tool, Arguments: args}}}
	k, _, _, _, hits := srv.adjudicateProposedServed(ctx, calls, "trace-2")
	return hits, len(k)
}

func TestProxyFill_LoopCloses(t *testing.T) {
	srv, v := newProxyFillServer(t)
	ctx := WithPrincipal(context.Background(), "tenantA")
	const tool, args, result = "get_config", `{"k":"v"}`, `{"answer":42}`

	fillsBefore := vdsoFills(v)
	if _, err := srv.admitInboundResults(ctx, inboundTurn("c1", tool, args, result), nil, "trace-1"); err != nil {
		t.Fatalf("admitInboundResults: %v", err)
	}
	fillsAfter := vdsoFills(v)
	if fillsAfter != fillsBefore+1 {
		t.Fatalf("turn 1 did not fill the vDSO from the inbound result: fills %d -> %d, want +1", fillsBefore, fillsAfter)
	}

	hits, kept := reproposeServed(srv, ctx, tool, args)
	if hits != 1 {
		t.Fatalf("turn 2: servedHits=%d, want 1 (the warmed read should be served inline)", hits)
	}
	if kept != 0 {
		t.Fatalf("turn 2: %d calls survived to the wire, want 0 (the client must NOT re-run a served read)", kept)
	}
}

func TestProxyFill_KeyCanonicalization(t *testing.T) {
	srv, _ := newProxyFillServer(t)
	ctx := WithPrincipal(context.Background(), "tenantA")
	const tool = "get_config"

	if _, err := srv.admitInboundResults(ctx, inboundTurn("c1", tool, `{"a":1,"b":2}`, `{"ok":true}`), nil, "trace-1"); err != nil {
		t.Fatalf("admitInboundResults: %v", err)
	}
	hits, kept := reproposeServed(srv, ctx, tool, `{ "b" : 2 , "a" : 1 }`)
	if hits != 1 || kept != 0 {
		t.Fatalf("canonicalized re-propose: servedHits=%d kept=%d, want 1/0 (JSON key-order/whitespace must not miss)", hits, kept)
	}
}

func TestProxyFill_WriteShapedNeverFills(t *testing.T) {
	srv, v := newProxyFillServer(t)
	ctx := WithPrincipal(context.Background(), "tenantA")
	const tool, args = "update_config", `{"k":"v"}` // "update" is write-shaped

	before := vdsoFills(v)
	if _, err := srv.admitInboundResults(ctx, inboundTurn("c1", tool, args, `{"ok":true}`), nil, "trace-1"); err != nil {
		t.Fatalf("admitInboundResults: %v", err)
	}
	after := vdsoFills(v)
	if after != before {
		t.Fatalf("a write-shaped result filled the vDSO: fills %d -> %d, want unchanged", before, after)
	}
	if hits, _ := reproposeServed(srv, ctx, tool, args); hits != 0 {
		t.Fatalf("a write-shaped tool was served inline (hits=%d), want 0", hits)
	}
}

func TestProxyFill_EmptyPrincipalNeverFills(t *testing.T) {
	srv, v := newProxyFillServer(t)
	ctx := context.Background() // NO principal
	const tool, args = "get_config", `{"k":"v"}`

	before := vdsoFills(v)
	if _, err := srv.admitInboundResults(ctx, inboundTurn("c1", tool, args, `{"ok":true}`), nil, "trace-1"); err != nil {
		t.Fatalf("admitInboundResults: %v", err)
	}
	after := vdsoFills(v)
	if after != before {
		t.Fatalf("an unattributed (empty-principal) result filled the vDSO: fills %d -> %d, want unchanged", before, after)
	}
}

func TestProxyFill_ShareableNeverFills(t *testing.T) {
	srv, v := newProxyFillServer(t)
	v.RegisterShareable("get_config")
	ctx := WithPrincipal(context.Background(), "tenantA")
	const tool, args = "get_config", `{"k":"v"}`

	before := vdsoFills(v)
	if _, err := srv.admitInboundResults(ctx, inboundTurn("c1", tool, args, `{"ok":true}`), nil, "trace-1"); err != nil {
		t.Fatalf("admitInboundResults: %v", err)
	}
	after := vdsoFills(v)
	if after != before {
		t.Fatalf("a Shareable tool was filled from a client result: fills %d -> %d, want unchanged", before, after)
	}
}

func TestProxyFill_OffByDefault(t *testing.T) {
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, allowAllAdj{})
	v := vdso.New(vdso.DefaultCacheSize)
	abi.RegisterFastPath(1, v)
	abi.RegisterEmitter(v)
	srv, err := New(Config{EngineID: "test", Model: "test", VDSO: true}) // VDSOProxyFill defaults false
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(srv.Close)

	ctx := WithPrincipal(context.Background(), "tenantA")
	before := vdsoFills(v)
	if _, err := srv.admitInboundResults(ctx, inboundTurn("c1", "get_config", `{"k":"v"}`, `{"ok":true}`), nil, "trace-1"); err != nil {
		t.Fatalf("admitInboundResults: %v", err)
	}
	after := vdsoFills(v)
	if after != before {
		t.Fatalf("proxy-fill fired with the flag OFF: fills %d -> %d, want unchanged", before, after)
	}
}

func TestProxyVDSOFillWitnesslessStaysCold(t *testing.T) {
	srv, _ := newProxyFillServer(t)
	ctx := WithPrincipal(context.Background(), "tenant-A")
	msgs := inboundTurnWitness("c1", "get_config", `{"k":"v"}`, `{"value":"old"}`, "")
	if _, err := srv.admitInboundResults(ctx, msgs, nil, "trace-witnessless"); err != nil {
		t.Fatal(err)
	}
	_, _, _, _, hits := srv.adjudicateProposedServed(ctx, []agent.ToolCall{{ID: "c2", Type: "function", Function: agent.Func{Name: "get_config", Arguments: `{"k":"v"}`}}}, "trace-probe")
	if hits != 0 {
		t.Fatalf("witnessless result warmed proxy vDSO: hits=%d", hits)
	}
}

func TestProxyVDSOFillRefutedWitnessMisses(t *testing.T) {
	srv, _ := newProxyFillServer(t)
	ctx := WithPrincipal(context.Background(), "tenant-A")
	args := `{"k":"v"}`
	if _, err := srv.admitInboundResults(ctx, inboundTurnWitness("c1", "get_config", args, `{"value":"old"}`, "resource-v1"), nil, "trace-fill"); err != nil {
		t.Fatal(err)
	}
	call := agent.ToolCall{ID: "c2", Type: "function", Function: agent.Func{Name: "get_config", Arguments: args}}
	if _, _, _, _, hits := srv.adjudicateProposedServed(ctx, []agent.ToolCall{call}, "trace-hit"); hits != 1 {
		t.Fatalf("witnessed fill did not hit before revocation: hits=%d", hits)
	}
	refute := inboundTurnWitness("c3", "get_config", args, `{"value":"new"}`, "")
	refute[2].RefutesWitness = "resource-v1"
	if _, err := srv.admitInboundResults(ctx, refute, nil, "trace-refute"); err != nil {
		t.Fatal(err)
	}
	if _, _, _, _, hits := srv.adjudicateProposedServed(ctx, []agent.ToolCall{call}, "trace-miss"); hits != 0 {
		t.Fatalf("refuted witness still served stale bytes: hits=%d", hits)
	}
}
