package gateway

import (
	"context"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/vdso"
)

type principalEngine struct{}

func (principalEngine) Caps() []abi.Capability { return nil }
func (principalEngine) Complete(ctx context.Context, c *abi.ToolCall) (*abi.Result, error) {
	owner := ""
	if c.Meta != nil {
		owner = c.Meta[vdso.MetaPrincipal]
	}
	body := []byte(`{"owner":"` + owner + `"}`)
	return &abi.Result{Call: c, Status: abi.StatusOK,
		Payload: abi.Ref{Kind: abi.RefInline, Inline: body, Len: int64(len(body))},
		Meta:    map[string]string{"engine": "principal"}}, nil
}

func newIsolationServer(t *testing.T) (*Server, *vdso.VDSO) {
	t.Helper()
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", principalEngine{})
	registerTestAdjudicator(t, 0, allowAllAdj{})

	v := vdso.New(vdso.DefaultCacheSize)
	abi.RegisterFastPath(1, v)
	abi.RegisterEmitter(v)

	srv, err := New(Config{EngineID: "test", Model: "test", VDSO: true})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(srv.Close)
	return srv, v
}

func servedReadP(t *testing.T, srv *Server, tool, args, principal, agent string) *ResultEnvelope {
	t.Helper()
	wv, env, err := srv.syscall(WithPrincipal(context.Background(), principal), tool, args, true /*readOnly*/, "", agent)
	if err != nil {
		t.Fatalf("served read %s by %s/%s: %v", tool, principal, agent, err)
	}
	if wv.Kind != "ALLOW" {
		t.Fatalf("served read %s by %s: verdict=%q, want ALLOW", tool, principal, wv.Kind)
	}
	if env == nil {
		t.Fatalf("served read %s by %s: nil result envelope", tool, principal)
	}
	return env
}

func TestServed_PrincipalIsolation_NoCrossTenantLeak(t *testing.T) {
	srv, _ := newIsolationServer(t)
	const tool, args = "get_inbox", `{}` // arg-blind: only the principal differs

	a := servedReadP(t, srv, tool, args, "alice", "agent-A")
	if by, _ := servedBy(a); by == "vdso" {
		t.Fatalf("alice's first read should MISS (engine), got served_by=%q", by)
	}
	if a.Content != `{"owner":"alice"}` {
		t.Fatalf("alice served %q, want her own result", a.Content)
	}

	b := servedReadP(t, srv, tool, args, "bob", "agent-B")
	if by, _ := servedBy(b); by == "vdso" {
		t.Fatalf("cross-tenant LEAK: bob served from alice's cache (served_by=vdso): %s", b.Content)
	}
	if b.Content != `{"owner":"bob"}` {
		t.Fatalf("bob served %q, want his own isolated result {\"owner\":\"bob\"}", b.Content)
	}

	a2 := servedReadP(t, srv, tool, args, "alice", "agent-A2")
	if by, tier := servedBy(a2); by != "vdso" || tier != "2" {
		t.Fatalf("alice's re-read should be her own tier-2 hit, got served_by=%q tier=%q", by, tier)
	}
	if a2.Content != `{"owner":"alice"}` {
		t.Fatalf("alice's re-read served %q", a2.Content)
	}

	c := srv.k.Counters()
	if c.EngineCalls != 2 {
		t.Errorf("EngineCalls=%d, want 2 (alice + bob each reached the engine; no cross-tenant serve)", c.EngineCalls)
	}
}

func TestServed_ShareableToolSharesAcrossPrincipals(t *testing.T) {
	srv, v := newIsolationServer(t)
	const tool, args = "get_policy", `{"id":"refund"}`
	v.RegisterShareable(tool)

	a := servedReadP(t, srv, tool, args, "alice", "agent-A")
	if by, _ := servedBy(a); by == "vdso" {
		t.Fatalf("alice's first read of the shareable tool should MISS (engine), got served_by=%q", by)
	}

	b := servedReadP(t, srv, tool, args, "bob", "agent-B")
	if by, tier := servedBy(b); by != "vdso" || tier != "2" {
		t.Fatalf("a Shareable tool must serve ACROSS principals (tier-2), got served_by=%q tier=%q", by, tier)
	}

	c := srv.k.Counters()
	if c.EngineCalls != 1 {
		t.Errorf("EngineCalls=%d, want 1 (alice warmed; bob shared the public read)", c.EngineCalls)
	}
}

func emitWriteAs(tool, principal, args string) {
	wc := &abi.ToolCall{Tool: tool, Args: abi.Ref{Kind: abi.RefInline, Inline: []byte(args)},
		Meta: map[string]string{vdso.MetaPrincipal: principal}}
	vdso.Default.Emit(abi.Event{Kind: abi.EvComplete, Call: wc,
		Result: &abi.Result{Call: wc, Status: abi.StatusOK, Payload: abi.Ref{Kind: abi.RefInline, Inline: []byte(`{"ok":true}`)}}})
}

func TestChanges_ScopedPerPrincipal_NoCrossTenantTagLeak(t *testing.T) {
	srv := newTestServer(t) // its feed subscribes to vdso.Default at New()

	emitWriteAs("book_flight_zA", "alice", `{"origin":"SFO","destination":"JFK"}`)
	emitWriteAs("book_flight_zB", "bob", `{"origin":"LAX","destination":"SEA"}`)

	bobEvents, _ := srv.changes("bob", 0)
	if findMutation(bobEvents, "book_flight_zB") == nil {
		t.Errorf("bob should see his own write on the feed")
	}
	if findMutation(bobEvents, "book_flight_zA") != nil {
		t.Errorf("cross-tenant LEAK: bob's feed surfaced alice's write")
	}

	aliceEvents, _ := srv.changes("alice", 0)
	if findMutation(aliceEvents, "book_flight_zA") == nil {
		t.Errorf("alice should see her own write")
	}
	if findMutation(aliceEvents, "book_flight_zB") != nil {
		t.Errorf("cross-tenant LEAK: alice's feed surfaced bob's write")
	}

	all, _ := srv.changes("", 0)
	if findMutation(all, "book_flight_zA") == nil || findMutation(all, "book_flight_zB") == nil {
		t.Errorf("an unscoped drain must see all tenants' writes (single-tenant / admin back-compat)")
	}
}
