package gateway

import (
	"context"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/vdso"
)

type allowAllAdj struct{}

func (allowAllAdj) Caps() []abi.Capability { return nil }
func (allowAllAdj) Adjudicate(ctx context.Context, c *abi.ToolCall) abi.Verdict {
	return abi.Verdict{Kind: abi.VerdictAllow, By: "test-allow-all"}
}

func newSharingServer(t *testing.T, gran vdso.Granularity) (*Server, *vdso.VDSO) {
	t.Helper()
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, allowAllAdj{})

	v := vdso.New(vdso.DefaultCacheSize)
	v.SetGranularity(gran)
	abi.RegisterFastPath(1, v) // *VDSO.Lookup covers all three tiers
	abi.RegisterEmitter(v)     // fills tier-2 from EvComplete + bumps epochs on writes

	srv, err := New(Config{EngineID: "test", Model: "test", VDSO: true})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(srv.Close)
	return srv, v
}

func servedRead(t *testing.T, srv *Server, tool, args, agent string) *ResultEnvelope {
	t.Helper()
	wv, env, err := srv.syscall(context.Background(), tool, args, true /*readOnly*/, "", agent)
	if err != nil {
		t.Fatalf("served read %s by %s: %v", tool, agent, err)
	}
	if wv.Kind != "ALLOW" {
		t.Fatalf("served read %s by %s: verdict=%q, want ALLOW", tool, agent, wv.Kind)
	}
	if env == nil {
		t.Fatalf("served read %s by %s: nil result envelope", tool, agent)
	}
	return env
}

func servedBy(env *ResultEnvelope) (by, tier string) {
	if env == nil || env.Meta == nil {
		return "", ""
	}
	return env.Meta["served_by"], env.Meta["tier"]
}

func TestServed_CrossAgentTier2Hit(t *testing.T) {
	srv, _ := newSharingServer(t, vdso.Global)
	const tool, args = "get_doc", `{"id":"refund-policy"}`

	a := servedRead(t, srv, tool, args, "agent-A")
	if by, _ := servedBy(a); by == "vdso" {
		t.Fatalf("agent A first read should MISS (engine), got served_by=%q", by)
	}

	for _, agent := range []string{"agent-B", "agent-C"} {
		env := servedRead(t, srv, tool, args, agent)
		by, tier := servedBy(env)
		if by != "vdso" || tier != "2" {
			t.Fatalf("%s should be a cross-agent tier-2 hit, got served_by=%q tier=%q", agent, by, tier)
		}
	}

	c := srv.k.Counters()
	if c.VDSOHits != 2 {
		t.Errorf("VDSOHits=%d, want 2 (agent-B + agent-C served from A's fill)", c.VDSOHits)
	}
	if c.EngineCalls != 1 {
		t.Errorf("EngineCalls=%d, want 1 (only agent A's cold read reached the engine)", c.EngineCalls)
	}
	hitRate := float64(c.VDSOHits) / float64(c.Submits)
	t.Logf("cross-agent served hit-rate = %d/%d = %.2f (uplift: 3 reads, 1 engine call)", c.VDSOHits, c.Submits, hitRate)
	if hitRate <= 0 {
		t.Errorf("cross-agent hit-rate must be > 0 on the served path, got %.2f", hitRate)
	}
}

func TestServed_ScopedInvalidationSparesPeer(t *testing.T) {
	installEmptyTestLeaseAuthority(t)
	srv, _ := newSharingServer(t, vdso.Resource)
	const (
		route1 = `{"origin":"SFO","destination":"JFK"}`                                                      // entity flights:SFO-JFK
		route2 = `{"origin":"LAX","destination":"SEA","file_path":"internal/gateway/testdata/booking.json"}` // entity flights:LAX-SEA
		read   = "search_direct_flight"
		book   = "write_book_flight"
	)

	servedRead(t, srv, read, route1, "agent-A") // miss -> fill route1
	servedRead(t, srv, read, route2, "agent-A") // miss -> fill route2
	if by, tier := servedBy(servedRead(t, srv, read, route1, "agent-B")); by != "vdso" || tier != "2" {
		t.Fatalf("peer read of route1 should be a tier-2 hit before any write, got served_by=%q tier=%q", by, tier)
	}
	if by, tier := servedBy(servedRead(t, srv, read, route2, "agent-B")); by != "vdso" || tier != "2" {
		t.Fatalf("peer read of route2 should be a tier-2 hit before any write, got served_by=%q tier=%q", by, tier)
	}

	tc, err := srv.buildCall(context.Background(), book, route2, false /*readOnly*/, "", "agent-writer")
	if err != nil {
		t.Fatalf("build booking: %v", err)
	}
	result, verdict := srv.k.Syscall(context.Background(), tc)
	if verdict.Kind != abi.VerdictAllow || result == nil {
		t.Fatalf("kernel booking verdict=%+v result=%+v, want ALLOW", verdict, result)
	}

	if by, tier := servedBy(servedRead(t, srv, read, route1, "agent-C")); by != "vdso" || tier != "2" {
		t.Errorf("route1 must stay warm after a write to route2 (scoped invalidation), got served_by=%q tier=%q", by, tier)
	}

	if by, _ := servedBy(servedRead(t, srv, read, route2, "agent-C")); by == "vdso" {
		t.Errorf("route2 must be invalidated by its own booking, but was served stale from cache (served_by=%q)", by)
	}
}
