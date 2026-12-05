package gateway

import (
	"context"
	"errors"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/ctxplan"
)

func injectPlanner(t *testing.T, srv *Server, trace string, msgs []agent.Message) *agent.SessionPlanner {
	t.Helper()
	planner := agent.NewSessionPlanner(64)
	planner.RenderTurn(context.Background(), msgs) // lowers every message into the lossless store
	srv.sessionPlannerMu.Lock()
	if srv.sessionPlanners == nil {
		srv.sessionPlanners = make(map[string]*agent.SessionPlanner)
	}
	srv.sessionPlanners[trace] = planner
	srv.sessionPlannerMu.Unlock()
	return planner
}

func TestRestoreContext_CtxviewElisionSource(t *testing.T) {
	srv := newTestServer(t)
	trace := srv.traceFor("t-ctxview")
	const elided = "the ORIGINATING task the planned-view rewrite elided from the passthrough"
	injectPlanner(t, srv, trace, []agent.Message{
		{Role: agent.RoleSystem, Content: "system preamble"},
		{Role: agent.RoleUser, Content: elided},
		{Role: agent.RoleUser, Content: "a later, resident turn"},
	})

	digest := ctxplan.Digest([]byte(elided))
	got, err := srv.restoreContext("", ContextRestoreRequest{ID: digest, TraceID: trace})
	if err != nil {
		t.Fatalf("restoreContext ctxview source: unexpected err %v", err)
	}
	if got.Bytes != elided {
		t.Fatalf("restored bytes = %q, want the verbatim elided span %q", got.Bytes, elided)
	}
	if got.Provenance != "WITNESSED" {
		t.Fatalf("provenance = %q, want WITNESSED (fak authored the drop, never a guess)", got.Provenance)
	}
	if got.ID != digest {
		t.Fatalf("echoed id = %q, want %q", got.ID, digest)
	}
}

func TestRestoreContext_CtxviewMissFallsThrough(t *testing.T) {
	srv := newTestServer(t)
	trace := srv.traceFor("t-ctxview-miss")
	injectPlanner(t, srv, trace, []agent.Message{
		{Role: agent.RoleUser, Content: "only span"},
	})
	unknown := ctxplan.Digest([]byte("a span no store holds"))
	_, err := srv.restoreContext("", ContextRestoreRequest{ID: unknown, TraceID: trace})
	if !errors.Is(err, ErrRestoreMiss) {
		t.Fatalf("unknown digest: err = %v, want ErrRestoreMiss", err)
	}
}

func TestRestoreContext_NoPlannerIsMiss(t *testing.T) {
	srv := newTestServer(t)
	trace := srv.traceFor("t-no-planner")
	digest := ctxplan.Digest([]byte("anything"))
	_, err := srv.restoreContext("", ContextRestoreRequest{ID: digest, TraceID: trace})
	if !errors.Is(err, ErrRestoreMiss) {
		t.Fatalf("no-planner trace: err = %v, want ErrRestoreMiss", err)
	}
}
