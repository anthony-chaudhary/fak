package gateway

import (
	"context"
	"strings"
	"sync"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/modelroute"
	"github.com/anthony-chaudhary/fak/internal/vdso"
)

const routedTool = "book_flight"

type engineRecorder struct {
	mu     sync.Mutex
	seen   map[string]string
	ledger []recordedCall
	calls  []*abi.ToolCall
	served map[*abi.ToolCall]bool
}

type recordedCall struct {
	Tool      string
	Engine    string
	Principal string
}

func newEngineRecorder() *engineRecorder {
	return &engineRecorder{seen: map[string]string{}, served: map[*abi.ToolCall]bool{}}
}

func (*engineRecorder) Subscriptions() []abi.EventKind { return []abi.EventKind{abi.EvVDSOHit} }

func (r *engineRecorder) Emit(ev abi.Event) {
	if ev.Kind != abi.EvVDSOHit || ev.Call == nil {
		return
	}
	r.mu.Lock()
	r.served[ev.Call] = true
	r.mu.Unlock()
}

func (*engineRecorder) Caps() []abi.Capability { return nil }

func (r *engineRecorder) Adjudicate(_ context.Context, c *abi.ToolCall) abi.Verdict {
	r.mu.Lock()
	if _, dup := r.seen[c.Tool]; !dup {
		r.seen[c.Tool] = c.Engine
	}
	r.ledger = append(r.ledger, recordedCall{Tool: c.Tool, Engine: c.Engine, Principal: c.Meta[vdso.MetaPrincipal]})
	r.calls = append(r.calls, c)
	r.mu.Unlock()
	return abi.Verdict{Kind: abi.VerdictDefer, By: "engine-recorder"}
}

func (r *engineRecorder) count(tool string) int {
	return len(r.principalsOf(tool))
}

func (r *engineRecorder) principalsOf(tool string) []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	var out []string
	for i, rc := range r.ledger {
		if rc.Tool == tool && !r.served[r.calls[i]] {
			out = append(out, rc.Principal)
		}
	}
	return out
}

func (r *engineRecorder) records() []recordedCall {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]recordedCall, len(r.ledger))
	copy(out, r.ledger)
	return out
}

func (r *engineRecorder) route(tool string) (string, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	e, ok := r.seen[tool]
	return e, ok
}

func (r *engineRecorder) all() map[string]string {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make(map[string]string, len(r.seen))
	for k, v := range r.seen {
		out[k] = v
	}
	return out
}

func nativeParityServer(t *testing.T, m *modelroute.Manifest, roster *modelroute.Roster, routes ...string) (*Server, *engineRecorder) {
	t.Helper()
	abi.ResetForTest()
	agent.Configure()
	abi.RegisterRegionBackend(inlineBackend{})
	for _, route := range routes {
		abi.RegisterEngine(route, markerEngine{route})
	}
	rec := newEngineRecorder()
	registerTestAdjudicator(t, 0, rec)
	abi.RegisterEmitter(rec)

	srv, err := New(Config{
		EngineID: "localtools", Model: "test-model", VDSO: true,
		Native: true, NativeMaxTurns: 8,
		RouteManifest: m, RouteAccounts: roster,
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(srv.Close)
	srv.planner = agent.NewMockPlanner("test-model")
	return srv, rec
}

func driveNativeTurn(t *testing.T, s *Server, ctx context.Context) {
	t.Helper()
	req := &agent.AnthropicMessagesRequest{
		Model:     "test-model",
		MaxTokens: 256,
		Messages:  []agent.Message{{Role: agent.RoleUser, Content: "Book me a direct flight."}},
	}
	if _, err := s.runNativeArm(ctx, req, "parity-trace"); err != nil {
		t.Fatalf("runNativeArm: %v", err)
	}
}

func proxyRoute(s *Server, ctx context.Context, tool string) (string, error) {
	tc, err := s.buildCall(ctx, tool, `{"user_id":"mia_li_3668","flight_id":"HAT001"}`, false, "", "")
	if err != nil {
		return "", err
	}
	return tc.Engine, nil
}

func TestNativeLoopResolvesRouteLikeProxyPath(t *testing.T) {
	s, rec := nativeParityServer(t, pickManifest(routedTool, "guard-a"), parityRoster(), routedRoute, defaultRoute)
	const want = routedRoute
	ctx := WithPrincipal(context.Background(), "tenant-parity")

	gotProxy, err := proxyRoute(s, ctx, routedTool)
	if err != nil {
		t.Fatalf("proxy path: %v", err)
	}
	driveNativeTurn(t, s, ctx)
	gotNative, dispatched := rec.route(routedTool)
	if !dispatched {
		t.Fatalf("the owned loop never dispatched %q — no route to compare; recorder saw %v", routedTool, rec.all())
	}
	if gotNative != gotProxy {
		t.Fatalf("route divergence between serving modes: native=%q proxy=%q — a --native turn "+
			"must resolve the same engine route the proxying path resolves (#5644)", gotNative, gotProxy)
	}
	if gotProxy != want {
		t.Fatalf("proxy route = %q, want %q (the account-resolved EngineRoute)", gotProxy, want)
	}
	if gotNative == "guard-a" {
		t.Fatalf("the owned loop bound the bare plan member %q — the account roster was skipped, "+
			"which is exactly the #5644 defect", gotNative)
	}
}

func TestNativeLoopRouteParityWithoutRoster(t *testing.T) {
	s, rec := nativeParityServer(t, pickManifest(routedTool, "guard-a"), nil, "guard-a", "test")
	ctx := WithPrincipal(context.Background(), "tenant-noroster")

	gotProxy, err := proxyRoute(s, ctx, routedTool)
	if err != nil {
		t.Fatalf("proxy path: %v", err)
	}
	driveNativeTurn(t, s, ctx)
	gotNative, dispatched := rec.route(routedTool)
	if !dispatched {
		t.Fatalf("the owned loop never dispatched %q; recorder saw %v", routedTool, rec.all())
	}
	if gotNative != gotProxy || gotProxy != "guard-a" {
		t.Fatalf("no-roster parity broken: native=%q proxy=%q, want both %q (the pre-roster route)",
			gotNative, gotProxy, "guard-a")
	}
}

func TestNativeLoopRoutePrecedenceRosterNeedsManifest(t *testing.T) {
	s, rec := nativeParityServer(t, nil, parityRoster())
	ctx := WithPrincipal(context.Background(), "tenant-precedence")

	gotProxy, err := proxyRoute(s, ctx, routedTool)
	if err != nil {
		t.Fatalf("proxy path: %v", err)
	}
	driveNativeTurn(t, s, ctx)
	gotNative, dispatched := rec.route(routedTool)
	if !dispatched {
		t.Fatalf("the owned loop never dispatched %q; recorder saw %v", routedTool, rec.all())
	}
	if gotNative != "" || gotProxy != "" {
		t.Fatalf("a roster with no manifest must bind nothing on either path: native=%q proxy=%q, want both \"\"",
			gotNative, gotProxy)
	}
}

const (
	routedRoute  = "openai:openai-work/gpt-5.5" // what routedTool ("guard-a") resolves to
	defaultRoute = "local:local-box/up-test"    // what the manifest's DEFAULT plan resolves to
)

func parityRoster(principals ...string) *modelroute.Roster {
	return &modelroute.Roster{
		Version: modelroute.RosterVersion,
		Accounts: []modelroute.Account{
			{ID: "openai-work", Kind: modelroute.KindOpenAI, CredEnv: "OPENAI_WORK_API_KEY", Principals: principals},
			{ID: "local-box", Kind: modelroute.KindLocal, BaseURL: "http://127.0.0.1:11434/v1"},
		},
		Bindings: []modelroute.Binding{
			{Model: "guard-a", Account: "openai-work", UpstreamModel: "gpt-5.5"},
			{Model: "test", Account: "local-box", UpstreamModel: "up-test"},
		},
	}
}

func TestNativeLoopRouteParityAdmittedPrincipal(t *testing.T) {
	s, rec := nativeParityServer(t, pickManifest(routedTool, "guard-a"), parityRoster("acme"), routedRoute, defaultRoute)
	const want = routedRoute
	ctx := WithPrincipal(context.Background(), "acme")

	gotProxy, err := proxyRoute(s, ctx, routedTool)
	if err != nil {
		t.Fatalf("proxy path: %v", err)
	}
	driveNativeTurn(t, s, ctx)
	gotNative, dispatched := rec.route(routedTool)
	if !dispatched {
		t.Fatalf("the owned loop never dispatched %q for an ADMITTED principal; recorder saw %v", routedTool, rec.all())
	}
	if gotNative != gotProxy || gotProxy != want {
		t.Fatalf("admitted principal: native=%q proxy=%q, want both %q", gotNative, gotProxy, want)
	}
}

func TestNativeLoopRouteParityRefusesUnadmittedPrincipal(t *testing.T) {
	const unadmitted = "evil-corp"
	s, rec := nativeParityServer(t, pickManifest(routedTool, "guard-a"), parityRoster("acme"), routedRoute, defaultRoute)
	ctx := WithPrincipal(context.Background(), unadmitted)

	gotProxy, proxyErr := proxyRoute(s, ctx, routedTool)
	if proxyErr == nil {
		t.Fatalf("proxy path admitted principal %q to a restricted account (route %q)", unadmitted, gotProxy)
	}
	if !strings.Contains(proxyErr.Error(), "not admitted") || !strings.Contains(proxyErr.Error(), "openai-work") {
		t.Fatalf("proxy refusal should name the account and read as a principal refusal, got: %v", proxyErr)
	}

	driveNativeTurn(t, s, ctx)
	if gotNative, dispatched := rec.route(routedTool); dispatched {
		t.Fatalf("the owned loop dispatched %q as principal %q with route %q — it must fail "+
			"closed exactly where the proxy path does (#5332/#5644)", routedTool, unadmitted, gotNative)
	}
}

func TestNativeLoopRouteParityRefusesUnattributedCaller(t *testing.T) {
	s, _ := nativeParityServer(t, pickManifest(routedTool, "guard-a"), parityRoster("acme"), routedRoute, defaultRoute)

	gotProxy, err := proxyRoute(s, context.Background(), routedTool)
	if err == nil {
		t.Fatalf("an unattributed caller must not inherit a restricted account (route %q)", gotProxy)
	}
	if !strings.Contains(err.Error(), "<unattributed>") {
		t.Fatalf("the refusal should distinguish an unattributed caller from a wrong tenant, got: %v", err)
	}
}

const (
	scopedReadTool = "get_user_details"
	scopedReadArgs = `{"user_id":"mia_li_3668"}`
)

type readOnlyPlanner struct{}

func (readOnlyPlanner) Model() string { return "test-model" }

func (readOnlyPlanner) Complete(_ context.Context, messages []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	reads := 0
	for _, m := range messages {
		if m.Role == agent.RoleTool && m.Name == scopedReadTool {
			reads++
		}
	}
	if reads >= 2 {
		return &agent.Completion{
			Message:      agent.Message{Role: agent.RoleAssistant, Content: "Read the account twice; nothing to change."},
			FinishReason: "stop",
		}, nil
	}
	return &agent.Completion{
		Message: agent.Message{Role: agent.RoleAssistant, ToolCalls: []agent.ToolCall{{
			ID: "call_" + itoa(uint64(reads)), Type: "function",
			Function: agent.Func{Name: scopedReadTool, Arguments: scopedReadArgs},
		}}},
		FinishReason: "tool_calls",
	}, nil
}

func vdsoScopeServer(t *testing.T) (*Server, *engineRecorder) {
	t.Helper()
	s, rec := nativeParityServer(t, nil, nil)
	s.planner = readOnlyPlanner{}
	return s, rec
}

func TestNativeLoopScopesVdsoPerPrincipal(t *testing.T) {
	s, rec := vdsoScopeServer(t)
	const tenantA, tenantB = "vdso-scope-alpha", "vdso-scope-beta"

	driveNativeTurn(t, s, WithPrincipal(context.Background(), tenantA))
	afterA := rec.count(scopedReadTool)

	driveNativeTurn(t, s, WithPrincipal(context.Background(), tenantB))
	afterB := rec.count(scopedReadTool)

	if afterB == afterA {
		t.Fatalf("CROSS-TENANT vDSO LEAK (#5707): principal %q read %q with the same args as %q and "+
			"the call never reached the kernel — it was served from a tier-2 entry filled under a "+
			"DIFFERENT principal (%d dispatches before %q's turn, %d after). The owned loop must "+
			"lower its principal onto ToolCall.Meta[%q] exactly as the proxy path's buildCall does, "+
			"so one tenant can neither be served from nor fill another's entry. Ledger: %v",
			tenantB, scopedReadTool, tenantA, afterA, tenantB, afterB, vdso.MetaPrincipal, rec.records())
	}
	if got := afterB - afterA; got != 1 {
		t.Fatalf("principal %q dispatched %q %d times in one turn, want exactly 1: the loop reads it "+
			"twice with identical args, so a second dispatch means per-principal scoping DISABLED "+
			"the tier-2 dedup instead of partitioning it. Ledger: %v", tenantB, scopedReadTool, got, rec.records())
	}
	principals := rec.principalsOf(scopedReadTool)
	if len(principals) == 0 || principals[len(principals)-1] != tenantB {
		t.Fatalf("the call %q dispatched during %q's turn carried principal %v, want the last to be %q — "+
			"an unattributed or wrong-tenant call is what makes one tier-2 entry readable by two tenants",
			scopedReadTool, tenantB, principals, tenantB)
	}
	for i, p := range principals {
		if p != tenantA && p != tenantB {
			t.Fatalf("dispatch %d of %q carried principal %q, want one of {%q,%q}: an unscoped call "+
				"re-opens the shared entry for every later tenant. Ledger: %v",
				i, scopedReadTool, p, tenantA, tenantB, rec.records())
		}
	}
	driveNativeTurn(t, s, WithPrincipal(context.Background(), tenantA))
	if afterA2 := rec.count(scopedReadTool); afterA2 != afterB {
		t.Fatalf("principal %q re-read %q and dispatched again (%d -> %d): its own tier-2 entry must "+
			"still serve it, or the scope is busting the cache rather than partitioning it. Ledger: %v",
			tenantA, scopedReadTool, afterB, afterA2, rec.records())
	}
}

func TestNativeLoopVdsoScopeUnchangedWithoutPrincipal(t *testing.T) {
	s, rec := vdsoScopeServer(t)

	driveNativeTurn(t, s, context.Background())
	afterFirst := rec.count(scopedReadTool)
	driveNativeTurn(t, s, context.Background())

	if afterSecond := rec.count(scopedReadTool); afterSecond != afterFirst {
		t.Fatalf("unattributed caller: %q dispatched again on the second turn (%d -> %d) — with no "+
			"principal every caller shares ONE scope (the documented v0.1 single-tenant behavior), "+
			"so the second read must still be served from the first's fill. Ledger: %v",
			scopedReadTool, afterFirst, afterSecond, rec.records())
	}
	for i, p := range rec.principalsOf(scopedReadTool) {
		if p != "" {
			t.Fatalf("dispatch %d of %q carried principal %q for an unattributed caller, want \"\": "+
				"the empty principal must write NO key, keeping the no-principal path byte-for-byte HEAD",
				i, scopedReadTool, p)
		}
	}
}
