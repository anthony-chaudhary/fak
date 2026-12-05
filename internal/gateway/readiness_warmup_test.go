package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/radixkv"
)

func TestWarmupGate(t *testing.T) {
	var g warmupGate
	if g.pending() {
		t.Fatal("zero-value warmupGate.pending() = true, want false (never armed is silent)")
	}
	if _, ok := g.ready(); ok {
		t.Fatal("zero-value warmupGate.ready() ok = true, want false")
	}

	g.arm()
	if !g.pending() {
		t.Fatal("armed gate pending() = false, want true (readiness held until warmup)")
	}
	if _, ok := g.ready(); ok {
		t.Fatal("armed-incomplete gate ready() ok = true, want false")
	}

	g.markComplete(1500 * time.Millisecond)
	if g.pending() {
		t.Fatal("completed gate pending() = true, want false")
	}
	d, ok := g.ready()
	if !ok || d != 1500*time.Millisecond {
		t.Fatalf("completed gate ready() = (%v,%v), want (1.5s,true)", d, ok)
	}

	g.arm()
	if g.pending() {
		t.Fatal("re-armed completed gate pending() = true, want false (warm stays warm)")
	}

	g.markComplete(9 * time.Second)
	if d, _ := g.ready(); d != 1500*time.Millisecond {
		t.Fatalf("second markComplete overwrote time_to_ready = %v, want 1.5s (first wins)", d)
	}
}

func TestWarmupGateMarkCompleteClampsNegative(t *testing.T) {
	var g warmupGate
	g.markComplete(-5 * time.Second)
	if d, ok := g.ready(); !ok || d != 0 {
		t.Fatalf("markComplete(-5s) ready() = (%v,%v), want (0,true)", d, ok)
	}
}

func TestWarmupGateMarkCompleteWithoutArm(t *testing.T) {
	var g warmupGate
	g.markComplete(800 * time.Millisecond)
	if g.pending() {
		t.Fatal("markComplete without arm: pending() = true, want false")
	}
	if d, ok := g.ready(); !ok || d != 800*time.Millisecond {
		t.Fatalf("markComplete without arm: ready() = (%v,%v), want (800ms,true)", d, ok)
	}
}

func TestHealthzHoldsUntilWarmup(t *testing.T) {
	unarmed := &Server{}
	if body := warmupHealthzBody(t, unarmed); body["ok"] != true {
		t.Fatalf("unarmed serve: /healthz ok = %v, want true", body["ok"])
	}

	pending := &Server{}
	pending.ArmWarmupGate()
	code, body := warmupHealthz(t, pending)
	if code != http.StatusServiceUnavailable {
		t.Fatalf("armed-pending serve: /healthz status = %d, want 503 (not-ready)", code)
	}
	if body["ok"] != false {
		t.Fatalf("armed-pending serve: /healthz ok = %v, want false", body["ok"])
	}
	if body["warmup_pending"] != true {
		t.Fatalf("armed-pending serve: /healthz warmup_pending = %v, want true", body["warmup_pending"])
	}

	pending.MarkWarmupComplete(1234 * time.Millisecond)
	warm := warmupHealthzBody(t, pending)
	if warm["ok"] != true {
		t.Fatalf("warm serve: /healthz ok = %v, want true", warm["ok"])
	}
	if _, present := warm["warmup_pending"]; present {
		t.Fatalf("warm serve: /healthz still carries warmup_pending, want it gone")
	}
	if got, ok := warm["time_to_ready_ms"].(float64); !ok || got != 1234 {
		t.Fatalf("warm serve: /healthz time_to_ready_ms = %v (%T), want 1234", warm["time_to_ready_ms"], warm["time_to_ready_ms"])
	}
}

func TestRunWarmupCompletesGate(t *testing.T) {
	srv := &Server{planner: agent.NewMockPlanner("warmup-test")}
	srv.ArmWarmupGate()
	if !srv.warmup.pending() {
		t.Fatal("armed gate should be pending before RunWarmup")
	}
	if code, body := warmupHealthz(t, srv); code != http.StatusServiceUnavailable || body["ok"] != false {
		t.Fatalf("armed-pending serve: /healthz = %d ok=%v, want 503 ok=false", code, body["ok"])
	}

	if _, err := srv.RunWarmup(context.Background()); err != nil {
		t.Fatalf("RunWarmup err = %v, want nil", err)
	}
	if srv.warmup.pending() {
		t.Fatal("gate still pending after RunWarmup")
	}
	body := warmupHealthzBody(t, srv)
	if body["ok"] != true {
		t.Fatalf("post-warmup serve: /healthz ok = %v, want true", body["ok"])
	}
	if _, present := body["time_to_ready_ms"]; !present {
		t.Fatalf("post-warmup serve: /healthz missing time_to_ready_ms, got %v", body)
	}
}

func TestRunWarmupNilPlannerReleasesGate(t *testing.T) {
	srv := &Server{}
	srv.ArmWarmupGate()
	d, err := srv.RunWarmup(context.Background())
	if err != nil {
		t.Fatalf("nil-planner RunWarmup err = %v, want nil", err)
	}
	if d != 0 {
		t.Fatalf("nil-planner RunWarmup d = %v, want 0", d)
	}
	if srv.warmup.pending() {
		t.Fatal("nil-planner RunWarmup left the gate pending, want released")
	}
}

func TestReadyGatingWhileWarming(t *testing.T) {
	srv := newTestServer(t)
	srv.planner = agent.NewMockPlanner("test-model")
	srv.MarkReady()

	readyzBody := func(t *testing.T) (int, map[string]any) {
		t.Helper()
		rec := httptest.NewRecorder()
		srv.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/readyz", nil))
		var body map[string]any
		if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
			t.Fatalf("decode /readyz body %q: %v", rec.Body.String(), err)
		}
		return rec.Code, body
	}

	srv.ArmWarmupGate()
	status, body := readyzBody(t)
	if status != http.StatusServiceUnavailable {
		t.Fatalf("warming /readyz status = %d, want 503; body=%v", status, body)
	}
	if body["ok"] != false {
		t.Fatalf("warming /readyz ok = %v, want false", body["ok"])
	}
	if body["warmup_pending"] != true {
		t.Fatalf("warming /readyz warmup_pending = %v, want true", body["warmup_pending"])
	}

	srv.MarkWarmupComplete(0)
	status, body = readyzBody(t)
	if status != http.StatusOK {
		t.Fatalf("warm /readyz status = %d, want 200; body=%v", status, body)
	}
	if body["ok"] != true {
		t.Fatalf("warm /readyz ok = %v, want true", body["ok"])
	}
	if body["warmup_pending"] == true {
		t.Fatalf("warm /readyz warmup_pending = %v, want absent/false", body["warmup_pending"])
	}
}

func warmupHealthzBody(t *testing.T, s *Server) map[string]any {
	t.Helper()
	code, body := warmupHealthz(t, s)
	if code != http.StatusOK {
		t.Fatalf("/healthz status = %d, want %d (ready body)", code, http.StatusOK)
	}
	return body
}

func warmupHealthz(t *testing.T, s *Server) (int, map[string]any) {
	t.Helper()
	req := httptest.NewRequest(http.MethodGet, "/healthz", nil)
	rec := httptest.NewRecorder()
	s.handleHealth(rec, req)
	var body map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
		t.Fatalf("decode /healthz body %q: %v", rec.Body.String(), err)
	}
	return rec.Code, body
}

func TestInferenceGatedDuringWarmup(t *testing.T) {
	srv := newTestServer(t)
	srv.planner = agent.NewMockPlanner("test-model")
	srv.ArmWarmupGate()

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	chatPayload := []byte(`{"model":"test-model","messages":[{"role":"user","content":"hello"}]}`)
	messagesPayload := []byte(`{"model":"test-model","messages":[{"role":"user","content":"hello"}],"max_tokens":100}`)

	res, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", bytes.NewReader(chatPayload))
	if err != nil {
		t.Fatalf("POST /v1/chat/completions: %v", err)
	}
	body, _ := io.ReadAll(res.Body)
	res.Body.Close()
	if res.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("POST /v1/chat/completions status = %d, want 503", res.StatusCode)
	}
	if got := res.Header.Get("Retry-After"); got != "1" {
		t.Fatalf("POST /v1/chat/completions Retry-After = %q, want 1", got)
	}
	if !strings.Contains(string(body), `"code":"warmup_pending"`) {
		t.Fatalf("POST /v1/chat/completions body = %s, want to contain \"code\":\"warmup_pending\"", string(body))
	}

	res, err = http.Post(ts.URL+"/v1/messages", "application/json", bytes.NewReader(messagesPayload))
	if err != nil {
		t.Fatalf("POST /v1/messages: %v", err)
	}
	body, _ = io.ReadAll(res.Body)
	res.Body.Close()
	if res.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("POST /v1/messages status = %d, want 503", res.StatusCode)
	}
	if got := res.Header.Get("Retry-After"); got != "1" {
		t.Fatalf("POST /v1/messages Retry-After = %q, want 1", got)
	}
	if !strings.Contains(string(body), `"code":"warmup_pending"`) {
		t.Fatalf("POST /v1/messages body = %s, want to contain \"code\":\"warmup_pending\"", string(body))
	}

	srv.MarkWarmupComplete(100 * time.Millisecond)

	res, err = http.Post(ts.URL+"/v1/chat/completions", "application/json", bytes.NewReader(chatPayload))
	if err != nil {
		t.Fatalf("POST /v1/chat/completions post-warmup: %v", err)
	}
	body, _ = io.ReadAll(res.Body)
	res.Body.Close()
	if res.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/chat/completions post-warmup status = %d, want 200; body=%s", res.StatusCode, string(body))
	}

	res, err = http.Post(ts.URL+"/v1/messages", "application/json", bytes.NewReader(messagesPayload))
	if err != nil {
		t.Fatalf("POST /v1/messages post-warmup: %v", err)
	}
	body, _ = io.ReadAll(res.Body)
	res.Body.Close()
	if res.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/messages post-warmup status = %d, want 200; body=%s", res.StatusCode, string(body))
	}
}

type warmupReporterPlanner struct {
	*agent.MockPlanner
	stats agent.KVMemoryStats
}

func (p *warmupReporterPlanner) KVMemoryStats() agent.KVMemoryStats {
	return p.stats
}

func TestRunWarmupDerivesAdmissionTokenBudget(t *testing.T) {
	srv := newTestServer(t)
	mock := agent.NewMockPlanner("test-model")
	srv.planner = &warmupReporterPlanner{
		MockPlanner: mock,
		stats: agent.KVMemoryStats{
			FitBudgetBytes: 100_000,
			BytesPerToken:  10,
		},
	}
	ctl := NewAdmissionController(DefaultAdmissionPolicy())
	srv.SetAdmissionController(ctl)

	if got, want := ctl.Policy().TokenBudget, 9000; got != want {
		t.Logf("SetAdmissionController immediately derived TokenBudget = %d", got)
	}

	ctl.SetTokenBudgetWithProvenance(8192, "default")
	srv.admissionMu.Lock()
	srv.warmupCapacity = nil
	srv.admissionMu.Unlock()

	_, err := srv.RunWarmup(context.Background())
	if err != nil {
		t.Fatalf("RunWarmup err: %v", err)
	}

	if got, want := ctl.Policy().TokenBudget, 9000; got != want {
		t.Fatalf("post-warmup TokenBudget = %d, want %d", got, want)
	}
	if got, want := ctl.TokenBudgetProvenance(), "measured"; got != want {
		t.Fatalf("post-warmup TokenBudgetProvenance = %q, want 'measured'", got)
	}
}

type failingWarmupPlanner struct {
	*agent.MockPlanner
	failures int
	err      error
	calls    int
}

func (p *failingWarmupPlanner) Complete(ctx context.Context, msgs []agent.Message, defs []agent.ToolDef, opts ...agent.SampleOpt) (*agent.Completion, error) {
	p.calls++
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if p.failures > 0 {
		p.failures--
		return nil, p.err
	}
	return p.MockPlanner.Complete(ctx, msgs, defs, opts...)
}

func TestWarmupFailureKeepsCacheGatePending(t *testing.T) {
	backendErr := errors.New("backend warmup exploded")
	srv := &Server{planner: &failingWarmupPlanner{
		MockPlanner: agent.NewMockPlanner("warmup-test"),
		failures:    1,
		err:         backendErr,
	}}
	srv.ArmWarmupGate()
	if !srv.warmup.pending() {
		t.Fatal("armed gate should be pending before RunWarmup")
	}

	if _, err := srv.RunWarmup(context.Background()); !errors.Is(err, backendErr) {
		t.Fatalf("failed RunWarmup err = %v, want %v", err, backendErr)
	}
	if !srv.warmup.pending() {
		t.Fatal("failed warmup released the gate, want still pending (a failed boot must not advertise readiness)")
	}
	if code, body := warmupHealthz(t, srv); code != http.StatusServiceUnavailable || body["ok"] != false {
		t.Fatalf("post-failure serve: /healthz = %d ok=%v, want 503 ok=false", code, body["ok"])
	}
	if _, ok := srv.warmup.ready(); ok {
		t.Fatal("failed warmup reported ready, want not-ready")
	}

	if d, err := srv.RunWarmup(context.Background()); err != nil {
		t.Fatalf("retry RunWarmup err = %v, want nil", err)
	} else if d < 0 {
		t.Fatalf("retry RunWarmup d = %v, want >= 0", d)
	}
	if srv.warmup.pending() {
		t.Fatal("gate still pending after successful retry")
	}
	body := warmupHealthzBody(t, srv)
	if body["ok"] != true {
		t.Fatalf("post-retry serve: /healthz ok = %v, want true", body["ok"])
	}
	if _, present := body["time_to_ready_ms"]; !present {
		t.Fatalf("post-retry serve: /healthz missing time_to_ready_ms, got %v", body)
	}
}

func TestWarmupCancellationKeepsCacheGatePending(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	srv := &Server{planner: &failingWarmupPlanner{
		MockPlanner: agent.NewMockPlanner("warmup-test"),
	}}
	srv.ArmWarmupGate()

	if _, err := srv.RunWarmup(ctx); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled RunWarmup err = %v, want %v", err, context.Canceled)
	}
	if !srv.warmup.pending() {
		t.Fatal("cancelled warmup released the gate, want still pending")
	}
	if _, ok := srv.warmup.ready(); ok {
		t.Fatal("cancelled warmup reported ready, want not-ready")
	}
}

type fakeAgentWarmer struct {
	identity string
	receipt  agent.WarmReceipt
	err      error
	calls    int
}

func (f *fakeAgentWarmer) Model() string { return "fake-agent-warmer" }

func (f *fakeAgentWarmer) Complete(_ context.Context, _ []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	return &agent.Completion{Message: agent.Message{Role: agent.RoleAssistant, Content: "ok"}}, nil
}

func (f *fakeAgentWarmer) DeriveWarmPrefix(tenant, agentName string, _ agent.WarmPrefixInputs) (agent.WarmPrefixSpec, error) {
	if tenant == "" {
		return agent.WarmPrefixSpec{}, agent.ErrWarmPrefixUnavailable
	}
	return agent.WarmPrefixSpec{
		StableTokens:      16,
		StableTokenDigest: "sha256:stable",
		InstructionDigest: "sha256:instr",
		AdapterID:         "native-inkernel",
		Identity:          f.identity,
		Scope:             radixkv.CacheIdentity{Tenant: tenant, Agent: agentName},
	}, nil
}

func (f *fakeAgentWarmer) WarmPrefix(_ context.Context, _ agent.WarmPrefixSpec) (agent.WarmReceipt, error) {
	f.calls++
	return f.receipt, f.err
}

func readyWarmReceipt(identity string) agent.WarmReceipt {
	return agent.WarmReceipt{
		Ready:             true,
		Status:            agent.WarmStatusReady,
		Identity:          identity,
		StableTokenDigest: "sha256:stable",
		Scope:             radixkv.CacheIdentity{Tenant: "tenant-a", Agent: "agent-1"},
		RequestedTokens:   16,
		RestoredTokens:    16,
		Claim:             &agent.WarmClaimReceipt{Live: true, Tokens: 16, Bytes: 4096},
	}
}

func agentWarmHealthz(t *testing.T, s *Server) (int, map[string]any) {
	t.Helper()
	code, body := warmupHealthz(t, s)
	aw, _ := body["agent_warm"].(map[string]any)
	return code, aw
}

func TestAgentCacheWarmReadiness(t *testing.T) {
	unconfigured := &Server{}
	unconfigured.MarkWarmupComplete(time.Millisecond)
	if body := warmupHealthzBody(t, unconfigured); body["agent_warm"] != nil {
		t.Fatalf("unconfigured serve: /healthz agent_warm = %v, want absent", body["agent_warm"])
	}

	warmer := &fakeAgentWarmer{identity: "sha256:desc-1"}
	pending := &Server{planner: warmer}
	if _, err := pending.SetAgentWarmProfile(AgentWarmProfile{
		Tenant: "tenant-a", Agent: "agent-1", RequireLiveClaim: true,
	}); err != nil {
		t.Fatalf("SetAgentWarmProfile: %v", err)
	}
	code, aw := agentWarmHealthz(t, pending)
	if code != http.StatusServiceUnavailable || aw == nil || aw["status"] != AgentWarmPending {
		t.Fatalf("configured-unwarmed: /healthz code=%d agent_warm=%v, want 503 status=pending", code, aw)
	}

	warmer.receipt = readyWarmReceipt("sha256:desc-1")
	if _, err := pending.RunAgentWarmup(context.Background()); err != nil {
		t.Fatalf("RunAgentWarmup (ready): %v", err)
	}
	code, aw = agentWarmHealthz(t, pending)
	if code != http.StatusOK || aw == nil || aw["status"] != AgentWarmReady {
		t.Fatalf("live-warm: /healthz code=%d agent_warm=%v, want 200 status=ready", code, aw)
	}
	if got := aw["restored_tokens"]; got != float64(16) {
		t.Fatalf("live-warm: restored_tokens = %v, want 16", got)
	}

	warmer.receipt = readyWarmReceipt("sha256:desc-1")
	warmer.receipt.RestoredTokens = 8
	if _, err := pending.RunAgentWarmup(context.Background()); err != nil {
		t.Fatalf("RunAgentWarmup (partial): %v", err)
	}
	if code, aw = agentWarmHealthz(t, pending); code != http.StatusServiceUnavailable ||
		aw == nil || aw["status"] != AgentWarmDegraded || aw["reason"] != "partial_restore" {
		t.Fatalf("partial-restore: /healthz code=%d agent_warm=%v, want 503 degraded/partial_restore", code, aw)
	}

	warmer.receipt = readyWarmReceipt("sha256:desc-OTHER")
	if _, err := pending.RunAgentWarmup(context.Background()); err != nil {
		t.Fatalf("RunAgentWarmup (mismatch): %v", err)
	}
	if code, aw = agentWarmHealthz(t, pending); aw == nil || aw["reason"] != "identity_mismatch" {
		t.Fatalf("identity-mismatch: /healthz agent_warm=%v, want reason=identity_mismatch", aw)
	}

	warmer.receipt = readyWarmReceipt("sha256:desc-1")
	warmer.receipt.Claim = nil
	if _, err := pending.RunAgentWarmup(context.Background()); err != nil {
		t.Fatalf("RunAgentWarmup (no claim): %v", err)
	}
	if code, aw = agentWarmHealthz(t, pending); aw == nil || aw["reason"] != "claim_absent" {
		t.Fatalf("claim-absent: /healthz agent_warm=%v, want reason=claim_absent", aw)
	}
	warmer.receipt = readyWarmReceipt("sha256:desc-1")
	warmer.receipt.Claim = &agent.WarmClaimReceipt{Live: false, Reason: "expired"}
	if _, err := pending.RunAgentWarmup(context.Background()); err != nil {
		t.Fatalf("RunAgentWarmup (dead claim): %v", err)
	}
	if code, aw = agentWarmHealthz(t, pending); aw == nil || aw["reason"] != "expired" {
		t.Fatalf("dead-claim: /healthz agent_warm=%v, want reason=expired", aw)
	}

	warmer.receipt = agent.WarmReceipt{Status: agent.WarmStatusCold, Reason: "prime_failed"}
	warmer.err = errors.New("boom")
	if _, err := pending.RunAgentWarmup(context.Background()); err == nil {
		t.Fatal("RunAgentWarmup (error) err = nil, want the backend error")
	}
	if code, aw = agentWarmHealthz(t, pending); aw == nil || aw["reason"] != "prime_failed" {
		t.Fatalf("warm-error: /healthz agent_warm=%v, want reason=prime_failed", aw)
	}
	rec := httptest.NewRecorder()
	pending.checkWarmupPending(rec)
	if rec.Code != http.StatusServiceUnavailable || !strings.Contains(rec.Body.String(), `"code":"agent_warm_pending"`) {
		t.Fatalf("held inference: code=%d body=%s, want 503 agent_warm_pending", rec.Code, rec.Body.String())
	}

	unsupported := &Server{planner: &fakeAgentWarmer{identity: "sha256:desc-1", err: agent.ErrWarmPrefixUnsupported}}
	if _, err := unsupported.SetAgentWarmProfile(AgentWarmProfile{Tenant: "tenant-a"}); err != nil {
		t.Fatalf("SetAgentWarmProfile (unsupported): %v", err)
	}
	if _, err := unsupported.RunAgentWarmup(context.Background()); err == nil {
		t.Fatal("RunAgentWarmup (unsupported) err = nil, want ErrWarmPrefixUnsupported")
	}
	code, aw = agentWarmHealthz(t, unsupported)
	if code != http.StatusOK || aw == nil || aw["status"] != AgentWarmUnsupported {
		t.Fatalf("unsupported: /healthz code=%d agent_warm=%v, want 200 status=unsupported", code, aw)
	}
}

type hangingWarmupPlanner struct{ block chan struct{} }

func (p *hangingWarmupPlanner) Model() string { return "hanging-warmup-planner" }

func (p *hangingWarmupPlanner) Complete(context.Context, []agent.Message, []agent.ToolDef, ...agent.SampleOpt) (*agent.Completion, error) {
	<-p.block // never closes: the forward never returns, and ctx is deliberately ignored
	return nil, nil
}

func TestRunWarmupBoundedTimeoutOnNonReturningBackend(t *testing.T) {
	t.Setenv("FAK_WARMUP_CEILING_S", "1")
	srv := &Server{planner: &hangingWarmupPlanner{block: make(chan struct{})}}
	srv.ArmWarmupGate()

	type result struct {
		d   time.Duration
		err error
	}
	done := make(chan result, 1)
	begin := time.Now()
	go func() {
		d, err := srv.RunWarmup(context.Background())
		done <- result{d: d, err: err}
	}()

	select {
	case r := <-done:
		if r.err == nil {
			t.Fatal("RunWarmup on a non-returning backend returned nil error, want a bounded timeout")
		}
		if !strings.Contains(r.err.Error(), "timed out") {
			t.Fatalf("RunWarmup timeout err = %v, want a message naming the timeout", r.err)
		}
		if r.d <= 0 {
			t.Fatalf("RunWarmup reported elapsed %v, want > 0", r.d)
		}
	case <-time.After(5 * time.Second):
		t.Fatalf("RunWarmup did not return within 5s on a non-returning backend — readiness is held unbounded (want a bounded ~1s timeout)")
	}
	if elapsed := time.Since(begin); elapsed > 5*time.Second {
		t.Fatalf("RunWarmup bounded wait took %v, want ~1s (the ceiling must bound the hold)", elapsed)
	}
	if !srv.warmup.pending() {
		t.Fatal("timed-out warmup released the gate, want still pending (a hung backend must not advertise readiness)")
	}
	if _, ok := srv.warmup.ready(); ok {
		t.Fatal("timed-out warmup reported ready, want not-ready")
	}
	if code, body := warmupHealthz(t, srv); code != http.StatusServiceUnavailable || body["ok"] != false {
		t.Fatalf("post-timeout serve: /healthz = %d ok=%v, want 503 ok=false", code, body["ok"])
	} else {
		failure, _ := body["warmup_failure"].(map[string]any)
		if body["warmup_failed"] != true || failure["reason"] != "warmup_timeout" {
			t.Fatalf("post-timeout failure = %v, want warmup_failed with warmup_timeout", body)
		}
		if _, present := body["warmup_pending"]; present {
			t.Fatalf("timed-out warmup still reports warmup_pending: %v", body)
		}
	}
}

func TestRunWarmupCeilingNegativeDisablesBound(t *testing.T) {
	t.Setenv("FAK_WARMUP_CEILING_S", "-1")
	srv := &Server{planner: agent.NewMockPlanner("warmup-test")}
	srv.ArmWarmupGate()
	d, err := srv.RunWarmup(context.Background())
	if err != nil {
		t.Fatalf("RunWarmup (unbounded) err = %v, want nil", err)
	}
	if d < 0 {
		t.Fatalf("RunWarmup (unbounded) d = %v, want >= 0", d)
	}
	if srv.warmup.pending() {
		t.Fatal("unbounded warmup left the gate pending, want complete")
	}
}

func TestAgentWarmProfileUnconfiguredWhenPlannerNotWarmer(t *testing.T) {
	srv := &Server{planner: agent.NewMockPlanner("no-warm")}
	if _, err := srv.SetAgentWarmProfile(AgentWarmProfile{Tenant: "tenant-a"}); !errors.Is(err, ErrAgentWarmUnconfigured) {
		t.Fatalf("SetAgentWarmProfile on non-warmer err = %v, want ErrAgentWarmUnconfigured", err)
	}
	if code, aw := agentWarmHealthz(t, srv); code != http.StatusOK || aw != nil {
		t.Fatalf("non-warmer: /healthz code=%d agent_warm=%v, want 200 absent", code, aw)
	}
	if _, err := srv.RunAgentWarmup(context.Background()); !errors.Is(err, ErrAgentWarmUnconfigured) {
		t.Fatalf("RunAgentWarmup on non-warmer err = %v, want ErrAgentWarmUnconfigured", err)
	}
}

type bootFailurePlanner struct {
	*agent.MockPlanner
	boot func(context.Context, []agent.Message) (*agent.Completion, error)
}

func (p *bootFailurePlanner) Complete(ctx context.Context, msgs []agent.Message, defs []agent.ToolDef, opts ...agent.SampleOpt) (*agent.Completion, error) {
	if agent.IsBootProbe(ctx) {
		return p.boot(ctx, msgs)
	}
	return p.MockPlanner.Complete(ctx, msgs, defs, opts...)
}

// fak-test:runtime fast est=100ms lane=default
func TestRunWarmupPanicIsTypedRefusal(t *testing.T) {
	payloadErr := errors.New("private boot panic detail")
	for _, stage := range []string{"warmup", "coherence"} {
		for _, payload := range []struct {
			name  string
			value any
		}{
			{"string", "private boot panic detail"},
			{"error", payloadErr},
			{"nil", nil},
		} {
			t.Run(stage+"/"+payload.name, func(t *testing.T) {
				srv := newTestServer(t)
				srv.MarkReady()
				panicked := false
				srv.planner = &bootFailurePlanner{
					MockPlanner: agent.NewMockPlanner("test-model"),
					boot: func(_ context.Context, msgs []agent.Message) (*agent.Completion, error) {
						warmup := len(msgs) == 1 && msgs[0].Content == "warmup"
						if !panicked && (stage == "warmup") == warmup {
							panicked = true
							panic(payload.value)
						}
						return &agent.Completion{Message: agent.Message{Role: agent.RoleAssistant, Content: "1 2 3"}}, nil
					},
				}
				srv.ArmWarmupGate()
				if stage == "coherence" {
					srv.ArmCoherenceProbe(3)
				}
				if _, err := srv.RunWarmup(context.Background()); !errors.Is(err, ErrWarmupPanic) {
					t.Fatalf("RunWarmup error = %v, want ErrWarmupPanic", err)
				} else if payload.name == "error" && !errors.Is(err, payloadErr) {
					t.Fatalf("panic cause lost: %v", err)
				}
				assertBootFailureResponse(t, srv, "warmup_panic")
				code, body := warmupHealthz(t, srv)
				if code != http.StatusServiceUnavailable {
					t.Fatalf("panic /healthz status = %d, want 503", code)
				}
				failure, _ := body["warmup_failure"].(map[string]any)
				if failure["message"] != ErrWarmupPanic.Error() {
					t.Fatalf("panic health message = %v, want the stable sentinel text", failure["message"])
				}
				srv.agentWarm.configure(agent.WarmPrefixSpec{}, false)
				assertBootFailureResponse(t, srv, "warmup_panic")
				if _, err := srv.RunWarmup(context.Background()); err != nil {
					t.Fatalf("successful retry: %v", err)
				}
				code, body = warmupHealthz(t, srv)
				agentWarm, _ := body["agent_warm"].(map[string]any)
				if code != http.StatusServiceUnavailable || body["ok"] != false || agentWarm["status"] != AgentWarmPending || agentWarm["pending"] != true {
					t.Fatalf("successful backend retry /healthz = %d %v, want 503 while agent cache remains pending", code, body)
				}
				for _, key := range []string{"warmup_pending", "warmup_failed", "warmup_failure"} {
					if _, present := body[key]; present {
						t.Fatalf("successful retry retained %s: %v", key, body)
					}
				}
				if _, ok := srv.warmup.ready(); !ok {
					t.Fatal("successful retry did not complete warmup")
				}
			})
		}
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestWarmupFailureReasonClosedSet(t *testing.T) {
	for _, tc := range []struct {
		name   string
		err    error
		cancel bool
		want   string
	}{
		{"backend_error", errors.New("private boot panic detail"), false, "backend_error"},
		{"wrapped_timeout", errors.Join(errors.New("wrapper"), ErrWarmupTimeout), false, "warmup_timeout"},
		{"wrapped_cancel", errors.Join(errors.New("wrapper"), context.Canceled), false, "canceled"},
		{"wrapped_deadline", errors.Join(errors.New("wrapper"), context.DeadlineExceeded), false, "canceled"},
		{"canceled_context_ignored_by_planner", nil, true, "canceled"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := newTestServer(t)
			srv.MarkReady()
			srv.ArmWarmupGate()
			srv.planner = &bootFailurePlanner{
				MockPlanner: agent.NewMockPlanner("test-model"),
				boot: func(context.Context, []agent.Message) (*agent.Completion, error) {
					return nil, tc.err
				},
			}
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			if tc.cancel {
				cancel()
			}
			_, err := srv.RunWarmup(ctx)
			wantErr := tc.err
			if tc.cancel {
				wantErr = context.Canceled
			}
			if !errors.Is(err, wantErr) {
				t.Fatalf("RunWarmup error = %v, want %v", err, wantErr)
			}
			assertBootFailureResponse(t, srv, tc.want)
		})
	}
}

type cancelAfterWarmupPlanner struct {
	*bootFailurePlanner
	cancel context.CancelFunc
}

func (p *cancelAfterWarmupPlanner) KVMemoryStats() agent.KVMemoryStats {
	p.cancel()
	return agent.KVMemoryStats{}
}

// fak-test:runtime fast est=10ms lane=default
func TestRunWarmupCanceledAfterCompletionDoesNotBecomeReady(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	srv := newTestServer(t)
	srv.MarkReady()
	srv.ArmWarmupGate()
	srv.planner = &cancelAfterWarmupPlanner{
		bootFailurePlanner: &bootFailurePlanner{
			MockPlanner: agent.NewMockPlanner("test-model"),
			boot: func(context.Context, []agent.Message) (*agent.Completion, error) {
				return &agent.Completion{}, nil
			},
		},
		cancel: cancel,
	}
	if _, err := srv.RunWarmup(ctx); !errors.Is(err, context.Canceled) {
		t.Fatalf("RunWarmup error = %v, want context.Canceled", err)
	}
	assertBootFailureResponse(t, srv, "canceled")
}

func assertBootFailureResponse(t *testing.T, srv *Server, reason string) {
	t.Helper()
	code, body := warmupHealthz(t, srv)
	failure, _ := body["warmup_failure"].(map[string]any)
	if code != http.StatusServiceUnavailable || body["ok"] != false ||
		body["warmup_failed"] != true || failure["reason"] != reason {
		t.Fatalf("failed warmup /healthz = %d %v, want 503 warmup_failed with %q", code, body, reason)
	}
	for _, key := range []string{"warmup_pending", "time_to_ready_ms"} {
		if _, present := body[key]; present {
			t.Fatalf("failed warmup advertised %s: %v", key, body)
		}
	}
	for _, path := range []string{"/v1/chat/completions", "/v1/messages"} {
		rec := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodPost, path,
			strings.NewReader(`{"model":"test-model","messages":[{"role":"user","content":"hello"}],"max_tokens":1}`))
		req.Header.Set("Content-Type", "application/json")
		srv.Handler().ServeHTTP(rec, req)
		if rec.Code != http.StatusServiceUnavailable || rec.Header().Get("Retry-After") != "" ||
			!strings.Contains(rec.Body.String(), `"code":"warmup_failed"`) ||
			!strings.Contains(rec.Body.String(), reason) {
			t.Fatalf("%s = %d %s, want 503 warmup_failed with %q", path, rec.Code, rec.Body.String(), reason)
		}
		if strings.Contains(rec.Body.String(), "private boot panic detail") {
			t.Fatalf("%s exposed a raw backend failure: %s", path, rec.Body.String())
		}
	}
}
