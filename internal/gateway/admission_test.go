package gateway

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/kvbudget"
	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/session"
	"github.com/anthony-chaudhary/fak/internal/tokenizer"
)

// TestAdmissionTokenBudget is the issue-#35 AC#1 token-budget witness: a request enters
// the running set only while the running set has token-budget headroom; one that would
// overflow the budget waits until a running request completes and frees it.
func TestAdmissionTokenBudget(t *testing.T) {
	c := NewAdmissionController(AdmissionPolicy{TokenBudget: 100, MaxWaiting: 16, AgingRounds: 1})

	if v := c.Offer(SeqRequest{TraceID: "a", Tokens: 60}); v != VerdictAdmitted {
		t.Fatalf("first 60-token request: verdict = %s, want admitted", v)
	}
	// 60 + 60 > 100 — no headroom, so B waits rather than overflowing the budget.
	if v := c.Offer(SeqRequest{TraceID: "b", Tokens: 60}); v != VerdictQueued {
		t.Fatalf("second 60-token request: verdict = %s, want queued", v)
	}
	if got := c.Schedule(); len(got) != 0 {
		t.Fatalf("Schedule with the budget full admitted %v, want nothing", got)
	}
	if st := c.Stats(); st.Running != 1 || st.TokensInUse != 60 || st.Waiting != 1 {
		t.Fatalf("before completion: running=%d tokens=%d waiting=%d, want 1/60/1", st.Running, st.TokensInUse, st.Waiting)
	}
	// A frees its 60 tokens; the next Schedule round admits the waiter that now fits.
	if !c.Complete("a") {
		t.Fatal("Complete(a) reported not-running")
	}
	got := c.Schedule()
	if len(got) != 1 || got[0].TraceID != "b" {
		t.Fatalf("after Complete(a) Schedule admitted %v, want [b]", got)
	}
	if st := c.Stats(); st.Running != 1 || st.TokensInUse != 60 || st.Waiting != 0 {
		t.Fatalf("after promotion: running=%d tokens=%d waiting=%d, want 1/60/0", st.Running, st.TokensInUse, st.Waiting)
	}
}

// TestAdmissionMaxNumSeqs is the AC#1 max-num-seqs witness: the running set is capped at
// max-num-seqs independently of the token budget — a third request waits behind a full
// 2-slot running set even with unlimited token headroom.
func TestAdmissionMaxNumSeqs(t *testing.T) {
	c := NewAdmissionController(AdmissionPolicy{MaxNumSeqs: 2, MaxWaiting: 16, AgingRounds: 1})

	if v := c.Offer(SeqRequest{TraceID: "a"}); v != VerdictAdmitted {
		t.Fatalf("a: verdict = %s, want admitted", v)
	}
	if v := c.Offer(SeqRequest{TraceID: "b"}); v != VerdictAdmitted {
		t.Fatalf("b: verdict = %s, want admitted", v)
	}
	if v := c.Offer(SeqRequest{TraceID: "c"}); v != VerdictQueued {
		t.Fatalf("c with the 2-seq cap full: verdict = %s, want queued", v)
	}
	if got := c.Schedule(); len(got) != 0 {
		t.Fatalf("Schedule at the seq cap admitted %v, want nothing", got)
	}
	if !c.Complete("a") {
		t.Fatal("Complete(a) reported not-running")
	}
	got := c.Schedule()
	if len(got) != 1 || got[0].TraceID != "c" {
		t.Fatalf("after a freed a slot, Schedule admitted %v, want [c]", got)
	}
}

// TestAdmissionPriorityDequeue is the AC#1 priority witness: with two requests waiting,
// the lower Priority value (higher priority) is admitted first when a slot frees.
func TestAdmissionPriorityDequeue(t *testing.T) {
	// AgingRounds large so a single round of aging cannot flip the raw priority order.
	c := NewAdmissionController(AdmissionPolicy{MaxNumSeqs: 1, MaxWaiting: 16, AgingRounds: 1_000_000})

	c.Offer(SeqRequest{TraceID: "blocker", Priority: 0}) // fills the single slot
	if v := c.Offer(SeqRequest{TraceID: "low", Priority: 5}); v != VerdictQueued {
		t.Fatalf("low: verdict = %s, want queued", v)
	}
	if v := c.Offer(SeqRequest{TraceID: "high", Priority: 1}); v != VerdictQueued {
		t.Fatalf("high: verdict = %s, want queued", v)
	}
	if !c.Complete("blocker") {
		t.Fatal("Complete(blocker) reported not-running")
	}
	got := c.Schedule()
	if len(got) != 1 || got[0].TraceID != "high" {
		t.Fatalf("priority dequeue admitted %v, want [high] (lower Priority value first)", got)
	}
}

// TestAdmissionNoStarvation is the AC#1 no-starvation witness, asserted in BOTH directions.
// With aging ON, a low-priority waiter is admitted within a BOUNDED number of rounds even
// under a continuous flood of higher-priority arrivals; with aging OFF, the same flood
// starves it indefinitely — proving the guard is load-bearing.
func TestAdmissionNoStarvation(t *testing.T) {
	const lowPriority = 10
	const agingRounds = 2
	// Effective priority of the waiter reaches the flood's value (0) after lowPriority*
	// agingRounds rounds, at which point the older enqueue tiebreak admits it. Allow slack.
	bound := lowPriority*agingRounds + 4

	// flood runs the scenario and returns the round at which "low" was admitted, or -1 if
	// it was never admitted within maxRounds.
	flood := func(aging int, maxRounds int) int {
		c := NewAdmissionController(AdmissionPolicy{MaxNumSeqs: 1, MaxWaiting: 1024, AgingRounds: aging})
		c.Offer(SeqRequest{TraceID: "blocker", Priority: 0}) // occupy the single slot
		c.Offer(SeqRequest{TraceID: "low", Priority: lowPriority})
		running := "blocker"
		for r := 0; r < maxRounds; r++ {
			// A fresh top-priority arrival every round — the starvation pressure.
			c.Offer(SeqRequest{TraceID: floodID(r), Priority: 0})
			c.Complete(running) // the slot frees
			admitted := c.Schedule()
			if len(admitted) != 1 {
				t.Fatalf("round %d (aging=%d): Schedule admitted %d, want exactly 1", r, aging, len(admitted))
			}
			running = admitted[0].TraceID
			if running == "low" {
				return r
			}
		}
		return -1
	}

	// Aging ON: admitted within the bound.
	gotRound := flood(agingRounds, bound)
	if gotRound < 0 {
		t.Fatalf("with aging on, low was NOT admitted within %d rounds — starved", bound)
	}

	// Aging OFF: the flood starves it — never admitted even over many more rounds.
	if r := flood(0, bound*5); r >= 0 {
		t.Fatalf("with aging off, low was admitted at round %d; expected starvation under the flood", r)
	}
}

// TestAdmissionTrustDenyRejects is the AC#3 witness: a request carrying a denying trust
// verdict is rejected outright — never admitted, never queued — even with free headroom,
// and the rejection maps to HTTP 403.
func TestAdmissionTrustDenyRejects(t *testing.T) {
	c := NewAdmissionController(DefaultAdmissionPolicy()) // ample headroom

	v := c.Offer(SeqRequest{TraceID: "t", Tokens: 1, Trust: AdmissionTrust{Deny: true, Reason: "TENANT_OVER_SLA"}})
	if v != VerdictDenied {
		t.Fatalf("denying trust verdict: verdict = %s, want denied", v)
	}
	if v.HTTPStatus() != 403 {
		t.Fatalf("denied HTTPStatus = %d, want 403", v.HTTPStatus())
	}
	if st := c.Stats(); st.Running != 0 || st.Waiting != 0 || st.Denied != 1 {
		t.Fatalf("after deny: running=%d waiting=%d denied=%d, want 0/0/1", st.Running, st.Waiting, st.Denied)
	}
	// Schedule must never resurrect a denied request.
	if got := c.Schedule(); len(got) != 0 {
		t.Fatalf("Schedule admitted %v after a deny, want nothing", got)
	}
}

// TestAdmissionShed429 is the AC#2 backpressure witness: driven past the bound (running set
// saturated AND the waiting queue at its bound), the gate sheds the next request rather
// than queueing it unboundedly, and the shed maps to HTTP 429.
func TestAdmissionShed429(t *testing.T) {
	c := NewAdmissionController(AdmissionPolicy{MaxNumSeqs: 1, MaxWaiting: 1, AgingRounds: 1})

	if v := c.Offer(SeqRequest{TraceID: "a"}); v != VerdictAdmitted {
		t.Fatalf("a: verdict = %s, want admitted", v)
	}
	if v := c.Offer(SeqRequest{TraceID: "b"}); v != VerdictQueued { // fills the 1-deep waiting bound
		t.Fatalf("b: verdict = %s, want queued", v)
	}
	// Running saturated (1/1) and waiting at bound (1/1): the node sheds.
	v := c.Offer(SeqRequest{TraceID: "c"})
	if v != VerdictShed {
		t.Fatalf("c past the bound: verdict = %s, want shed", v)
	}
	if v.HTTPStatus() != 429 {
		t.Fatalf("shed HTTPStatus = %d, want 429", v.HTTPStatus())
	}
	if st := c.Stats(); st.Shed != 1 || st.Running != 1 || st.Waiting != 1 {
		t.Fatalf("after shed: shed=%d running=%d waiting=%d, want 1/1/1", st.Shed, st.Running, st.Waiting)
	}
}

// TestAdmissionMetricsFragment is the AC#4 witness: the running/waiting/admitted/queued/
// shed counts render into the shared L2 serving-metrics schema with the documented names
// and values.
func TestAdmissionMetricsFragment(t *testing.T) {
	c := NewAdmissionController(AdmissionPolicy{MaxNumSeqs: 1, MaxWaiting: 1, AgingRounds: 1})
	c.Offer(SeqRequest{TraceID: "a", Tokens: 7}) // admitted -> running 1, tokens 7
	c.Offer(SeqRequest{TraceID: "b"})            // queued   -> waiting 1
	c.Offer(SeqRequest{TraceID: "c"})            // shed     -> shed_total 1

	var b strings.Builder
	c.WriteMetrics(&b)
	out := b.String()

	for _, want := range []string{
		"fak_sched_running 1",
		"fak_sched_waiting 1",
		"fak_sched_tokens_in_use 7",
		"fak_sched_max_num_seqs 1",
		"fak_sched_admitted_total 1",
		"fak_sched_queued_total 1",
		"fak_sched_shed_total 1",
		"fak_sched_denied_total 0",
		"# TYPE fak_sched_running gauge",
		"# TYPE fak_sched_admitted_total counter",
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("metrics fragment missing %q in:\n%s", want, out)
		}
	}
}

// TestAdmissionControllerRendersIntoLiveMetrics is the issue-#35 AC#4 LIVE-surface witness:
// a Server emits no fak_sched_* family until a controller is wired (no phantom zero series);
// once a host attaches one with SetAdmissionController, scraping the real /metrics render
// surfaces the admission gate's running/waiting/admitted counts in the shared L2 serving-
// metrics schema; detaching with nil takes the family back off the surface. This proves the
// schema is exported per-worker on the live surface, not only in the WriteMetrics unit above.
func TestAdmissionControllerRendersIntoLiveMetrics(t *testing.T) {
	srv := newTestServer(t)

	// No controller attached -> the family is absent from the live surface (inert by default).
	if pre := srv.renderMetrics(); strings.Contains(pre, schedMetricPrefix) {
		t.Fatalf("fak_sched_* present before SetAdmissionController:\n%s", pre)
	}

	c := NewAdmissionController(AdmissionPolicy{MaxNumSeqs: 1, MaxWaiting: 1, AgingRounds: 1})
	c.Offer(SeqRequest{TraceID: "a", Tokens: 7}) // admitted -> running 1, tokens 7
	c.Offer(SeqRequest{TraceID: "b"})            // queued   -> waiting 1
	c.Offer(SeqRequest{TraceID: "c"})            // shed     -> shed_total 1
	srv.SetAdmissionController(c)

	out := srv.renderMetrics()
	for _, want := range []string{
		"fak_sched_running 1",
		"fak_sched_waiting 1",
		"fak_sched_tokens_in_use 7",
		"fak_sched_admitted_total 1",
		"fak_sched_queued_total 1",
		"fak_sched_shed_total 1",
		"fak_sched_denied_total 0",
		"# TYPE fak_sched_running gauge",
		"# TYPE fak_sched_admitted_total counter",
	} {
		if !strings.Contains(out, want+"\n") {
			t.Fatalf("live /metrics surface missing %q\n--- got ---\n%s", want, out)
		}
	}

	// Detaching takes the family back off the surface — host-injected, inert by default.
	srv.SetAdmissionController(nil)
	if post := srv.renderMetrics(); strings.Contains(post, schedMetricPrefix) {
		t.Fatalf("fak_sched_* still present after detaching the controller:\n%s", post)
	}
}

// TestNativeGatewayNewAttachesAdmissionController is the issue-#35 live-worker witness:
// a native in-kernel gateway gets the default admission controller at construction time,
// so a real fak-native worker exposes fak_sched_* load without a separate CLI-only attach.
// Proxy/mock gateways stay inert unless their host explicitly calls SetAdmissionController.
func TestNativeGatewayNewAttachesAdmissionController(t *testing.T) {
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	noop := func(string, ...any) {}

	native, err := New(Config{
		EngineID:      "test",
		Model:         "test-model",
		InKernelModel: &model.Model{},
		Tokenizer:     &tokenizer.Tokenizer{},
		Logf:          noop,
	})
	if err != nil {
		t.Fatalf("New(native): %v", err)
	}
	t.Cleanup(native.Close)
	if native.admissionCtl == nil {
		t.Fatal("native admission controller is nil, want default controller attached")
	}
	if out := native.renderMetrics(); !strings.Contains(out, "fak_sched_max_num_seqs 256\n") {
		t.Fatalf("native /metrics missing default fak_sched_* family:\n%s", out)
	}

	proxy, err := New(Config{
		EngineID:      "test",
		Model:         "test-model",
		BaseURL:       "http://127.0.0.1:1",
		InKernelModel: &model.Model{},
		Tokenizer:     &tokenizer.Tokenizer{},
		Logf:          noop,
	})
	if err != nil {
		t.Fatalf("New(proxy): %v", err)
	}
	t.Cleanup(proxy.Close)
	if proxy.admissionCtl != nil {
		t.Fatal("proxy admission controller attached by default, want native-only attachment")
	}
}

// TestLoadedModelMissingTokenizer is the #13478 startup-admission witness: weights
// without a tokenizer cannot expose scripted chat, while each intentional serving
// mode remains available.
func TestLoadedModelMissingTokenizer(t *testing.T) {
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	base := Config{EngineID: "test", Model: "test-model", Logf: func(string, ...any) {}}

	t.Run("refuses loaded weights before a chat handler is available", func(t *testing.T) {
		cfg := base
		cfg.InKernelModel = &model.Model{}
		srv, err := New(cfg)
		if err == nil {
			if srv != nil {
				srv.Close()
			}
			t.Fatal("New(weights without tokenizer) = nil error, want typed configuration error")
		}
		if srv != nil {
			srv.Close()
			t.Fatal("New(weights without tokenizer) returned a server; chat handler must be unavailable")
		}
		errType := reflect.TypeOf(err)
		if errType == nil || errType.Kind() != reflect.Pointer || errType.Elem().Name() != "ConfigError" || errType.Elem().PkgPath() != "github.com/anthony-chaudhary/fak/internal/gateway" {
			t.Fatalf("New(weights without tokenizer) error = %T %v, want *gateway.ConfigError", err, err)
		}
		errValue := reflect.ValueOf(err).Elem()
		field := errValue.FieldByName("Field")
		if !field.IsValid() || field.Kind() != reflect.String || field.String() != "Tokenizer" {
			t.Fatalf("ConfigError.Field = %v, want Tokenizer", field)
		}
		reason := errValue.FieldByName("Reason")
		if !reason.IsValid() || reason.Kind() != reflect.String || reason.String() == "" {
			t.Fatal("ConfigError.Reason is empty, want actionable reason")
		}
	})

	t.Run("keeps explicit offline synthetic mode", func(t *testing.T) {
		srv, err := New(base)
		if err != nil {
			t.Fatalf("New(offline synthetic): %v", err)
		}
		srv.Close()
		if _, ok := srv.planner.(*agent.MockPlanner); !ok {
			t.Fatalf("offline planner = %T, want *agent.MockPlanner", srv.planner)
		}
	})

	t.Run("keeps valid local model and tokenizer", func(t *testing.T) {
		cfg := base
		cfg.InKernelModel = &model.Model{}
		cfg.Tokenizer = &tokenizer.Tokenizer{}
		srv, err := New(cfg)
		if err != nil {
			t.Fatalf("New(valid local model): %v", err)
		}
		srv.Close()
		if _, ok := srv.planner.(*agent.InKernelPlanner); !ok {
			t.Fatalf("local planner = %T, want *agent.InKernelPlanner", srv.planner)
		}
	})

	t.Run("keeps explicit proxy with loaded weights and nil tokenizer", func(t *testing.T) {
		cfg := base
		cfg.InKernelModel = &model.Model{}
		cfg.BaseURL = "http://127.0.0.1:1"
		srv, err := New(cfg)
		if err != nil {
			t.Fatalf("New(explicit proxy): %v", err)
		}
		srv.Close()
		if _, ok := srv.planner.(*agent.HTTPPlanner); !ok {
			t.Fatalf("proxy planner = %T, want *agent.HTTPPlanner", srv.planner)
		}
	})
}

// TestServedAdmissionSheds429BeforePlanner is the live issue-#35 backpressure witness:
// with the native serving gate wired into the gateway, one request holds the only running
// slot, one request fills the waiting queue, and the next request gets a real HTTP 429
// before it reaches the planner instead of joining an unbounded queue.
func TestServedAdmissionSheds429BeforePlanner(t *testing.T) {
	srv := newTestServer(t)
	ctl := NewAdmissionController(AdmissionPolicy{MaxNumSeqs: 1, MaxWaiting: 1, AgingRounds: 1})
	srv.SetAdmissionController(ctl)

	planner := newBlockingAdmissionPlanner()
	defer planner.Release()
	srv.planner = planner
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	first := make(chan int, 1)
	go func() { first <- postAdmissionChat(t, ts.URL, "first") }()
	select {
	case <-planner.entered:
	case <-time.After(2 * time.Second):
		t.Fatal("first request never reached the planner")
	}

	second := make(chan int, 1)
	go func() { second <- postAdmissionChat(t, ts.URL, "second") }()
	deadline := time.Now().Add(2 * time.Second)
	for {
		if st := ctl.Stats(); st.Running == 1 && st.Waiting == 1 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("second request did not fill waiting queue; stats=%+v", ctl.Stats())
		}
		time.Sleep(10 * time.Millisecond)
	}

	if status := postAdmissionChat(t, ts.URL, "third"); status != http.StatusTooManyRequests {
		t.Fatalf("third status = %d, want 429", status)
	}
	if calls := planner.Calls(); calls != 1 {
		t.Fatalf("planner calls after shed = %d, want only the first request reached planner", calls)
	}

	planner.Release()
	if status := <-first; status != http.StatusOK {
		t.Fatalf("first status = %d, want 200", status)
	}
	if status := <-second; status != http.StatusOK {
		t.Fatalf("second status = %d, want 200 after first releases", status)
	}
	if st := ctl.Stats(); st.Running != 0 || st.Waiting != 0 || st.Shed != 1 || st.Admitted != 2 {
		t.Fatalf("final admission stats = %+v, want running=0 waiting=0 shed=1 admitted=2", st)
	}
}

// floodID names the r-th flood arrival without time/randomness, so the scenario is
// byte-reproducible across machines.
func floodID(r int) string {
	return "flood-" + strconv.Itoa(r)
}

type blockingAdmissionPlanner struct {
	entered     chan struct{}
	release     chan struct{}
	enterOnce   sync.Once
	releaseOnce sync.Once
	mu          sync.Mutex
	calls       int
}

func newBlockingAdmissionPlanner() *blockingAdmissionPlanner {
	return &blockingAdmissionPlanner{entered: make(chan struct{}), release: make(chan struct{})}
}

func (p *blockingAdmissionPlanner) Complete(ctx context.Context, _ []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	p.mu.Lock()
	p.calls++
	p.mu.Unlock()
	p.enterOnce.Do(func() { close(p.entered) })
	select {
	case <-p.release:
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	return &agent.Completion{
		Message:      agent.Message{Role: agent.RoleAssistant, Content: "ok"},
		FinishReason: "stop",
		Usage:        agent.Usage{PromptTokens: 1, CompletionTokens: 1, TotalTokens: 2},
		Model:        "admission-test",
	}, nil
}

func (*blockingAdmissionPlanner) Model() string { return "admission-test" }

func (p *blockingAdmissionPlanner) Release() {
	p.releaseOnce.Do(func() { close(p.release) })
}

func (p *blockingAdmissionPlanner) Calls() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.calls
}

func postAdmissionChat(t *testing.T, base, trace string) int {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, base+"/v1/chat/completions", strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"hello"}],"max_tokens":1}`))
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set(traceHeader, trace)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("POST chat: %v", err)
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, resp.Body)
	return resp.StatusCode
}

// TestMaxQueuedTokensShed verifies the vLLM-borrowed MaxQueuedTokens TTFT-QoS queue admission cap (#10727).
// Even if waiting queue length is well below MaxWaiting, a burst of large-prompt requests
// exceeding MaxQueuedTokens is shed at the front door to protect TTFT.
func TestMaxQueuedTokensShed(t *testing.T) {
	c := NewAdmissionController(AdmissionPolicy{
		MaxNumSeqs:      1,
		MaxWaiting:      100,
		MaxQueuedTokens: 10000,
		AgingRounds:     1,
	})

	// Fill the running set so subsequent requests must queue.
	if v := c.Offer(SeqRequest{TraceID: "running", Tokens: 500}); v != VerdictAdmitted {
		t.Fatalf("running request: verdict = %s, want admitted", v)
	}

	// First waiting request: 6,000 tokens. Fits within MaxQueuedTokens = 10,000.
	if v := c.Offer(SeqRequest{TraceID: "req1", Tokens: 6000}); v != VerdictQueued {
		t.Fatalf("req1: verdict = %s, want queued", v)
	}
	if st := c.Stats(); st.Waiting != 1 || st.QueuedTokens != 6000 {
		t.Fatalf("stats after req1: waiting=%d queuedTokens=%d, want 1/6000", st.Waiting, st.QueuedTokens)
	}

	// Second waiting request: 6,000 tokens. 6,000 + 6,000 = 12,000 > 10,000 => must shed.
	// Note: waiting count is only 1 < MaxWaiting=100.
	if v := c.Offer(SeqRequest{TraceID: "req2", Tokens: 6000}); v != VerdictShed {
		t.Fatalf("req2 exceeding token cap: verdict = %s, want shed", v)
	}
	if st := c.Stats(); st.Waiting != 1 || st.QueuedTokens != 6000 || st.Shed != 1 {
		t.Fatalf("stats after req2 shed: waiting=%d queuedTokens=%d shed=%d, want 1/6000/1", st.Waiting, st.QueuedTokens, st.Shed)
	}

	// Release running request and schedule: req1 promotes from waiting to running.
	c.Complete("running")
	c.Schedule()
	if st := c.Stats(); st.Running != 1 || st.Waiting != 0 || st.QueuedTokens != 0 {
		t.Fatalf("stats after schedule: running=%d waiting=%d queuedTokens=%d, want 1/0/0", st.Running, st.Waiting, st.QueuedTokens)
	}
}

// TestDecodeTTLSchedulerWitness (#9914):
// First witness: queues two requests, advances a fake clock, expires only the old request,
// and proves the scheduler continues the fresh request.
func TestDecodeTTLSchedulerWitness(t *testing.T) {
	c := NewAdmissionController(AdmissionPolicy{MaxNumSeqs: 1, MaxWaiting: 16, AgingRounds: 1})

	// Admit a blocking request so subsequent requests must queue
	c.Offer(SeqRequest{TraceID: "blocking", Tokens: 10})

	t0 := time.Date(2026, 9, 3, 12, 0, 0, 0, time.UTC)
	c.SetClock(func() time.Time { return t0 })

	// Queue request A: short TTL 100ms
	vA := c.Offer(SeqRequest{
		TraceID:   "req_old_a",
		Tokens:    10,
		CreatedAt: t0,
		DecodeTTL: 100 * time.Millisecond,
	})
	if vA != VerdictQueued {
		t.Fatalf("expected req_old_a queued, got %v", vA)
	}

	// Queue request B: fresh TTL 500ms
	vB := c.Offer(SeqRequest{
		TraceID:   "req_fresh_b",
		Tokens:    10,
		CreatedAt: t0,
		DecodeTTL: 500 * time.Millisecond,
	})
	if vB != VerdictQueued {
		t.Fatalf("expected req_fresh_b queued, got %v", vB)
	}

	if st := c.Stats(); st.Waiting != 2 {
		t.Fatalf("expected 2 waiters, got %d", st.Waiting)
	}

	// Advance fake clock past req_old_a's TTL (+200ms) but BEFORE req_fresh_b's TTL
	fakeNow := t0.Add(200 * time.Millisecond)

	expired := c.ExpireRequests(fakeNow)
	if len(expired) != 1 || expired[0] != "req_old_a" {
		t.Fatalf("expected only [req_old_a] expired, got %v", expired)
	}

	if st := c.Stats(); st.Waiting != 1 || st.Expired != 1 {
		t.Fatalf("expected 1 waiter remaining and 1 expired; got waiting=%d, expired=%d", st.Waiting, st.Expired)
	}

	// Complete the blocking request
	c.Complete("blocking")

	// Verify the scheduler continues and admits the fresh request B
	admitted := c.Schedule()
	if len(admitted) != 1 || admitted[0].TraceID != "req_fresh_b" {
		t.Fatalf("expected scheduler to continue fresh request [req_fresh_b], got %v", admitted)
	}

	if st := c.Stats(); st.Running != 1 || st.Waiting != 0 {
		t.Fatalf("expected 1 running, 0 waiting; got running=%d, waiting=%d", st.Running, st.Waiting)
	}
}

func TestAdmissionSessionID(t *testing.T) {
	if got := baseTraceID("trace-1"); got != "trace-1" {
		t.Fatalf("expected trace-1, got %q", got)
	}
	if got := baseTraceID("trace-1#123"); got != "trace-1" {
		t.Fatalf("expected trace-1, got %q", got)
	}
	if got := baseTraceID("   trace-1#456   "); got != "trace-1" {
		t.Fatalf("expected trace-1, got %q", got)
	}

	c := NewAdmissionController(AdmissionPolicy{MaxNumSeqs: 5, TokenBudget: 100})
	lease, err := c.Acquire(context.Background(), SeqRequest{TraceID: "sess-abc", Tokens: 10})
	if err != nil {
		t.Fatalf("Acquire failed: %v", err)
	}
	defer lease.Release()

	st := c.Stats()
	if st.Running != 1 {
		t.Fatalf("expected 1 running, got %d", st.Running)
	}
	for _, req := range c.runningSnapshot() {
		if req.SessionID != "sess-abc" {
			t.Fatalf("expected req.SessionID == sess-abc, got %q", req.SessionID)
		}
		if !strings.HasPrefix(req.TraceID, "sess-abc#") {
			t.Fatalf("expected req.TraceID to have sess-abc# prefix, got %q", req.TraceID)
		}
	}
}

func TestAdmissionSessionPoolBatchBudget(t *testing.T) {
	pool := session.NewPool(100)
	c := NewAdmissionController(AdmissionPolicy{TokenBudget: 1000, MaxNumSeqs: 10})
	c.SetFleet(pool)
	if c.Pool() != pool {
		t.Fatal("Pool() getter mismatch")
	}

	// 60 tokens fit within pool (100) and token budget (1000)
	v1 := c.Offer(SeqRequest{TraceID: "req-1", Tokens: 60})
	if v1 != VerdictAdmitted {
		t.Fatalf("expected req-1 admitted, got %v", v1)
	}
	if rem := pool.Remaining(); rem != 40 {
		t.Fatalf("expected pool remaining 40, got %d", rem)
	}

	// 50 tokens exceed remaining 40 in pool -> shed
	v2 := c.Offer(SeqRequest{TraceID: "req-2", Tokens: 50})
	if v2 != VerdictShed {
		t.Fatalf("expected req-2 shed due to pool budget, got %v", v2)
	}

	// Cancel req-1 -> tokens returned to pool
	c.cancelAdmission("req-1")
	if rem := pool.Remaining(); rem != 100 {
		t.Fatalf("expected pool remaining 100 after cancel, got %d", rem)
	}
}

func TestAdmissionWeightedFairScheduling(t *testing.T) {
	c := NewAdmissionController(AdmissionPolicy{MaxNumSeqs: 10, TokenBudget: 1000})
	tbl := session.NewTable()
	sched := session.NewScheduler(session.WeightedFair)
	c.SetTable(tbl)
	c.SetSequencer(sched)
	c.SetOrder(session.WeightedFair)

	if c.Table() != tbl {
		t.Fatal("Table getter mismatch")
	}
	if c.Scheduler() != sched {
		t.Fatal("Scheduler getter mismatch")
	}
	if c.Order() != session.WeightedFair {
		t.Fatal("Order getter mismatch")
	}

	tbl.SetPriority("sess-a", 0) // weight (2-0)+1 = 3
	tbl.SetPriority("sess-b", 2) // weight (2-2)+1 = 1

	// Block admission so requests queue up
	c.Offer(SeqRequest{TraceID: "blocker", Tokens: 1000})

	// Offer 3 requests for sess-a, 1 for sess-b
	c.Offer(SeqRequest{TraceID: "req_a1", SessionID: "sess-a", Tokens: 10})
	c.Offer(SeqRequest{TraceID: "req_a2", SessionID: "sess-a", Tokens: 10})
	c.Offer(SeqRequest{TraceID: "req_a3", SessionID: "sess-a", Tokens: 10})
	c.Offer(SeqRequest{TraceID: "req_b1", SessionID: "sess-b", Tokens: 10})

	// Unblock
	c.Complete("blocker")

	// Schedule should pick in 3:1 smooth sequence: req_a1, req_a2, req_b1, req_a3
	admitted := c.Schedule()
	if len(admitted) != 4 {
		t.Fatalf("expected 4 admitted, got %d", len(admitted))
	}
	want := []string{"req_a1", "req_a2", "req_b1", "req_a3"}
	for i, w := range want {
		if admitted[i].TraceID != w {
			t.Fatalf("admitted[%d] = %q, want %q", i, admitted[i].TraceID, w)
		}
	}
}

// TestAdmissionTokenBudgetMeasuredFromWarmupCapacity tests acceptance criteria for issue #5266:
// deriving admission token budget from measured warmup capacity.
func TestAdmissionTokenBudgetMeasuredFromWarmupCapacity(t *testing.T) {
	// AC 1: Native serve with measurable KV capacity sets TokenBudget from measurement (not 8192), witnessed deterministically:
	srv := newTestServer(t)
	srv.SetWarmupCapacity(kvbudget.WarmupCapacity{UsableBytes: 100_000, BytesPerToken: 10})
	ctl := NewAdmissionController(DefaultAdmissionPolicy())
	srv.SetAdmissionController(ctl)

	if got, want := ctl.Policy().TokenBudget, 9000; got != want {
		t.Fatalf("ctl.Policy().TokenBudget = %d, want %d", got, want)
	}
	if got, want := ctl.TokenBudgetProvenance(), "measured"; got != want {
		t.Fatalf("ctl.TokenBudgetProvenance() = %q, want %q", got, want)
	}
	wantMetric1 := `fak_sched_token_budget{provenance="measured"} 9000`
	if metrics := srv.renderMetrics(); !strings.Contains(metrics, wantMetric1) {
		t.Fatalf("renderMetrics() missing %q, got:\n%s", wantMetric1, metrics)
	}

	// AC 2: Serve with no measurable capacity is byte-for-byte unchanged:
	srv2 := newTestServer(t)
	ctl2 := NewAdmissionController(DefaultAdmissionPolicy())
	srv2.SetAdmissionController(ctl2)

	if got, want := ctl2.Policy().TokenBudget, 8192; got != want {
		t.Fatalf("ctl2.Policy().TokenBudget = %d, want %d", got, want)
	}
	if got, want := ctl2.TokenBudgetProvenance(), "default"; got != want {
		t.Fatalf("ctl2.TokenBudgetProvenance() = %q, want %q", got, want)
	}
	wantMetric2 := `fak_sched_token_budget{provenance="default"} 8192`
	if metrics2 := srv2.renderMetrics(); !strings.Contains(metrics2, wantMetric2) {
		t.Fatalf("srv2.renderMetrics() missing %q, got:\n%s", wantMetric2, metrics2)
	}

	// AC 3: Over-budget max_total_tokens fails fast with actionable message:
	err := srv.CheckMaxTotalTokens(10000)
	if err == nil {
		t.Fatal("CheckMaxTotalTokens(10000) = nil, want error")
	}
	if !strings.Contains(err.Error(), "max_total_tokens (10000) exceeds admission token budget") {
		t.Fatalf("err %q does not contain expected prefix", err.Error())
	}
	if !strings.Contains(err.Error(), "decrease --max-batch-prefill-tokens or --max-total-tokens") {
		t.Fatalf("err %q does not contain expected remediation advice", err.Error())
	}
}

// TestAdmissionScheduleOrdersEqualPriorityByDeadline pins the EDF tiebreak: within equal
// effective priority the earliest deadline (CreatedAt+DecodeTTL) is admitted first, a
// request with no deadline follows every deadline-carrying one, and no-deadline waiters
// keep FIFO order. A strictly higher priority still beats an earlier deadline.
func TestAdmissionScheduleOrdersEqualPriorityByDeadline(t *testing.T) {
	t0 := time.Date(2026, 10, 6, 0, 0, 0, 0, time.UTC)
	drain := func(c *AdmissionController, first string) []string {
		t.Helper()
		var order []string
		running := first
		for {
			if !c.Complete(running) {
				t.Fatalf("Complete(%s) reported not-running", running)
			}
			got := c.Schedule()
			if len(got) == 0 {
				return order
			}
			if len(got) != 1 {
				t.Fatalf("Schedule admitted %d requests with a 1-seq cap, want 1", len(got))
			}
			running = got[0].TraceID
			order = append(order, running)
		}
	}

	c := NewAdmissionController(AdmissionPolicy{MaxNumSeqs: 1, MaxWaiting: 16, AgingRounds: 1_000_000})
	c.SetClock(func() time.Time { return t0 })
	c.Offer(SeqRequest{TraceID: "blocker", Priority: 0})
	for _, r := range []SeqRequest{
		{TraceID: "a-none", Priority: 3},
		{TraceID: "b-late", Priority: 3, CreatedAt: t0, DecodeTTL: 30 * time.Second},
		{TraceID: "c-none", Priority: 3},
		{TraceID: "d-early", Priority: 3, CreatedAt: t0, DecodeTTL: 10 * time.Second},
	} {
		if v := c.Offer(r); v != VerdictQueued {
			t.Fatalf("%s: verdict = %s, want queued", r.TraceID, v)
		}
	}
	if got, want := drain(c, "blocker"), []string{"d-early", "b-late", "a-none", "c-none"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("equal-priority dequeue order = %v, want %v", got, want)
	}

	c = NewAdmissionController(AdmissionPolicy{MaxNumSeqs: 1, MaxWaiting: 16, AgingRounds: 1_000_000})
	c.SetClock(func() time.Time { return t0 })
	c.Offer(SeqRequest{TraceID: "blocker", Priority: 0})
	c.Offer(SeqRequest{TraceID: "urgent-low", Priority: 4, CreatedAt: t0, DecodeTTL: time.Second})
	c.Offer(SeqRequest{TraceID: "high", Priority: 1})
	if got, want := drain(c, "blocker"), []string{"high", "urgent-low"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("priority-vs-deadline dequeue order = %v, want %v", got, want)
	}
}

// TestAdmissionSplitPrefillAndTotalBudget pins the two-budget round check: with room in
// the total token budget, a second waiter whose prompt would push the round's admitted
// prompt tokens over PrefillTokenBudget stays queued until the next round; a zero prefill
// budget admits both in one round.
func TestAdmissionSplitPrefillAndTotalBudget(t *testing.T) {
	round := func(prefill int) (first, second []SeqRequest) {
		t.Helper()
		c := NewAdmissionController(AdmissionPolicy{TokenBudget: 4096, PrefillTokenBudget: prefill, MaxWaiting: 16, AgingRounds: 1})
		if v := c.Offer(SeqRequest{TraceID: "blocker", Tokens: 4096}); v != VerdictAdmitted {
			t.Fatalf("blocker: verdict = %s, want admitted", v)
		}
		for _, id := range []string{"p1", "p2"} {
			if v := c.Offer(SeqRequest{TraceID: id, Tokens: 1000, PromptTokens: 800}); v != VerdictQueued {
				t.Fatalf("%s: verdict = %s, want queued", id, v)
			}
		}
		if !c.Complete("blocker") {
			t.Fatal("Complete(blocker) reported not-running")
		}
		return c.Schedule(), c.Schedule()
	}
	ids := func(rs []SeqRequest) []string {
		out := []string{}
		for _, r := range rs {
			out = append(out, r.TraceID)
		}
		return out
	}

	first, second := round(1024)
	if got := ids(first); !reflect.DeepEqual(got, []string{"p1"}) {
		t.Fatalf("prefill budget 1024: first round admitted %v, want [p1]", got)
	}
	if got := ids(second); !reflect.DeepEqual(got, []string{"p2"}) {
		t.Fatalf("prefill budget 1024: second round admitted %v, want [p2]", got)
	}

	first, second = round(0)
	if got := ids(first); !reflect.DeepEqual(got, []string{"p1", "p2"}) {
		t.Fatalf("prefill budget disabled: first round admitted %v, want [p1 p2]", got)
	}
	if len(second) != 0 {
		t.Fatalf("prefill budget disabled: second round admitted %v, want none", ids(second))
	}
}

// fak-test:runtime fast est=2ms lane=default
func TestAdmissionEDFMode(t *testing.T) {
	at := time.Date(2026, 11, 9, 0, 0, 0, 0, time.UTC)
	for _, tc := range []struct {
		name     string
		mode     AdmissionMode
		weighted bool
		want     []string
	}{
		{"default", AdmissionModePriority, false, []string{"none", "late", "ttl", "early", "tie"}},
		{"edf", AdmissionModeEDF, false, []string{"ttl", "early", "tie", "late", "none"}},
		{"edf_over_weighted_fair", AdmissionModeEDF, true, []string{"ttl", "early", "tie", "late", "none"}},
		{"unknown_mode", AdmissionMode(255), false, []string{"none", "late", "ttl", "early", "tie"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := NewAdmissionController(AdmissionPolicy{Mode: tc.mode, MaxNumSeqs: 1, TokenBudget: 4, MaxWaiting: 8})
			c.SetClock(func() time.Time { return at })
			if tc.weighted {
				c.SetOrder(session.WeightedFair)
			}
			if v := c.Offer(SeqRequest{TraceID: "blocker", Tokens: 4}); v != VerdictAdmitted {
				t.Fatal(v)
			}
			for _, req := range []SeqRequest{
				{TraceID: "none", Priority: 0, Tokens: 2},
				{TraceID: "late", Priority: 1, Tokens: 2, Deadline: at.Add(time.Minute)},
				{TraceID: "tie", Priority: 4, Tokens: 2, Deadline: at.Add(10 * time.Second)},
				{TraceID: "early", Priority: 3, Tokens: 2, Deadline: at.Add(10 * time.Second)},
				{TraceID: "ttl", Priority: 2, Tokens: 2, Deadline: at.Add(30 * time.Second), CreatedAt: at, DecodeTTL: time.Second},
			} {
				if v := c.Offer(req); v != VerdictQueued {
					t.Fatalf("%s = %s, want queued", req.TraceID, v)
				}
			}
			running := "blocker"
			for i, want := range tc.want {
				if !c.Complete(running) {
					t.Fatalf("Complete(%s) failed", running)
				}
				got := c.Schedule()
				if len(got) != 1 || got[0].TraceID != want {
					t.Fatalf("dequeue[%d] = %+v, want %s", i, got, want)
				}
				running = got[0].TraceID
			}
			c.Complete(running)
			if st := c.Stats(); st.Running != 0 || st.Waiting != 0 || st.TokensInUse != 0 || st.QueuedTokens != 0 {
				t.Fatalf("final accounting = %+v", st)
			}
		})
	}
}

// fak-test:runtime fast est=1ms lane=default
func TestAdmissionEDFPreservesBudgetHeadOfLine(t *testing.T) {
	at := time.Date(2026, 11, 9, 0, 0, 0, 0, time.UTC)
	c := NewAdmissionController(AdmissionPolicy{Mode: AdmissionModeEDF, MaxNumSeqs: 3,
		TokenBudget: 6, PrefillTokenBudget: 3, MaxWaiting: 8})
	c.SetClock(func() time.Time { return at })
	c.Offer(SeqRequest{TraceID: "blocker", Tokens: 4})
	c.Offer(SeqRequest{TraceID: "urgent", Priority: 9, Tokens: 4, PromptTokens: 2, Deadline: at.Add(time.Second)})
	c.Offer(SeqRequest{TraceID: "later", Priority: 1, Tokens: 2, PromptTokens: 2, Deadline: at.Add(time.Minute)})
	if got := c.Schedule(); len(got) != 0 {
		t.Fatalf("urgent over-budget head was bypassed: %+v", got)
	}
	c.Complete("blocker")
	if got := c.Schedule(); len(got) != 1 || got[0].TraceID != "urgent" {
		t.Fatalf("prefill round budget not preserved: %+v", got)
	}
	if got := c.Schedule(); len(got) != 1 || got[0].TraceID != "later" {
		t.Fatalf("next round did not fill remaining token capacity: %+v", got)
	}
	if st := c.Stats(); st.Running != 2 || st.TokensInUse != 6 || st.Waiting != 0 || st.QueuedTokens != 0 {
		t.Fatalf("budget accounting = %+v", st)
	}
	c.Complete("urgent")
	c.Complete("later")
}

// TestAdmissionTenantTokenWindow pins the borrowed VTC per-tenant token-fairness
// tracker (aibrix-3, vllm-project/aibrix pkg/plugins/gateway/algorithms/vtc/
// token_tracker.go @ a89b94a574b2, Apache-2.0, ADAPT): the gate's per-tenant
// verdict axis carries a sliding-window input/output token tracker that charges
// each tenant's ADMISSION-TIME estimate (prompt share at InputWeight, planned
// decode share at OutputWeight) when its request enters the running set, expires
// buckets that slide out of the window, and reports per-tenant totals plus the
// cross-tenant extrema a placement consumer weights by owed tokens.
//
// fak-test:runtime fast est=1ms lane=default
func TestAdmissionTenantTokenWindow(t *testing.T) {
	// Disabled by default: the surface is inert until installed (zero Window).
	c0 := NewAdmissionController(DefaultAdmissionPolicy())
	if w := c0.TenantTokenWindow(); w != (TenantTokenWindow{}) {
		t.Fatalf("default tenant window = %+v, want zero/disabled", w)
	}
	if got, ok := c0.TenantTokens("t1"); ok || got != 0 {
		t.Fatalf("disabled tracker: TenantTokens = %d (ok=%v), want none", got, ok)
	}
	if _, _, active := c0.TenantTokenExtrema(); active {
		t.Fatal("disabled tracker reported active extrema")
	}

	clk := time.Date(2026, 11, 11, 12, 0, 0, 0, time.UTC)
	c := NewAdmissionController(AdmissionPolicy{MaxNumSeqs: 1, MaxWaiting: 16})
	c.SetClock(func() time.Time { return clk })
	c.SetTenantTokenWindow(TenantTokenWindow{Window: 10 * time.Minute, Bucket: 1 * time.Minute})

	// t1 admitted on the fast path: prompt 40 @ weight 1 + decode 60 @ weight 2 = 160.
	if v := c.Offer(SeqRequest{TraceID: "r1", SessionID: "t1", Tokens: 100, PromptTokens: 40}); v != VerdictAdmitted {
		t.Fatalf("r1 verdict = %s, want admitted", v)
	}
	// t2 waits behind the saturated slot: queueing charges nothing.
	if v := c.Offer(SeqRequest{TraceID: "r2", SessionID: "t2", Tokens: 50, PromptTokens: 50}); v != VerdictQueued {
		t.Fatalf("r2 verdict = %s, want queued", v)
	}
	if got, ok := c.TenantTokens("t1"); !ok || got != 160 {
		t.Fatalf("t1 window total = %d (ok=%v), want 160", got, ok)
	}
	if got, ok := c.TenantTokens("t2"); ok || got != 0 {
		t.Fatalf("queued t2 window total = %d (ok=%v), want none", got, ok)
	}
	if mn, mx, active := c.TenantTokenExtrema(); !active || mn != 160 || mx != 160 {
		t.Fatalf("extrema after one charge = (%d,%d,active=%v), want (160,160,true)", mn, mx, active)
	}

	// Promotion five minutes later charges the waiter's own estimate into a newer
	// bucket: prompt 50 @ 1 + decode 0 @ 2 = 50.
	clk = clk.Add(5 * time.Minute)
	if !c.Complete("r1") {
		t.Fatal("Complete(r1) reported not-running")
	}
	if got := c.Schedule(); len(got) != 1 || got[0].TraceID != "r2" {
		t.Fatalf("Schedule admitted %v, want [r2]", got)
	}
	if got, ok := c.TenantTokens("t2"); !ok || got != 50 {
		t.Fatalf("t2 window total after promotion = %d (ok=%v), want 50", got, ok)
	}
	if mn, mx, active := c.TenantTokenExtrema(); !active || mn != 50 || mx != 160 {
		t.Fatalf("extrema after two charges = (%d,%d,active=%v), want (50,160,true)", mn, mx, active)
	}
	if _, ok := c.TenantTokens("unknown"); ok {
		t.Fatal("unknown tenant reported a total")
	}

	// Sliding window: past the 10-minute bound the cutoff is 12:01 — t1's 12:00
	// bucket lapses (its entry is dropped entirely) while t2's 12:05 bucket stays.
	clk = clk.Add(6 * time.Minute) // 12:11
	if got, ok := c.TenantTokens("t1"); ok || got != 0 {
		t.Fatalf("t1 after expiry = %d (ok=%v), want none", got, ok)
	}
	if got, ok := c.TenantTokens("t2"); !ok || got != 50 {
		t.Fatalf("t2 after expiry = %d (ok=%v), want 50", got, ok)
	}
	if mn, mx, active := c.TenantTokenExtrema(); !active || mn != 50 || mx != 50 {
		t.Fatalf("extrema after expiry = (%d,%d,active=%v), want (50,50,true)", mn, mx, active)
	}

	// Non-positive weights fall back to the vtc-basic defaults (1/2), and a
	// negative planned-decode share clamps to zero instead of refunding.
	c2 := NewAdmissionController(DefaultAdmissionPolicy())
	c2.SetClock(func() time.Time { return clk })
	c2.SetTenantTokenWindow(TenantTokenWindow{Window: time.Hour})
	if w := c2.TenantTokenWindow(); w.Bucket != DefaultTenantTokenBucket || w.InputWeight != 1 || w.OutputWeight != 2 {
		t.Fatalf("normalized window = %+v, want bucket %s weights 1/2", w, DefaultTenantTokenBucket)
	}
	if v := c2.Offer(SeqRequest{TraceID: "x", SessionID: "t3", Tokens: 10, PromptTokens: 40}); v != VerdictAdmitted {
		t.Fatalf("x verdict = %s, want admitted", v)
	}
	if got, ok := c2.TenantTokens("t3"); !ok || got != 40 {
		t.Fatalf("t3 window total = %d (ok=%v), want 40 (40*1 + clamp(10-40)*2)", got, ok)
	}

	// Reinstalling with a disabled window clears tracked usage.
	c2.SetTenantTokenWindow(TenantTokenWindow{})
	if got, ok := c2.TenantTokens("t3"); ok || got != 0 {
		t.Fatalf("after disable: t3 = %d (ok=%v), want none", got, ok)
	}
}
