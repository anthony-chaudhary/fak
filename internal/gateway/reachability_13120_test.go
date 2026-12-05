package gateway

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func TestLastAdmissionDecisionResolvesBareServedTrace(t *testing.T) {
	c := NewAdmissionController(DefaultAdmissionPolicy())

	lease, err := c.Acquire(context.Background(), SeqRequest{TraceID: "gw-7", SessionID: "gw-7", Tokens: 64, Priority: 3})
	if err != nil {
		t.Fatalf("Acquire: %v", err)
	}
	defer lease.Release()

	rec, ok := c.LastAdmissionDecision("gw-7")
	if !ok {
		t.Fatal("LastAdmissionDecision(bare served id) missed; the debug request_admission decision half cannot render in production")
	}
	if rec.SessionID != "gw-7" || rec.Tokens != 64 {
		t.Fatalf("receipt = %+v, want the gw-7 admitted receipt", rec)
	}
	if rec.TraceID == "gw-7" {
		t.Fatalf("receipt.TraceID = %q; want the stored suffixed id preserved on the receipt", rec.TraceID)
	}

	if _, ok := c.LastAdmissionDecision(rec.TraceID); !ok {
		t.Fatalf("exact suffixed key %q no longer resolves", rec.TraceID)
	}

	if _, ok := c.LastAdmissionDecision("gw-8"); ok {
		t.Fatal("LastAdmissionDecision(gw-8) returned gw-7's receipt; base-trace matching is not scoped")
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestLastAdmissionDecisionPrefersLatestSuffixedForBase(t *testing.T) {
	c := NewAdmissionController(AdmissionPolicy{TokenBudget: 1, MaxWaiting: 8, AgingRounds: 1})

	l1, err := c.Acquire(context.Background(), SeqRequest{TraceID: "gw-9", SessionID: "gw-9", Tokens: 1, Priority: 1})
	if err != nil {
		t.Fatalf("first Acquire: %v", err)
	}
	defer l1.Release()

	queued := make(chan struct{}, 1)
	c.SetClock(func() time.Time {
		select {
		case queued <- struct{}{}:
		default:
		}
		return time.Unix(1, 0)
	})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan error, 1)
	go func() {
		lease, err := c.Acquire(ctx, SeqRequest{TraceID: "gw-9", SessionID: "gw-9", Tokens: 1, Priority: 1})
		if lease != nil {
			lease.Release()
		}
		done <- err
	}()
	select {
	case <-queued:
	case <-time.After(2 * time.Second):
		t.Fatal("second Acquire never recorded its queued decision")
	}
	if rec, ok := c.LastAdmissionDecision("gw-9#2"); !ok || rec.Verdict != "queued" {
		t.Fatalf("second queued receipt = %+v, found=%v", rec, ok)
	}
	cancel()
	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("second Acquire error = %v, want context.Canceled", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("second Acquire did not finish after cancellation")
	}

	rec, ok := c.LastAdmissionDecision("gw-9")
	if !ok {
		t.Fatal("no bare-trace decision resolved")
	}
	if rec.TraceID != "gw-9#2" {
		t.Fatalf("resolved receipt = %q, want the latest gw-9#2", rec.TraceID)
	}
}

func TestLastAdmissionDecisionHandlesClientTraceWithHash(t *testing.T) {
	c := NewAdmissionController(DefaultAdmissionPolicy())
	lease, err := c.Acquire(context.Background(), SeqRequest{TraceID: "foo#bar", SessionID: "foo#bar", Tokens: 32, Priority: 1})
	if err != nil {
		t.Fatalf("Acquire: %v", err)
	}
	defer lease.Release()

	if rec, ok := c.LastAdmissionDecision("foo#bar"); !ok || rec.TraceID != "foo#bar#1" {
		t.Fatalf("hash-bearing client trace unresolved: rec=%+v ok=%v", rec, ok)
	}
	if _, ok := c.LastAdmissionDecision("foo"); ok {
		t.Fatal("LastAdmissionDecision(foo) borrowed the foo#bar receipt")
	}
}

func TestDualPlannerForwardsNativePhaseReporter(t *testing.T) {
	local := &dualPhaseSide{
		dualSide: dualSide{id: "local-model"},
		byTrace: map[string]agent.NativePhaseObservation{
			"gw-dual": {TraceID: "gw-dual", Phase: agent.NativePhasePrefill},
		},
	}
	proxy := &dualSide{id: "api-model"}

	d, err := NewDualPlanner(proxy, local, "local-model")
	if err != nil {
		t.Fatalf("NewDualPlanner: %v", err)
	}

	reporter, ok := agent.Planner(d).(agent.NativePhaseReporter)
	if !ok {
		t.Fatal("*DualPlanner does not satisfy NativePhaseReporter; the native_phase half cannot render in dual mode")
	}
	obs, ok := reporter.NativePhaseObservation("gw-dual")
	if !ok || obs.Phase != agent.NativePhasePrefill {
		t.Fatalf("observation = %+v/%v, want the local side's prefill observation", obs, ok)
	}
	if _, ok := reporter.NativePhaseObservation("absent"); ok {
		t.Fatal("DualPlanner reported a phase for an unrecorded trace")
	}
}

type dualPhaseSide struct {
	dualSide
	byTrace map[string]agent.NativePhaseObservation
}

func (p *dualPhaseSide) NativePhaseObservation(traceID string) (agent.NativePhaseObservation, bool) {
	o, ok := p.byTrace[traceID]
	return o, ok
}

func TestBeginServedRequestStampsPlannerTrace(t *testing.T) {
	srv := newTestServer(t)

	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	req.Header.Set("X-Trace-Id", "gw-served-42")

	ctx, trace, _, _, _ := srv.beginServedRequest(rec, req)
	if trace != "gw-served-42" {
		t.Fatalf("minted trace = %q, want gw-served-42", trace)
	}
	if got := agent.RequestTraceID(ctx); got != trace {
		t.Fatalf("ctx request trace = %q, want the minted %q stamped at the served boundary", got, trace)
	}
	if got := agent.RequestTraceID(ctx); got == "" {
		t.Fatal("served context carries no request trace id")
	}
}
