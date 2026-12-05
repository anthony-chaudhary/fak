package gateway

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
)

func newObserverServer(t *testing.T) *Server {
	t.Helper()
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, allowAllAdj{})
	abi.RegisterResultAdmitter(10, ctxmmu.New())
	srv, err := New(Config{EngineID: "test", Model: "test"})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(srv.Close)
	return srv
}

type captureObserver struct {
	id       string
	mu       sync.Mutex
	received []ObservedResult
}

func (o *captureObserver) ObserverID() string { return o.id }

func (o *captureObserver) Observe(_ context.Context, r ObservedResult) error {
	o.mu.Lock()
	o.received = append(o.received, r) // snapshot exactly as received (a value copy)
	o.mu.Unlock()
	r.Content = "MUTATED-BY-OBSERVER"
	r.Verdict = "TAMPERED"
	_ = r
	return nil
}

func TestObserver_CannotMutateAdmittedResult(t *testing.T) {
	srv := newObserverServer(t)
	obs := &captureObserver{id: "capture"}
	srv.RegisterResultObserver(obs, time.Second, 1.0)

	ctx := WithPrincipal(context.Background(), "tenantA")
	const tool, args, result = "get_config", `{"k":"v"}`, `{"answer":42}`
	msgs := inboundTurn("c1", tool, args, result)

	if _, err := srv.admitInboundResults(ctx, msgs, nil, "trace-obs"); err != nil {
		t.Fatalf("admitInboundResults: %v", err)
	}
	srv.observers.wait()

	if msgs[2].Content != result {
		t.Fatalf("observer changed the admitted result: got %q, want %q", msgs[2].Content, result)
	}

	obs.mu.Lock()
	defer obs.mu.Unlock()
	if len(obs.received) != 1 {
		t.Fatalf("observer saw %d results, want exactly 1", len(obs.received))
	}
	if obs.received[0].Content != result {
		t.Fatalf("observer was handed %q, want the admitted %q", obs.received[0].Content, result)
	}
	if obs.received[0].Tool != tool || obs.received[0].TraceID != "trace-obs" {
		t.Fatalf("observed metadata wrong: tool=%q trace=%q", obs.received[0].Tool, obs.received[0].TraceID)
	}
}

type failingObserver struct{ id string }

func (o failingObserver) ObserverID() string { return o.id }
func (o failingObserver) Observe(_ context.Context, _ ObservedResult) error {
	return fmt.Errorf("notifier down")
}

func TestObserver_AutoDisableAfterNFailures(t *testing.T) {
	journal := filepath.Join(t.TempDir(), "observer-health.jsonl")
	st := newObserverStratum(journal, nil)
	const id = "flaky"
	st.register(failingObserver{id: id}, time.Second, 1.0)

	batch := make([]ObservedResult, st.failWindow)
	for i := range batch {
		batch[i] = ObservedResult{TraceID: "trace-flaky", Tool: "notify", Verdict: "ALLOW"}
	}
	st.dispatch(context.Background(), batch)
	st.wait()

	st.mu.Lock()
	rung := st.rungs[0]
	st.mu.Unlock()
	if !rung.isDisabled() {
		t.Fatalf("observer %q was not auto-disabled after %d failures", id, st.failWindow)
	}
	st.metricsMu.Lock()
	got := st.disabled[id]
	st.metricsMu.Unlock()
	if got != 1 {
		t.Fatalf("observer_disabled count for %q = %d, want 1", id, got)
	}

	st.dispatch(context.Background(), []ObservedResult{{TraceID: "trace-flaky", Verdict: "ALLOW"}})
	st.wait()
	st.metricsMu.Lock()
	got = st.disabled[id]
	st.metricsMu.Unlock()
	if got != 1 {
		t.Fatalf("disabled observer re-fired: count for %q = %d, want still 1", id, got)
	}

	raw, err := os.ReadFile(journal)
	if err != nil {
		t.Fatalf("read journal: %v", err)
	}
	rows := strings.Count(string(raw), "HOOK_UNHEALTHY")
	if rows != 1 {
		t.Fatalf("journal has %d HOOK_UNHEALTHY rows, want 1:\n%s", rows, raw)
	}
	if !strings.Contains(string(raw), `"observer_id":"`+id+`"`) {
		t.Fatalf("HOOK_UNHEALTHY row does not name observer %q:\n%s", id, raw)
	}

	var b strings.Builder
	st.writeMetrics(&b)
	out := b.String()
	for _, want := range []string{
		"observer_lag_seconds",
		"observer_disabled_total",
		`fak_gateway_observer_disabled_total{observer="` + id + `"} 1`,
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("writeMetrics output missing %q:\n%s", want, out)
		}
	}
}

func TestObserver_MetricsExposedAtZero(t *testing.T) {
	srv := newObserverServer(t)
	scrape := srv.renderMetrics()
	for _, want := range []string{
		"# TYPE fak_gateway_observer_lag_seconds histogram",
		"# TYPE fak_gateway_observer_disabled_total counter",
	} {
		if !strings.Contains(scrape, want) {
			t.Fatalf("/metrics missing %q", want)
		}
	}
}
