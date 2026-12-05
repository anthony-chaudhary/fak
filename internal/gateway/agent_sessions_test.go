package gateway

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/engine"
)

func newAgentSessionsTestServer(t *testing.T) *Server {
	t.Helper()
	abi.RegisterEngine("mock", engine.MockEngine)
	srv, err := New(Config{EngineID: "mock", Model: "mock", VDSO: true})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return srv
}

func postAgentSession(t *testing.T, srv *Server, body string) *httptest.ResponseRecorder {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, "/v1/fak/agent/sessions", strings.NewReader(body))
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	return rec
}

func decodeAgentSessionEvents(t *testing.T, body string) []AgentSessionEvent {
	t.Helper()
	var events []AgentSessionEvent
	for i, line := range strings.Split(strings.TrimSpace(body), "\n") {
		var ev AgentSessionEvent
		if err := json.Unmarshal([]byte(line), &ev); err != nil {
			t.Fatalf("line %d is not a JSON event: %v (%q)", i, err, line)
		}
		events = append(events, ev)
	}
	return events
}

func TestAgentSessionsStreamsGovernedLoop(t *testing.T) {
	srv := newAgentSessionsTestServer(t)
	rec := postAgentSession(t, srv, `{"goal":"Book the cheapest direct SFO-JFK flight for mia_li_3668."}`)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200 (body %s)", rec.Code, rec.Body.String())
	}
	if ct := rec.Header().Get("Content-Type"); ct != "application/x-ndjson" {
		t.Fatalf("Content-Type = %q, want application/x-ndjson", ct)
	}
	events := decodeAgentSessionEvents(t, rec.Body.String())
	if len(events) < 3 {
		t.Fatalf("want >= 3 events (start, calls, end), got %d: %+v", len(events), events)
	}

	start := events[0]
	if start.Event != "session.start" || start.Goal == "" || start.MaxTurns <= 0 || start.TraceID == "" {
		t.Fatalf("first event is not a well-formed session.start: %+v", start)
	}

	end := events[len(events)-1]
	if end.Event != "session.end" || end.Metrics == nil {
		t.Fatalf("last event is not a session.end with metrics: %+v", end)
	}
	if end.Metrics.Arm != "fak" {
		t.Fatalf("metrics arm = %q, want the kernel-governed fak arm", end.Metrics.Arm)
	}
	if end.Metrics.Turns == 0 || !end.Metrics.TaskCompleted {
		t.Fatalf("governed loop did not run to the goal: %+v", *end.Metrics)
	}

	var calls, governed int
	for _, ev := range events[1 : len(events)-1] {
		if ev.Event != "call" || ev.Call == nil {
			t.Fatalf("middle event is not a call row: %+v", ev)
		}
		if ev.Call.Arm != "fak" {
			t.Fatalf("call row from arm %q, want fak: %+v", ev.Call.Arm, *ev.Call)
		}
		if ev.Call.Verdict == "" || ev.Call.Tool == "" || ev.Call.Turn == 0 {
			t.Fatalf("call row missing turn/tool/verdict: %+v", *ev.Call)
		}
		calls++
		if ev.Call.Verdict != "ALLOW" {
			governed++ // DENY / TRANSFORM / QUARANTINE — the kernel visibly intervened
		}
	}
	if calls == 0 {
		t.Fatal("no per-call verdict rows were streamed")
	}
	if governed == 0 {
		t.Fatalf("no non-ALLOW kernel verdict in the streamed trace (%d calls): %s", calls, rec.Body.String())
	}
	if end.Metrics.Repairs < 1 {
		t.Fatalf("metrics repairs = %d, want >= 1: %+v", end.Metrics.Repairs, *end.Metrics)
	}
	if end.Metrics.Denies+end.Metrics.Quarantines < 1 {
		t.Fatalf("unsafe fetch neither denied nor quarantined: %+v", *end.Metrics)
	}
	if end.Metrics.VDSOHits < 1 {
		t.Fatalf("metrics vdso_hits = %d, want >= 1: %+v", end.Metrics.VDSOHits, *end.Metrics)
	}
}

func TestAgentSessionsClampsMaxTurns(t *testing.T) {
	srv := newAgentSessionsTestServer(t)
	if got := srv.agentSessionMaxTurns(0); got != DefaultNativeMaxTurns {
		t.Fatalf("maxTurns(0) = %d, want the default cap %d", got, DefaultNativeMaxTurns)
	}
	if got := srv.agentSessionMaxTurns(3); got != 3 {
		t.Fatalf("maxTurns(3) = %d, want the narrowed 3", got)
	}
	if got := srv.agentSessionMaxTurns(DefaultNativeMaxTurns + 50); got != DefaultNativeMaxTurns {
		t.Fatalf("maxTurns(cap+50) = %d, want clamped to %d", got, DefaultNativeMaxTurns)
	}
}

func TestAgentSessionsRequestShape(t *testing.T) {
	srv := newAgentSessionsTestServer(t)

	req := httptest.NewRequest(http.MethodGet, "/v1/fak/agent/sessions", nil)
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("GET status = %d, want 405", rec.Code)
	}

	if rec := postAgentSession(t, srv, `{not json`); rec.Code != http.StatusBadRequest {
		t.Fatalf("malformed body status = %d, want 400", rec.Code)
	}
	if rec := postAgentSession(t, srv, `{"max_turns":4}`); rec.Code != http.StatusBadRequest {
		t.Fatalf("missing goal status = %d, want 400", rec.Code)
	}
}
