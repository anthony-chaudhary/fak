package gateway

import (
	"context"
	"strings"
	"testing"
)

func TestMetricsSessionRefusalReasons(t *testing.T) {
	srv := newTestServer(t)
	srv.listSessions = func(context.Context) []SessionState {
		return []SessionState{
			{TraceID: "wall", Run: "stopped", Reason: "TIME_BUDGET_EXHAUSTED"},
			{TraceID: "spend", Run: "stopped", Reason: "BUDGET_SPEND_EXHAUSTED"},
			{TraceID: "throughput", Run: "stopped", Reason: "THROUGHPUT_BELOW_FLOOR"},
			{TraceID: "operator", Run: "paused", Reason: "maintenance window"},
		}
	}

	text := srv.renderMetrics()
	for _, want := range []string{
		"# TYPE fak_session_refusals gauge",
		`fak_session_refusals{reason="TIME_BUDGET_EXHAUSTED"} 1`,
		`fak_session_refusals{reason="BUDGET_SPEND_EXHAUSTED"} 1`,
		`fak_session_refusals{reason="THROUGHPUT_BELOW_FLOOR"} 1`,
	} {
		if !strings.Contains(text, want) {
			t.Fatalf("metrics missing %q\n--- metrics ---\n%s", want, text)
		}
	}
	if strings.Contains(text, "maintenance window") {
		t.Fatalf("free-form operator reason leaked into metric label:\n%s", text)
	}
}
func TestMetricsSessionGauge(t *testing.T) {
	srv := newTestServer(t)
	srv.listSessions = func(context.Context) []SessionState {
		return []SessionState{
			{TraceID: "a", Run: "running"},
			{TraceID: "b", Run: "running"},
			{TraceID: "c", Run: "throttled"},
			{TraceID: "d", Run: "paused"},
			{TraceID: "e", Run: "weird-token"}, // drift: outside the closed vocabulary
		}
	}

	text := srv.renderMetrics()
	for _, want := range []string{
		"# TYPE fak_sessions gauge",
		`fak_sessions{state="running"} 2`,
		`fak_sessions{state="throttled"} 1`,
		`fak_sessions{state="paused"} 1`,
		`fak_sessions{state="draining"} 0`,
		`fak_sessions{state="stopped"} 0`,
		`fak_sessions{state="weird-token"} 1`,
	} {
		if !strings.Contains(text, want) {
			t.Fatalf("metrics missing %q\n--- metrics ---\n%s", want, text)
		}
	}
	if c := strings.Count(text, "\nfak_sessions{state="); c != 6 { // 5 closed + 1 drift
		t.Fatalf("fak_sessions row count = %d, want 6 (5 closed-vocabulary + 1 drift)\n%s", c, text)
	}
}

func TestMetricsSessionGaugeFoldDecrementsOnGC(t *testing.T) {
	srv := newTestServer(t)
	snap := []SessionState{
		{TraceID: "a", Run: "running"},
		{TraceID: "b", Run: "paused"},
	}
	srv.listSessions = func(context.Context) []SessionState { return snap }

	if text := srv.renderMetrics(); !strings.Contains(text, `fak_sessions{state="running"} 1`) {
		t.Fatalf("pre-GC scrape missing running=1\n%s", text)
	}

	snap = []SessionState{{TraceID: "b", Run: "paused"}}
	text := srv.renderMetrics()
	if !strings.Contains(text, `fak_sessions{state="running"} 0`) {
		t.Fatalf("post-GC scrape did not decrement running to 0\n%s", text)
	}
	if !strings.Contains(text, `fak_sessions{state="paused"} 1`) {
		t.Fatalf("post-GC scrape lost the paused survivor\n%s", text)
	}
}

func TestMetricsSessionGaugeDisabledIsFailClosed(t *testing.T) {
	srv := newTestServer(t)
	text := srv.renderMetrics()
	if strings.Contains(text, "fak_sessions") {
		t.Fatalf("disabled registry emitted a fak_sessions surface:\n%s", text)
	}
}
