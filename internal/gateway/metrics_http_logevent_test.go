package gateway

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"
	"testing"
	"time"
)

func legacyGatewayOperationJSON(operation, traceID, tool string, v WireVerdict, opErr error, dur time.Duration) []byte {
	verdict := v.Kind
	if opErr != nil && verdict == "" {
		verdict = "ERROR"
	}
	ev := map[string]any{
		"event":       "gateway_operation",
		"operation":   operation,
		"tool":        tool,
		"trace_id":    strings.TrimSpace(traceID),
		"verdict":     verdict,
		"duration_ms": float64(dur.Microseconds()) / 1000.0,
	}
	if v.Reason != "" {
		ev["reason"] = v.Reason
	}
	if v.By != "" {
		ev["by"] = v.By
	}
	if v.Disposition != "" {
		ev["disposition"] = v.Disposition
	}
	if opErr != nil {
		ev["error"] = opErr.Error()
	}
	b, err := json.Marshal(ev)
	if err != nil {
		panic(err)
	}
	return b
}

func TestGatewayOperationLogIsByteIdenticalToLegacyMapForm(t *testing.T) {
	cases := []struct {
		name      string
		operation string
		traceID   string
		tool      string
		v         WireVerdict
		err       error
		dur       time.Duration
	}{
		{
			name:      "allow_minimal_only_always_present_keys",
			operation: "adjudicate",
			traceID:   "trace-1",
			tool:      "read_kb",
			v:         WireVerdict{Kind: "ALLOW"},
			dur:       5 * time.Microsecond,
		},
		{
			name:      "deny_all_optional_keys_present",
			operation: "syscall",
			traceID:   "  trace-2  ", // must be TrimSpace'd, as the map form did
			tool:      "Bash",
			v:         WireVerdict{Kind: "DENY", Reason: "POLICY_BLOCK", By: "monitor", Disposition: "TERMINAL"},
			dur:       1234 * time.Microsecond,
		},
		{
			name:      "error_supplies_verdict_when_kind_empty",
			operation: "adjudicate",
			traceID:   "trace-3",
			tool:      "x",
			v:         WireVerdict{},
			err:       errors.New("boom"),
			dur:       0, // duration_ms is always emitted, including the 0 value
		},
		{
			name:      "error_alongside_explicit_verdict",
			operation: "admit",
			traceID:   "trace-4",
			tool:      "y",
			v:         WireVerdict{Kind: "DENY", Reason: "r"},
			err:       errors.New("upstream 500"),
			dur:       999 * time.Microsecond,
		},
		{
			name:      "empty_tool_and_trace_still_emit_their_keys",
			operation: "adjudicate",
			traceID:   "   ",
			tool:      "",
			v:         WireVerdict{Kind: "ALLOW"},
			dur:       time.Microsecond,
		},
		{
			name:      "html_escaping_and_quotes_preserved",
			operation: "adjudicate",
			traceID:   "trace-5",
			tool:      `<script>&"quoted"`,
			v:         WireVerdict{Kind: "DENY", Reason: `a<b&c>d`, By: `he said "hi"`},
			dur:       42 * time.Microsecond,
		},
		{
			name:      "sub_millisecond_float_formatting",
			operation: "adjudicate",
			traceID:   "trace-6",
			tool:      "t",
			v:         WireVerdict{Kind: "ALLOW"},
			dur:       1 * time.Nanosecond, // Microseconds() truncates to 0 => "0"
		},
		{
			name:      "multi_second_float_formatting",
			operation: "syscall",
			traceID:   "trace-7",
			tool:      "t",
			v:         WireVerdict{Kind: "ALLOW"},
			dur:       90*time.Second + 500*time.Microsecond,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var got string
			srv := &Server{logf: func(format string, args ...any) {
				got = strings.TrimSpace(fmt.Sprintf(format, args...))
			}}
			srv.logGatewayOperation(tc.operation, tc.traceID, tc.tool, tc.v, tc.err, tc.dur)

			want := string(legacyGatewayOperationJSON(tc.operation, tc.traceID, tc.tool, tc.v, tc.err, tc.dur))
			if got != want {
				t.Fatalf("gateway_operation log line drifted from the pre-#4969 map form:\n got: %s\nwant: %s", got, want)
			}
			var back map[string]any
			if err := json.Unmarshal([]byte(got), &back); err != nil {
				t.Fatalf("emitted log line is not valid JSON: %v (%s)", err, got)
			}
			if back["event"] != "gateway_operation" {
				t.Fatalf("event = %v, want gateway_operation", back["event"])
			}
		})
	}
}

type countingError struct{ n int }

func (e *countingError) Error() string { e.n++; return "boom" }

func TestGatewayOperationLogSkippedWithoutSink(t *testing.T) {
	probe := &countingError{}
	lines := 0
	sunk := &Server{logf: func(format string, args ...any) { lines++; _ = fmt.Sprintf(format, args...) }}
	sunk.logGatewayOperation("adjudicate", "t", "x", WireVerdict{Kind: "ALLOW"}, probe, time.Microsecond)
	if lines != 1 {
		t.Fatalf("with a sink: %d log lines, want 1", lines)
	}
	if probe.n == 0 {
		t.Fatal("with a sink: Error() was never called, so the probe witnesses nothing and the skip assertions below are vacuous")
	}

	for _, tc := range []struct {
		name string
		srv  *Server
	}{
		{"nil_receiver", nil},
		{"server_without_logf", &Server{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := &countingError{}
			tc.srv.logGatewayOperation("adjudicate", "  t  ", "x",
				WireVerdict{Kind: "DENY", Reason: "POLICY_BLOCK", By: "monitor", Disposition: "TERMINAL"},
				p, time.Microsecond)
			if p.n != 0 {
				t.Fatalf("Error() called %d times with no sink: the event was BUILT and then discarded, not skipped", p.n)
			}
		})
	}
}

func (s *Server) legacyGatewayOperationLog(operation, traceID, tool string, v WireVerdict, opErr error, dur time.Duration) {
	if s == nil {
		return
	}
	if operation == "adjudicate" && s.orgAudit != nil {
		verdict := v.Kind
		if opErr != nil {
			verdict = "ERROR"
		}
		s.orgAudit.Emit(tool, verdict, v.Reason, map[string]int64{})
	}
	if s.logf == nil {
		return
	}
	verdict := v.Kind
	if opErr != nil && verdict == "" {
		verdict = "ERROR"
	}
	ev := map[string]any{
		"event":       "gateway_operation",
		"operation":   operation,
		"tool":        tool,
		"trace_id":    strings.TrimSpace(traceID),
		"verdict":     verdict,
		"duration_ms": float64(dur.Microseconds()) / 1000.0,
	}
	if v.Reason != "" {
		ev["reason"] = v.Reason
	}
	if v.By != "" {
		ev["by"] = v.By
	}
	if v.Disposition != "" {
		ev["disposition"] = v.Disposition
	}
	if opErr != nil {
		ev["error"] = opErr.Error()
	}
	b, err := json.Marshal(ev)
	if err != nil {
		return
	}
	s.logf("%s", b)
}

// fak-test:runtime fast est=100ms lane=default
func TestGatewayOperationLogEncodingEdges(t *testing.T) {
	for _, tc := range []struct {
		name     string
		err      error
		duration time.Duration
	}{
		{"empty_error", errors.New(""), 0},
		{"negative_fraction", nil, -1234 * time.Microsecond},
		{"negative_sub_microsecond", nil, -time.Nanosecond},
		{"zero", nil, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			probe := &countingError{}
			var logged []byte
			srv := &Server{logf: func(format string, args ...any) {
				calls++
				if format != "%s" || len(args) != 1 {
					t.Fatalf("sink call %q %#v", format, args)
				}
				b, ok := args[0].([]byte)
				if !ok {
					t.Fatalf("sink payload %T", args[0])
				}
				logged = append([]byte(nil), b...)
			}}
			verdict := WireVerdict{Reason: "<&\"\xff", By: "", Disposition: ""}
			srv.logGatewayOperation("", " \t", "<&\"\xff", verdict, tc.err, tc.duration)
			want := legacyGatewayOperationJSON("", " \t", "<&\"\xff", verdict, tc.err, tc.duration)
			if calls != 1 || string(logged) != string(want) {
				t.Fatalf("calls=%d got=%s want=%s", calls, logged, want)
			}
			srv.logGatewayOperation("syscall", "t", "x", WireVerdict{Kind: "ALLOW"}, probe, tc.duration)
			if probe.n != 1 {
				t.Fatalf("Error called %d times, want one", probe.n)
			}
		})
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestGatewayOperationLogEncodingAllocations(t *testing.T) {
	srv := &Server{logf: func(string, ...any) {}}
	v := WireVerdict{Kind: "ALLOW", By: "test"}
	legacy := testing.AllocsPerRun(100, func() {
		srv.legacyGatewayOperationLog("syscall", "serve-bench", "get_doc", v, nil, 25*time.Microsecond)
	})
	candidate := testing.AllocsPerRun(100, func() { srv.logGatewayOperation("syscall", "serve-bench", "get_doc", v, nil, 25*time.Microsecond) })
	t.Logf("actual logging method with nonnil discard sink: legacy=%g candidate=%g allocations/op", legacy, candidate)
	if candidate >= legacy {
		t.Fatalf("candidate allocations=%g must be less than exact legacy=%g", candidate, legacy)
	}
}

// fak-test:runtime medium est=10s lane=optin
func TestGatewayOperationLogEncodingTiming(t *testing.T) {
	if os.Getenv("FAK_GATEWAY_LOG_TIMING") != "1" {
		t.Skip("set FAK_GATEWAY_LOG_TIMING=1 for paired method timing")
	}
	srv := &Server{logf: func(string, ...any) {}}
	v := WireVerdict{Kind: "ALLOW", By: "test"}
	run := func(legacy bool) testing.BenchmarkResult {
		return testing.Benchmark(func(b *testing.B) {
			b.ReportAllocs()
			if legacy {
				for i := 0; i < b.N; i++ {
					srv.legacyGatewayOperationLog("syscall", "serve-bench", "get_doc", v, nil, 25*time.Microsecond)
				}
			} else {
				for i := 0; i < b.N; i++ {
					srv.logGatewayOperation("syscall", "serve-bench", "get_doc", v, nil, 25*time.Microsecond)
				}
			}
		})
	}
	for pair := 0; pair < 8; pair++ {
		for arm := 0; arm < 2; arm++ {
			legacy := (pair+arm)%2 == 0
			result := run(legacy)
			t.Logf("pair=%d arm=%d legacy=%t N=%d ns/op=%d B/op=%d allocs/op=%d", pair, arm, legacy, result.N, result.NsPerOp(), result.AllocedBytesPerOp(), result.AllocsPerOp())
		}
	}
}
