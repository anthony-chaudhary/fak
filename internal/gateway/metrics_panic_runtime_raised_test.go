package gateway

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
)

func nilMapWriteHandler(w http.ResponseWriter, r *http.Request) {
	var m map[string]int
	m["boom"] = 1 // assignment to entry in nil map: runtime-raised, recoverable
}

func nilPointerDerefHandler(w http.ResponseWriter, r *http.Request) {
	var p *int
	if *p == 0 { // nil pointer dereference: dispatched via runtime.sigpanic
		w.WriteHeader(http.StatusTeapot)
	}
}

func TestWithMetricsPinsRuntimeRaisedHandlerPanic(t *testing.T) {
	cases := []struct {
		name      string
		handler   http.HandlerFunc
		wantFn    string
		wantPanic string
	}{
		{"nil_map_write", nilMapWriteHandler, "nilMapWriteHandler", "nil map"},
		{"nil_pointer_deref", nilPointerDerefHandler, "nilPointerDerefHandler", "nil pointer dereference"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			var mu sync.Mutex
			var lines []string
			s := &Server{
				metrics: newGatewayMetrics(time.Now()),
				logf: func(f string, a ...any) {
					mu.Lock()
					defer mu.Unlock()
					lines = append(lines, fmt.Sprintf(f, a...))
				},
			}
			h := s.withMetrics(c.handler)

			rr := httptest.NewRecorder()
			h.ServeHTTP(rr, httptest.NewRequest(http.MethodPost, "/v1/fak/syscall", nil))

			if rr.Code != http.StatusInternalServerError {
				t.Fatalf("status = %d, want 500 (a runtime-raised handler panic must be contained, not crash)", rr.Code)
			}
			ev := findLogEvent(t, lines, "gateway_recovered_panic")
			if pv, _ := ev["panic"].(string); !strings.Contains(pv, c.wantPanic) {
				t.Fatalf("panic value = %q, want it to contain %q (the runtime fault text)", pv, c.wantPanic)
			}
			origin, ok := ev["origin"].(string)
			if !ok || origin == "" {
				t.Fatalf("recovered-panic event carries no origin frame; #2775 needs the faulting handler pinned even for the sigpanic/panicmem path: %+v", ev)
			}
			if !strings.Contains(origin, c.wantFn) {
				t.Fatalf("origin = %q, want it to name the faulting handler %q (the runtime-raised pin regressed)", origin, c.wantFn)
			}
			if strings.ContainsAny(origin, "\n\r") {
				t.Fatalf("origin leaked a multi-line dump: %q", origin)
			}
		})
	}
}

func TestWithMetricsRuntimeRaisedPanicRaceClean(t *testing.T) {
	s := &Server{metrics: newGatewayMetrics(time.Now()), logf: func(string, ...any) {}}
	h := s.withMetrics(http.HandlerFunc(nilMapWriteHandler))

	const n = 64
	var wg sync.WaitGroup
	codes := make([]int, n)
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			rr := httptest.NewRecorder()
			h.ServeHTTP(rr, httptest.NewRequest(http.MethodPost, "/v1/completions", nil))
			codes[i] = rr.Code // distinct index per goroutine: no shared-slot write
		}(i)
	}
	wg.Wait()
	for i, code := range codes {
		if code != http.StatusInternalServerError {
			t.Fatalf("request %d status = %d, want 500 under concurrent panic load", i, code)
		}
	}
}
