package gateway

import (
	"net/http"
	"net/http/httptest"
	"testing"
)

func serveStatus(t *testing.T, h func(http.ResponseWriter, *http.Request), path string) int {
	t.Helper()
	rec := httptest.NewRecorder()
	h(rec, httptest.NewRequest(http.MethodGet, path, nil))
	return rec.Code
}

func TestHealthzNotReadyIs503DuringWarmup(t *testing.T) {
	srv := newTestServer(t)
	srv.ArmWarmupGate()

	rec := httptest.NewRecorder()
	srv.handleHealth(rec, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("warmup-pending /healthz status = %d, want 503", rec.Code)
	}
	if got := rec.Header().Get("Retry-After"); got != "1" {
		t.Fatalf("warmup-pending /healthz Retry-After = %q, want 1", got)
	}

	rrec := httptest.NewRecorder()
	srv.handleReady(rrec, httptest.NewRequest(http.MethodGet, "/readyz", nil))
	if rrec.Code != http.StatusServiceUnavailable {
		t.Fatalf("warmup-pending /readyz status = %d, want 503", rrec.Code)
	}
	if got := rrec.Header().Get("Retry-After"); got != "1" {
		t.Fatalf("warmup-pending /readyz Retry-After = %q, want 1", got)
	}

	srv.MarkReady()
	srv.MarkWarmupComplete(1234)
	if code := serveStatus(t, srv.handleHealth, "/healthz"); code != http.StatusOK {
		t.Fatalf("warm /healthz status = %d, want 200", code)
	}
	if code := serveStatus(t, srv.handleReady, "/readyz"); code != http.StatusOK {
		t.Fatalf("warm /readyz status = %d, want 200", code)
	}
}

func TestHealthOKTreatsMissingOrNonBoolAsNotReady(t *testing.T) {
	cases := []struct {
		name   string
		health map[string]any
		want   bool
	}{
		{"true", map[string]any{"ok": true}, true},
		{"false", map[string]any{"ok": false}, false},
		{"missing", map[string]any{}, false},
		{"non-bool", map[string]any{"ok": "true"}, false},
		{"nil", map[string]any{"ok": nil}, false},
	}
	for _, c := range cases {
		if got := healthOK(c.health); got != c.want {
			t.Errorf("healthOK(%v) = %v, want %v", c.health, got, c.want)
		}
	}
}
