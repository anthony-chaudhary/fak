package agent

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"
)

// TestRetryableStatus_TemplateRefusalFailsFast pins the carve-out that stops a strict
// chat-template refusal ("System message must be at the beginning", a bare HTTP 500) from
// riding the transient retry budget. retryableStatus(500) stays true by design; the carve-out
// is the chatTemplateRejected check that handleRejectedResponse makes before any backoff. The
// server must see exactly one request: a second send is the futile resend this gate prevents.
//
// fak-test:runtime fast est=10ms lane=default
func TestRetryableStatus_TemplateRefusalFailsFast(t *testing.T) {
	if !retryableStatus(http.StatusInternalServerError) {
		t.Fatalf("retryableStatus(500) = false; the status gate must stay unchanged")
	}
	var hits int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&hits, 1)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = io.WriteString(w, llamacppTemplate500)
	}))
	t.Cleanup(srv.Close)

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	_, err := NewHTTPPlanner(srv.URL, "m", "").Complete(ctx, []Message{{Role: RoleUser, Content: "hi"}}, nil)

	var se *UpstreamStatusError
	if !errors.As(err, &se) {
		t.Fatalf("err = %v, want *UpstreamStatusError", err)
	}
	if got := atomic.LoadInt32(&hits); got != 1 {
		t.Fatalf("template refusal sent %d times, want exactly 1 (fail fast, no retry)", got)
	}
	if got := classifyUpstream(se.Status, []byte(se.Body), nil); got != RemedyTerminal {
		t.Fatalf("surfaced remedy = %v, want %v", got, RemedyTerminal)
	}
}
