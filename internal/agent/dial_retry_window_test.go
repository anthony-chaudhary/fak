package agent

import (
	"context"
	"errors"
	"net"
	"net/http"
	"sync/atomic"
	"syscall"
	"testing"
	"time"
)

// refusingTransport fails every dial as a connection refusal and counts the attempts.
// It stands in for a backend that is down: the listener is gone, so the OS refuses.
type refusingTransport struct{ dials atomic.Int32 }

func (rt *refusingTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	rt.dials.Add(1)
	return nil, &net.OpError{Op: "dial", Net: "tcp", Err: syscall.ECONNREFUSED}
}

// TestRefusedDialGetsBoundedRedialWindowThenUnreachable pins the dial-failure budget: a
// refused upstream is re-dialed within dialRetryWindow (so a restarting backend can come
// back), then fails with UpstreamUnreachableError inside that bound. It must neither fail
// on the first refusal (no re-dial) nor sit in the multi-minute transient backoff.
func TestRefusedDialGetsBoundedRedialWindowThenUnreachable(t *testing.T) {
	rt := &refusingTransport{}
	p := NewHTTPPlanner("http://127.0.0.1:1/v1", "m", "k")
	p.Client = &http.Client{Transport: rt}

	start := time.Now()
	_, err := p.Complete(context.Background(), []Message{{Role: RoleUser, Content: "hi"}}, nil)
	elapsed := time.Since(start)

	var ue *UpstreamUnreachableError
	if !errors.As(err, &ue) {
		t.Fatalf("err = %v, want *UpstreamUnreachableError", err)
	}
	if got := rt.dials.Load(); got < 2 {
		t.Fatalf("dials = %d, want >= 2 (a refused dial must be re-dialed inside the window)", got)
	}
	if elapsed >= 10*time.Second {
		t.Fatalf("refused upstream took %s, want < 10s (bounded window %s)", elapsed, dialRetryWindow)
	}
}
