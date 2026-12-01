package agent

import (
	"context"
	"errors"
	"io"
	"net"
	"net/http"
	"sync/atomic"
	"syscall"
	"testing"
	"time"
)

// A pre-header close that arrives after a long silent wait is a live proxy dropping an idle
// connection during prefill, not a dead upstream: it earns one backoff retry (not an
// immediate resend) and then fails as UpstreamIdleResetError, never UpstreamUnreachableError.
func TestClassifyDoErrorLateCloseIsIdleResetNotUnreachable(t *testing.T) {
	cases := map[string]error{
		"eof":   io.EOF,
		"reset": &net.OpError{Op: "read", Err: syscall.ECONNRESET},
	}
	for name, cause := range cases {
		t.Run(name, func(t *testing.T) {
			var rs retryState
			rs.attemptStart = time.Now().Add(-2 * idleResetMinSilence)
			if err := classifyDoError(cause, &rs); err != nil {
				t.Fatalf("first late close = %v, want nil (one backoff retry)", err)
			}
			if rs.immediateRetry {
				t.Fatal("late close set immediateRetry; it must wait the normal backoff")
			}
			rs.attemptStart = time.Now().Add(-2 * idleResetMinSilence)
			err := classifyDoError(cause, &rs)
			var ir *UpstreamIdleResetError
			if !errors.As(err, &ir) {
				t.Fatalf("second late close = %v, want UpstreamIdleResetError", err)
			}
			var ue *UpstreamUnreachableError
			if errors.As(err, &ue) {
				t.Fatalf("late close classified as unreachable: %v", err)
			}
		})
	}
}

// startPreHeaderCloser accepts every connection, reads the request, waits delay, and closes
// without writing a byte. delay 0 is a dead tunnel far end; a long delay is a proxy idle cut.
func startPreHeaderCloser(t *testing.T, delay time.Duration) (string, *atomic.Int32) {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { ln.Close() })
	var accepted atomic.Int32
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			accepted.Add(1)
			go func(c net.Conn) {
				if delay == 0 {
					c.Close()
					return
				}
				_ = c.SetReadDeadline(time.Now().Add(delay))
				_, _ = io.Copy(io.Discard, c)
				c.Close()
			}(c)
		}
	}()
	return ln.Addr().String(), &accepted
}

func TestHTTPPlannerPreHeaderCloseImmediateVsDelayed(t *testing.T) {
	old := idleResetMinSilence
	idleResetMinSilence = time.Second
	t.Cleanup(func() { idleResetMinSilence = old })

	complete := func(t *testing.T, addr string) (error, time.Duration) {
		t.Helper()
		p := &HTTPPlanner{Provider: ProviderOpenAI, BaseURL: "http://" + addr + "/v1", ModelID: "m", MaxTokens: 8, Client: &http.Client{}}
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		start := time.Now()
		_, err := p.Complete(ctx, []Message{{Role: "user", Content: "hi"}}, nil)
		return err, time.Since(start)
	}

	t.Run("immediate close stays unreachable and fast", func(t *testing.T) {
		addr, accepted := startPreHeaderCloser(t, 0)
		err, elapsed := complete(t, addr)
		var ue *UpstreamUnreachableError
		if !errors.As(err, &ue) {
			t.Fatalf("immediate close = %v, want UpstreamUnreachableError", err)
		}
		if elapsed > 2*time.Second {
			t.Fatalf("immediate close took %s, want fail-fast under 2s", elapsed)
		}
		if n := accepted.Load(); n != 2 {
			t.Fatalf("accepted %d connections, want 2 (one immediate resend)", n)
		}
	})

	t.Run("delayed close is idle reset after one retry", func(t *testing.T) {
		addr, accepted := startPreHeaderCloser(t, 2500*time.Millisecond)
		err, _ := complete(t, addr)
		var ir *UpstreamIdleResetError
		if !errors.As(err, &ir) {
			t.Fatalf("delayed close = %v, want UpstreamIdleResetError", err)
		}
		var ue *UpstreamUnreachableError
		if errors.As(err, &ue) {
			t.Fatalf("delayed close classified as unreachable: %v", err)
		}
		if ir.Silence < idleResetMinSilence {
			t.Fatalf("Silence = %s, want >= %s", ir.Silence, idleResetMinSilence)
		}
		if n := accepted.Load(); n != 2 {
			t.Fatalf("accepted %d connections, want 2 (one backoff retry)", n)
		}
	})
}

// After an idle reset proved the upstream reachable, a later immediate close must not
// flip the verdict to "unreachable" (which tells the operator to check --base-url).
func TestClassifyDoErrorIdleResetThenImmediateCloseKeepsIdleClass(t *testing.T) {
	var rs retryState
	rs.attemptStart = time.Now().Add(-2 * idleResetMinSilence)
	if err := classifyDoError(io.EOF, &rs); err != nil {
		t.Fatalf("late close = %v, want nil", err)
	}
	for i := 0; i < 2; i++ {
		rs.attemptStart = time.Now()
		err := classifyDoError(io.EOF, &rs)
		if i == 0 {
			if err != nil {
				t.Fatalf("first immediate close = %v, want nil", err)
			}
			continue
		}
		var ir *UpstreamIdleResetError
		if !errors.As(err, &ir) {
			t.Fatalf("second immediate close after idle reset = %v, want UpstreamIdleResetError", err)
		}
	}
}

// An idle reset on the last allowed attempt still surfaces its class through exhausted().
func TestIdleResetOnFinalAttemptKeepsClass(t *testing.T) {
	var rs retryState
	rs.attemptStart = time.Now().Add(-2 * idleResetMinSilence)
	if err := classifyDoError(io.EOF, &rs); err != nil {
		t.Fatalf("late close = %v, want nil", err)
	}
	var ir *UpstreamIdleResetError
	if err := rs.exhausted("planner"); !errors.As(err, &ir) {
		t.Fatalf("exhausted = %v, want UpstreamIdleResetError", err)
	}
}
