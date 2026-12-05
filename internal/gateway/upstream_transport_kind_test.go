package gateway

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"syscall"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

type timeoutNetErr struct{}

func (timeoutNetErr) Error() string   { return "i/o timeout" }
func (timeoutNetErr) Timeout() bool   { return true }
func (timeoutNetErr) Temporary() bool { return true }

func TestTransientTransportError_ClassifiesOnlyTheTransientFamily(t *testing.T) {
	cases := []struct {
		name string
		err  error
		want bool
	}{
		{"nil", nil, false},
		{"reset", &net.OpError{Op: "read", Err: syscall.ECONNRESET}, true},
		{"broken_pipe", &net.OpError{Op: "write", Err: syscall.EPIPE}, true},
		{"unexpected_eof", io.ErrUnexpectedEOF, true},
		{"io_timeout", timeoutNetErr{}, true},
		{"non_dial_op_error", &net.OpError{Op: "read", Err: errors.New("connection aborted")}, true},
		{"wrapped_like_exhausted", fmt.Errorf("planner: streaming failed after retries: %w", &net.OpError{Op: "read", Err: syscall.ECONNRESET}), true},
		{"context_canceled", context.Canceled, false},
		{"wrapped_context_canceled", fmt.Errorf("boom: %w", context.Canceled), false},
		{"deterministic_dial", &net.OpError{Op: "dial", Err: errors.New("connection refused")}, false},
		{"handler_timeout_is_not_a_net_error", http.ErrHandlerTimeout, false},
		{"plain_error", errors.New("nope"), false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := transientTransportError(c.err); got != c.want {
				t.Fatalf("transientTransportError(%q) = %v, want %v", c.name, got, c.want)
			}
		})
	}
}

func TestUpstreamErrorKind_TransportBucket(t *testing.T) {
	wireErr := fmt.Errorf("planner: streaming failed after retries: %w", &net.OpError{Op: "read", Err: syscall.ECONNRESET})
	if got := upstreamErrorKind(wireErr); got != "transport" {
		t.Fatalf("upstreamErrorKind(wire) = %q, want transport", got)
	}
	if got := upstreamErrorKind(&agent.UpstreamUnreachableError{Err: errors.New("dial")}); got != "unreachable" {
		t.Fatalf("a deterministic dial failure = %q, want unreachable", got)
	}
	if got := upstreamErrorKind(&agent.UpstreamStatusError{Status: 429}); got != "rate_limited" {
		t.Fatalf("a 429 = %q, want rate_limited (status must outrank the transport check)", got)
	}
}

func TestTransientWireErrorSnapshot_CountsOnlyTransportKind(t *testing.T) {
	s := &Server{metrics: newGatewayMetrics(time.Now())}
	if got := s.TransientWireErrorSnapshot(); got != 0 {
		t.Fatalf("fresh snapshot = %d, want 0", got)
	}
	s.metrics.observeUpstreamError(fmt.Errorf("planner: streaming failed after retries: %w", &net.OpError{Op: "read", Err: syscall.ECONNRESET}))
	s.metrics.observeUpstreamError(&agent.UpstreamUnreachableError{Err: errors.New("dial")})
	s.metrics.observeUpstreamError(http.ErrHandlerTimeout)

	if got := s.TransientWireErrorSnapshot(); got != 1 {
		t.Fatalf("snapshot after one transient wire error = %d, want 1 (unreachable/other must not count)", got)
	}
	if got := (*Server)(nil).TransientWireErrorSnapshot(); got != 0 {
		t.Fatalf("nil-server snapshot = %d, want 0", got)
	}
}
