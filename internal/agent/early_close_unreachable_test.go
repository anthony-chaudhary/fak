package agent

import (
	"errors"
	"io"
	"net"
	"syscall"
	"testing"
)

// A tunnel whose far end has no server accepts the TCP connection and then closes it
// before any response header. Client.Do sees EOF or a reset, not a dial error. That is
// a dead upstream, so the first such close earns one immediate resend and the second
// fails fast as UpstreamUnreachableError, with no backoff window in between.
func TestClassifyDoErrorEarlyCloseRetriesOnceThenUnreachable(t *testing.T) {
	cases := map[string]error{
		"eof":        io.EOF,
		"unexpected": io.ErrUnexpectedEOF,
		"reset":      &net.OpError{Op: "read", Err: syscall.ECONNRESET},
	}
	for name, cause := range cases {
		t.Run(name, func(t *testing.T) {
			var rs retryState
			if err := classifyDoError(cause, &rs); err != nil {
				t.Fatalf("first pre-header close = %v, want nil (one immediate retry)", err)
			}
			err := classifyDoError(cause, &rs)
			var ue *UpstreamUnreachableError
			if !errors.As(err, &ue) {
				t.Fatalf("second pre-header close = %v, want UpstreamUnreachableError", err)
			}
		})
	}
}
