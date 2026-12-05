package gateway

import (
	"errors"
	"fmt"
	"net"
	"net/http"
	"syscall"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func TestUpstreamErrorKindsSnapshot_CarriesStalledOffTheProcess(t *testing.T) {
	s := &Server{metrics: newGatewayMetrics(time.Now())}

	if got := s.UpstreamErrorKindsSnapshot(); got != nil {
		t.Fatalf("fresh snapshot = %v, want nil (absent must read NOT INSTRUMENTED, not zero failures)", got)
	}

	observed := []struct {
		err  error
		kind string
	}{
		{&agent.UpstreamStalledError{Idle: 90 * time.Second}, "stalled"},
		{fmt.Errorf("planner: %w", &agent.UpstreamStalledError{Idle: 90 * time.Second}), "stalled"},
		{&agent.UpstreamStatusError{Status: http.StatusTooManyRequests}, "rate_limited"},
		{&agent.UpstreamUnreachableError{Err: errors.New("dial")}, "unreachable"},
		{fmt.Errorf("planner: streaming failed after retries: %w", &net.OpError{Op: "read", Err: syscall.ECONNRESET}), "transport"},
		{http.ErrHandlerTimeout, "other"},
	}
	want := map[string]uint64{}
	for _, o := range observed {
		s.metrics.observeUpstreamError(o.err)
		want[o.kind]++
	}

	snap := s.UpstreamErrorKindsSnapshot()
	if snap["stalled"] != want["stalled"] {
		t.Fatalf("snapshot[stalled] = %d, want %d — the stall must leave the process as its OWN kind, wrapped or bare", snap["stalled"], want["stalled"])
	}
	for kind, n := range want {
		if snap[kind] != n {
			t.Fatalf("snapshot[%s] = %d, want %d — every observed kind must survive distinctly, not just the stall", kind, snap[kind], n)
		}
	}
	for kind, n := range snap {
		if _, ok := want[kind]; !ok {
			t.Fatalf("snapshot invented the kind %q = %d, which nothing in the fixture observed: snapshot = %v", kind, n, snap)
		}
	}

	snap["stalled"] = 999
	if again := s.UpstreamErrorKindsSnapshot(); again["stalled"] != 2 {
		t.Fatalf("live counter was aliased by the snapshot: stalled = %d, want 2", again["stalled"])
	}

	if got := (*Server)(nil).UpstreamErrorKindsSnapshot(); got != nil {
		t.Fatalf("nil-server snapshot = %v, want nil", got)
	}
}
