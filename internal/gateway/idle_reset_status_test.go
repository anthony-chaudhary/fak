package gateway

import (
	"errors"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/perfledger"
)

// A reset after a silent wait must not reach the client as "check --base-url" or count as
// "unreachable": the upstream was reachable, and the likely cause is a proxy idle timeout.
func TestIdleResetHasItsOwnStatusKindAndClass(t *testing.T) {
	err := &agent.UpstreamIdleResetError{Err: errors.New("read: connection reset by peer"), Silence: 90 * time.Second}

	status, code, msg := upstreamErrorStatus(err)
	if status != http.StatusBadGateway || code != "upstream_idle_reset" {
		t.Fatalf("upstreamErrorStatus = %d %q, want 502 upstream_idle_reset", status, code)
	}
	if strings.Contains(msg, "--base-url") || !strings.Contains(msg, "idle") {
		t.Fatalf("message misdirects the operator: %q", msg)
	}
	if kind := upstreamErrorKind(err); kind != "idle_reset" {
		t.Fatalf("upstreamErrorKind = %q, want idle_reset", kind)
	}
	if reason := debugErrorReason(err); reason != "idle_reset" {
		t.Fatalf("debugErrorReason = %q, want idle_reset", reason)
	}
	if class := perfErrorClass(nil, err); class != perfledger.ErrorUpstreamIdleReset {
		t.Fatalf("perfErrorClass = %q, want %q", class, perfledger.ErrorUpstreamIdleReset)
	}
	if !isFailoverEligibleError(err) {
		t.Fatal("idle reset must stay failover-eligible")
	}
}
