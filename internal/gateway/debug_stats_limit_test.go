package gateway

import (
	"context"
	"fmt"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/resume"
)

func capInterruptedErr() error {
	return fmt.Errorf("planner: %w", &agent.RetryInterruptedError{
		Cause: &agent.UpstreamStatusError{
			Status:      http.StatusTooManyRequests,
			LimitReason: resume.LimitUsage,
		},
		Err:           context.Canceled,
		AnnouncedWait: time.Hour + 10*time.Minute + 36*time.Second,
	})
}

func TestRenderTurnDebugError_ClientCancelDuringCapWait_TellsTheTruth(t *testing.T) {
	s := newResetShadowServer()
	var sb strings.Builder
	s.debugStatsf = func(format string, args ...any) {
		fmt.Fprintf(&sb, format, args...)
		sb.WriteByte('\n')
	}
	s.renderTurnDebugError("t1", "anthropic_messages", capInterruptedErr(), 300*time.Second)
	out := sb.String()
	for _, want := range []string{
		"FAILED",
		"reason=rate_limited", // NOT reason=error: the classification survives the cancel
		"kind=usage_limit",    // the closed vocabulary token `fak resume scan` also speaks
		"after=300s",
		"announced_wait=1h10m36s",
		"client_gone=true",
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("FAILED line missing %q:\n%s", want, out)
		}
	}
	if strings.Contains(out, "reason=error") {
		t.Fatalf("classified cap cancel collapsed into reason=error:\n%s", out)
	}
}

func TestObserveUpstreamError_ClientCancelDuringCapWait_CountsRateLimited(t *testing.T) {
	if kind := upstreamErrorKind(capInterruptedErr()); kind != "rate_limited" {
		t.Fatalf("upstreamErrorKind = %q, want rate_limited", kind)
	}
	m := newGatewayMetrics(time.Now())
	m.observeUpstreamError(capInterruptedErr())
	m.upstreamErrMu.Lock()
	got := m.upstreamErrors["rate_limited"]
	m.upstreamErrMu.Unlock()
	if got != 1 {
		t.Fatalf("upstreamErrors[rate_limited] = %d, want 1", got)
	}
}

func TestRenderTurnDebugError_UnclassifiedFailure_Unchanged(t *testing.T) {
	s := newResetShadowServer()
	var sb strings.Builder
	s.debugStatsf = func(format string, args ...any) { fmt.Fprintf(&sb, format, args...) }
	s.renderTurnDebugError("t1", "anthropic_messages", context.Canceled, 5*time.Second)
	out := sb.String()
	if !strings.Contains(out, "reason=error") {
		t.Fatalf("bare cancel must still read reason=error: %q", out)
	}
	for _, banned := range []string{"kind=", "announced_wait=", "client_gone="} {
		if strings.Contains(out, banned) {
			t.Fatalf("unclassified failure grew a %q field: %q", banned, out)
		}
	}
}
