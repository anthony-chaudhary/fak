package gateway

import (
	"strings"
	"testing"
)

func TestLogvaultMetricsProvider(t *testing.T) {
	srv := newTestServer(t)

	if got := srv.renderMetrics(); strings.Contains(got, "fak_logvault_") {
		t.Fatalf("no provider should render no fak_logvault_* family, got:\n%s", got)
	}

	srv.SetLogvaultMetricsProvider(func() string {
		return "# HELP fak_logvault_verify_mismatches WITNESSED test\n# TYPE fak_logvault_verify_mismatches gauge\nfak_logvault_verify_mismatches 3\n"
	})
	got := srv.renderMetrics()
	if !strings.Contains(got, "fak_logvault_verify_mismatches 3") {
		t.Fatalf("provider text missing from scrape:\n%s", got)
	}

	srv.SetLogvaultMetricsProvider(func() string { return "" })
	if got := srv.renderMetrics(); strings.Contains(got, "fak_logvault_") {
		t.Fatalf("empty provider should add no family, got:\n%s", got)
	}

	srv.SetLogvaultMetricsProvider(nil)
	if got := srv.renderMetrics(); strings.Contains(got, "fak_logvault_") {
		t.Fatalf("nil provider should detach the family, got:\n%s", got)
	}
}
