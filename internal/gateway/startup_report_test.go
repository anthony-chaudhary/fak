package gateway

import (
	"testing"
	"time"
)

func TestStartupReportRoundTripsThroughDebugVars(t *testing.T) {
	srv := newTestServer(t)
	if got := srv.debugVars(time.Now()).StartupReport; got != "" {
		t.Fatalf("startup_report before SetStartupReport = %q, want empty (omitted)", got)
	}

	const report = "fak guard 9.9.9 — kernel-adjudicated: claude\n  floor      : built-in guard floor\n"
	srv.SetStartupReport(report)
	if got := srv.debugVars(time.Now()).StartupReport; got != report {
		t.Fatalf("startup_report = %q, want the recorded report verbatim", got)
	}

	srv.SetStartupReport("")
	if got := srv.debugVars(time.Now()).StartupReport; got != "" {
		t.Fatalf("startup_report after clear = %q, want empty", got)
	}
}

func TestStartupReportSafeOnNilServer(t *testing.T) {
	var srv *Server
	srv.SetStartupReport("x")
	if got := srv.startupReportText(); got != "" {
		t.Fatalf("nil Server startupReportText = %q, want empty", got)
	}
}
