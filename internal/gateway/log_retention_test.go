package gateway

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/pkg/boundedlog"
)

// fak-test:runtime fast est=100ms lane=default
func TestGatewayIncidentSoftStallAndObserverLogsRotate(t *testing.T) {
	if gatewayLogMaxBytes != 8<<20 {
		t.Fatalf("gatewayLogMaxBytes = %d, want %d", gatewayLogMaxBytes, 8<<20)
	}
	if observerJournalMaxBytes != 8<<20 {
		t.Fatalf("observerJournalMaxBytes = %d, want %d", observerJournalMaxBytes, 8<<20)
	}

	origGatewayCap := gatewayLogMaxBytes
	origObserverCap := observerJournalMaxBytes
	gatewayLogMaxBytes = 256
	observerJournalMaxBytes = 256
	t.Cleanup(func() {
		gatewayLogMaxBytes = origGatewayCap
		observerJournalMaxBytes = origObserverCap
	})

	dir := t.TempDir()
	ic := &incidentConfig{enabled: true, dir: dir}
	for i := 0; i < 8; i++ {
		ic.writeIncident("openai_chat_completions", "streaming", "5xx", "default", "upstream_reset", 10, 50, 128, 4, 20)
	}
	incidentsPath := filepath.Join(dir, "incidents.jsonl")
	if _, err := os.Stat(boundedlog.RotatedPath(incidentsPath)); err != nil {
		t.Fatalf("expected rotated incidents.jsonl.1: %v", err)
	}

	t.Setenv("FAK_STREAM_INCIDENT_DIR", dir)
	srv := &Server{}
	for i := 0; i < 8; i++ {
		srv.writeSoftProgressStall(agent.SoftProgressStall{
			ElapsedSinceProgress: 3 * time.Second,
			Window:               time.Second,
			RetryAttempt:         i,
		})
	}
	stallsPath := filepath.Join(dir, "soft-stalls.jsonl")
	if _, err := os.Stat(boundedlog.RotatedPath(stallsPath)); err != nil {
		t.Fatalf("expected rotated soft-stalls.jsonl.1: %v", err)
	}

	obsPath := filepath.Join(dir, "observer.jsonl")
	st := newObserverStratum(obsPath, nil)
	for i := 0; i < 8; i++ {
		st.journal(observerHealthRow{
			Event:      "HOOK_UNHEALTHY",
			ObserverID: "obs-1",
			TraceID:    "trace-1",
			Reason:     "OBSERVE_ERROR",
			Failures:   5,
			WindowSecs: 60,
			Detail:     "boom",
			TS:         time.Unix(int64(1700000000+i), 0).UTC().Format(time.RFC3339Nano),
		})
	}
	if _, err := os.Stat(boundedlog.RotatedPath(obsPath)); err != nil {
		t.Fatalf("expected rotated observer.jsonl.1: %v", err)
	}
}
