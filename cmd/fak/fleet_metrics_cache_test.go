package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/guardsessions"
	"github.com/anthony-chaudhary/fak/internal/sessionjournal"
	"github.com/anthony-chaudhary/fak/internal/sessionregistry"
)

func TestFleetMetricsCacheSkipsUnchangedFilesAndTailsJournal(t *testing.T) {
	dir := t.TempDir()
	journalPath := filepath.Join(dir, "events.jsonl")
	usagePath := filepath.Join(dir, "gateway-usage.jsonl")
	cliUsagePath := filepath.Join(dir, "usage.jsonl")
	guardDir := filepath.Join(dir, "guard")

	t.Setenv("FAK_SESSION_REGISTRY", "")
	t.Setenv(sessionjournal.EnvPath, journalPath)
	t.Setenv("FAK_USAGE_LOG_PATH", cliUsagePath)

	now := time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC)
	writeJournalReg := func(id string) {
		t.Helper()
		ev := sessionjournal.Event{
			Schema: sessionjournal.Schema,
			Kind:   sessionjournal.KindOpen,
			ID:     id,
			PID:    1000,
			TS:     now.Format(time.RFC3339Nano),
			Registration: &sessionjournal.RegistrationCarry{
				RegistrationID:     id,
				RootRegistrationID: id,
				AttemptID:          id,
				LaunchKind:         "headless",
				Runtime:            "claude",
				State:              string(sessionregistry.StateActive),
				CreatedAt:          now.Format(time.RFC3339Nano),
			},
		}
		b, err := json.Marshal(ev)
		if err != nil {
			t.Fatalf("marshal event: %v", err)
		}
		f, err := os.OpenFile(journalPath, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
		if err != nil {
			t.Fatalf("open journal: %v", err)
		}
		defer f.Close()
		if _, err := f.Write(append(b, '\n')); err != nil {
			t.Fatalf("write journal: %v", err)
		}
	}

	writeJournalReg("run-1")
	if err := os.WriteFile(usagePath, []byte{}, 0o644); err != nil {
		t.Fatalf("write usage ledger: %v", err)
	}
	if err := os.WriteFile(cliUsagePath, []byte{}, 0o644); err != nil {
		t.Fatalf("write cli usage log: %v", err)
	}
	if err := guardsessions.Record(guardDir, guardsessions.NewRow("trace-1", "claude", 1000, dir, "", "", now)); err != nil {
		t.Fatalf("record guard session: %v", err)
	}

	cache := newFleetMetricsCache()
	src := fleetTestSources(t)
	src.registrationLedger = journalPath
	src.usageLedger = usagePath
	src.guardRegistryDir = guardDir
	src.cache = cache

	mux := fleetMetricsMux(src)

	t.Run("healthz_avoids_disk_reads", func(t *testing.T) {
		rr := httptest.NewRecorder()
		mux.ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "/healthz", nil))
		if rr.Code != http.StatusOK || strings.TrimSpace(rr.Body.String()) != "ok" {
			t.Fatalf("healthz = %d %q, want 200 ok", rr.Code, rr.Body.String())
		}
		if cache.regReads != 0 || cache.usageReads != 0 || cache.guardReads != 0 || cache.cliReads != 0 {
			t.Fatalf("healthz triggered disk reads: reg=%d usage=%d guard=%d cli=%d", cache.regReads, cache.usageReads, cache.guardReads, cache.cliReads)
		}
	})

	t.Run("repeated_metrics_scrapes_hit_cache", func(t *testing.T) {
		rr1 := httptest.NewRecorder()
		mux.ServeHTTP(rr1, httptest.NewRequest(http.MethodGet, "/metrics", nil))
		if rr1.Code != http.StatusOK {
			t.Fatalf("first scrape status = %d", rr1.Code)
		}
		if !strings.Contains(rr1.Body.String(), "fak_fleet_registered_runs 1\n") {
			t.Fatalf("missing registered_runs=1 in first scrape")
		}

		rr2 := httptest.NewRecorder()
		mux.ServeHTTP(rr2, httptest.NewRequest(http.MethodGet, "/metrics", nil))
		if rr2.Code != http.StatusOK {
			t.Fatalf("second scrape status = %d", rr2.Code)
		}
		if cache.regReads != 1 || cache.usageReads != 1 || cache.guardReads != 1 || cache.cliReads != 1 {
			t.Fatalf("second scrape re-read unchanged files: reg=%d usage=%d guard=%d cli=%d", cache.regReads, cache.usageReads, cache.guardReads, cache.cliReads)
		}
		st := cache.journalFolder.Stats()
		if st.FullReads != 1 || st.DeltaReads != 0 {
			t.Fatalf("unexpected journal stats: %+v", st)
		}
	})

	t.Run("journal_append_uses_incremental_delta_read", func(t *testing.T) {
		writeJournalReg("run-2")
		rr3 := httptest.NewRecorder()
		mux.ServeHTTP(rr3, httptest.NewRequest(http.MethodGet, "/metrics", nil))
		if rr3.Code != http.StatusOK {
			t.Fatalf("third scrape status = %d", rr3.Code)
		}
		if !strings.Contains(rr3.Body.String(), "fak_fleet_registered_runs 2\n") {
			t.Fatalf("missing registered_runs=2 after journal append")
		}
		st := cache.journalFolder.Stats()
		if st.FullReads != 1 || st.DeltaReads != 1 {
			t.Fatalf("expected 1 full read and 1 delta read, got %+v", st)
		}
	})
}
