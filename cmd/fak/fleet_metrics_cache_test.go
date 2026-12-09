package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/cachevalueledger"
	"github.com/anthony-chaudhary/fak/internal/fleetmetrics"
	"github.com/anthony-chaudhary/fak/internal/guardsessions"
	"github.com/anthony-chaudhary/fak/internal/providercost"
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

func TestFleetMetricsCacheRepoPulseStatKeyed(t *testing.T) {
	root := t.TempDir()
	runsDir := filepath.Join(root, ".dispatch-runs")
	gitDir := filepath.Join(root, ".git")
	durableDir := filepath.Join(gitDir, "fak-repo-pulse")
	if err := os.MkdirAll(runsDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(durableDir, 0o755); err != nil {
		t.Fatal(err)
	}

	origCommonDir := dispatchRepoPulseCommonDir
	commonDirCalls := 0
	dispatchRepoPulseCommonDir = func(gotRoot string) string {
		commonDirCalls++
		return gitDir
	}
	t.Cleanup(func() { dispatchRepoPulseCommonDir = origCommonDir })

	padding := strings.Repeat("x", 23750)
	writeReceipt := func(dir, name, launchID string, savedTokens int64) int64 {
		t.Helper()
		body := fmt.Sprintf(`{"schema":"fak-dispatch-worker/1","launch_id":%q,"pad":%q,"repo_pulse_receipt":{"schema":"fak-dispatch-repo-pulse-receipt/1","saved_tokens":%d,"tool_turns_skipped":2,"journal_rows":3}}`, launchID, padding, savedTokens)
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		return int64(len(body))
	}

	const corpusFiles = 371
	var corpusBytes int64
	var wantSaved int64
	for i := 0; i < corpusFiles; i++ {
		corpusBytes += writeReceipt(durableDir, fmt.Sprintf("receipt-%04d.json", i), fmt.Sprintf("launch-%04d", i), 100)
		wantSaved += 100
	}
	dupBytes := writeReceipt(runsDir, "dup-0000.json", "launch-0000", 100)
	nonReceiptBody := `{"schema":"other/1","note":"not a repo pulse receipt"}`
	if err := os.WriteFile(filepath.Join(runsDir, "non-receipt.json"), []byte(nonReceiptBody), 0o644); err != nil {
		t.Fatal(err)
	}
	initialTotalFiles := corpusFiles + 2
	initialTotalBytes := corpusBytes + dupBytes + int64(len(nonReceiptBody))

	cache := newFleetMetricsCache()
	src := fleetTestSources(t)
	src.dispatchRunsDir = runsDir
	src.cache = cache
	mux := fleetMetricsMux(src)

	scrape := func() string {
		t.Helper()
		rr := httptest.NewRecorder()
		mux.ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "/metrics", nil))
		if rr.Code != http.StatusOK {
			t.Fatalf("scrape status = %d", rr.Code)
		}
		return rr.Body.String()
	}

	t.Run("cold_scrape_reads_corpus_steady_state_reads_zero_bytes", func(t *testing.T) {
		body1 := scrape()
		if cache.repoPulseFileReads != initialTotalFiles || cache.repoPulseBytesRead != initialTotalBytes {
			t.Fatalf("cold scrape reads=%d bytes=%d, want reads=%d bytes=%d", cache.repoPulseFileReads, cache.repoPulseBytesRead, initialTotalFiles, initialTotalBytes)
		}
		if corpusBytes < 8_000_000 {
			t.Fatalf("expected >=8 MiB corpus, got %d bytes", corpusBytes)
		}
		if commonDirCalls != 1 || cache.repoPulseDirResolves != 1 {
			t.Fatalf("commonDirCalls=%d resolves=%d, want 1", commonDirCalls, cache.repoPulseDirResolves)
		}
		for _, want := range []string{
			fmt.Sprintf("fak_fleet_repo_pulse_launches_total %d\n", corpusFiles),
			fmt.Sprintf("fak_fleet_repo_pulse_context_tokens_saved_total %d\n", wantSaved),
			"fak_fleet_repo_pulse_duplicate_receipts_dropped_total 1\n",
			"fak_fleet_repo_pulse_cohort_ready 1\n",
			"fak_fleet_repo_pulse_cohort_sample_deficit 0\n",
		} {
			if !strings.Contains(body1, want) {
				t.Fatalf("cold scrape missing %q", want)
			}
		}

		readsBefore := cache.repoPulseFileReads
		bytesBefore := cache.repoPulseBytesRead
		body2 := scrape()
		if cache.repoPulseFileReads != readsBefore || cache.repoPulseBytesRead != bytesBefore {
			t.Fatalf("steady-state scrape re-read files: delta_reads=%d delta_bytes=%d, want 0", cache.repoPulseFileReads-readsBefore, cache.repoPulseBytesRead-bytesBefore)
		}
		if commonDirCalls != 1 {
			t.Fatalf("steady-state scrape re-invoked discoverGitCommonDir: calls=%d, want 1", commonDirCalls)
		}
		if !strings.Contains(body2, fmt.Sprintf("fak_fleet_repo_pulse_launches_total %d\n", corpusFiles)) {
			t.Fatalf("steady-state scrape lost launches_total")
		}
		t.Logf("repo-pulse corpus witness: files=%d cold_bytes=%d steady_state_delta_bytes=%d", corpusFiles, corpusBytes, cache.repoPulseBytesRead-bytesBefore)
	})

	t.Run("add_file_reads_only_new_file", func(t *testing.T) {
		readsBefore := cache.repoPulseFileReads
		bytesBefore := cache.repoPulseBytesRead
		addedBytes := writeReceipt(durableDir, "receipt-9999.json", "launch-9999", 250)
		wantSaved += 250

		body := scrape()
		if gotReads := cache.repoPulseFileReads - readsBefore; gotReads != 1 {
			t.Fatalf("add delta reads = %d, want 1", gotReads)
		}
		if gotBytes := cache.repoPulseBytesRead - bytesBefore; gotBytes != addedBytes {
			t.Fatalf("add delta bytes = %d, want %d", gotBytes, addedBytes)
		}
		if !strings.Contains(body, fmt.Sprintf("fak_fleet_repo_pulse_launches_total %d\n", corpusFiles+1)) {
			t.Fatalf("add missing incremented launches_total")
		}
		if !strings.Contains(body, fmt.Sprintf("fak_fleet_repo_pulse_context_tokens_saved_total %d\n", wantSaved)) {
			t.Fatalf("add missing updated saved_tokens=%d", wantSaved)
		}
	})

	t.Run("modify_file_reads_only_modified_file", func(t *testing.T) {
		readsBefore := cache.repoPulseFileReads
		bytesBefore := cache.repoPulseBytesRead
		target := filepath.Join(durableDir, "receipt-9999.json")
		modBytes := writeReceipt(durableDir, "receipt-9999.json", "launch-9999", 550)
		future := time.Now().Add(2 * time.Second)
		if err := os.Chtimes(target, future, future); err != nil {
			t.Fatal(err)
		}
		wantSaved += 300

		body := scrape()
		if gotReads := cache.repoPulseFileReads - readsBefore; gotReads != 1 {
			t.Fatalf("modify delta reads = %d, want 1", gotReads)
		}
		if gotBytes := cache.repoPulseBytesRead - bytesBefore; gotBytes != modBytes {
			t.Fatalf("modify delta bytes = %d, want %d", gotBytes, modBytes)
		}
		if !strings.Contains(body, fmt.Sprintf("fak_fleet_repo_pulse_context_tokens_saved_total %d\n", wantSaved)) {
			t.Fatalf("modify missing updated saved_tokens=%d", wantSaved)
		}
	})

	t.Run("delete_file_evicts_cache_and_reads_zero_bytes", func(t *testing.T) {
		readsBefore := cache.repoPulseFileReads
		bytesBefore := cache.repoPulseBytesRead
		entriesBefore := len(cache.repoPulseFiles)

		if err := os.Remove(filepath.Join(durableDir, "receipt-9999.json")); err != nil {
			t.Fatal(err)
		}
		wantSaved -= 550

		body := scrape()
		if cache.repoPulseFileReads != readsBefore || cache.repoPulseBytesRead != bytesBefore {
			t.Fatalf("delete triggered disk reads: delta_reads=%d delta_bytes=%d", cache.repoPulseFileReads-readsBefore, cache.repoPulseBytesRead-bytesBefore)
		}
		if len(cache.repoPulseFiles) != entriesBefore-1 {
			t.Fatalf("cache did not evict deleted entry: len=%d, want %d", len(cache.repoPulseFiles), entriesBefore-1)
		}
		if !strings.Contains(body, fmt.Sprintf("fak_fleet_repo_pulse_launches_total %d\n", corpusFiles)) {
			t.Fatalf("delete missing decremented launches_total")
		}
		if !strings.Contains(body, fmt.Sprintf("fak_fleet_repo_pulse_context_tokens_saved_total %d\n", wantSaved)) {
			t.Fatalf("delete missing decremented saved_tokens=%d", wantSaved)
		}

		if err := os.Remove(filepath.Join(runsDir, "dup-0000.json")); err != nil {
			t.Fatal(err)
		}
		body2 := scrape()
		if cache.repoPulseFileReads != readsBefore || cache.repoPulseBytesRead != bytesBefore {
			t.Fatalf("duplicate delete triggered disk reads")
		}
		if len(cache.repoPulseFiles) != entriesBefore-2 {
			t.Fatalf("cache did not evict deleted duplicate entry: len=%d, want %d", len(cache.repoPulseFiles), entriesBefore-2)
		}
		if !strings.Contains(body2, fmt.Sprintf("fak_fleet_repo_pulse_launches_total %d\n", corpusFiles)) {
			t.Fatalf("duplicate delete changed launches_total unexpectedly")
		}
		if !strings.Contains(body2, "fak_fleet_repo_pulse_duplicate_receipts_dropped_total 0\n") {
			t.Fatalf("duplicate delete did not drop duplicate counter to 0")
		}
	})
}

func TestFleetMetricsCacheTTLForCommitThroughputAndLiveInventory(t *testing.T) {
	dir := t.TempDir()
	guardDir := filepath.Join(dir, "guard")
	t0 := time.Date(2026, 12, 8, 12, 0, 0, 0, time.UTC)

	if err := guardsessions.Record(guardDir, guardsessions.NewRow("trace-1", "claude", 1111, dir, "", "", t0)); err != nil {
		t.Fatalf("record guard session 1: %v", err)
	}

	origMeasure := fleetMeasureCommitThroughput
	measureCalls := 0
	currentCommits := 3
	fleetMeasureCommitThroughput = func(root string, now time.Time) fleetmetrics.CommitThroughput {
		measureCalls++
		return fleetmetrics.CommitThroughput{
			Measured:       true,
			Window:         fleetmetrics.CommitWindow,
			Current:        currentCommits,
			Previous:       2,
			LatestCommitAt: now.Add(-time.Minute),
		}
	}
	t.Cleanup(func() { fleetMeasureCommitThroughput = origMeasure })

	origAlive := fleetMetricsAlivePIDs
	aliveCalls := 0
	aliveSet := map[int]bool{1111: true}
	fleetMetricsAlivePIDs = func() (map[int]bool, bool) {
		aliveCalls++
		return aliveSet, true
	}
	t.Cleanup(func() { fleetMetricsAlivePIDs = origAlive })

	cache := newFleetMetricsCache()
	src := fleetTestSources(t)
	src.guardRegistryDir = guardDir
	src.cache = cache

	out1 := src.render(t0)
	if measureCalls != 1 || cache.commitMeasures != 1 {
		t.Fatalf("first render commit measures=%d/%d, want 1", measureCalls, cache.commitMeasures)
	}
	if aliveCalls != 1 || cache.liveReads != 1 {
		t.Fatalf("first render live reads=%d/%d, want 1", aliveCalls, cache.liveReads)
	}
	if !strings.Contains(out1, "fak_fleet_sessions 1\n") {
		t.Fatalf("first render missing fak_fleet_sessions 1")
	}

	currentCommits = 9
	aliveSet = map[int]bool{1111: true, 2222: true}
	if err := guardsessions.Record(guardDir, guardsessions.NewRow("trace-2", "claude", 2222, dir, "", "", t0.Add(5*time.Second))); err != nil {
		t.Fatalf("record guard session 2: %v", err)
	}

	out2 := src.render(t0.Add(14 * time.Second))
	if measureCalls != 1 || cache.commitMeasures != 1 {
		t.Fatalf("within-TTL render re-measured commitThroughput: calls=%d/%d", measureCalls, cache.commitMeasures)
	}
	if aliveCalls != 1 || cache.liveReads != 1 {
		t.Fatalf("within-TTL render re-computed liveInventory: calls=%d/%d", aliveCalls, cache.liveReads)
	}
	if !strings.Contains(out2, "fak_fleet_sessions 1\n") {
		t.Fatalf("within-TTL render did not serve cached liveInventory")
	}

	out3 := src.render(t0.Add(15 * time.Second))
	if measureCalls != 2 || cache.commitMeasures != 2 {
		t.Fatalf("expired-TTL render did not refresh commitThroughput: calls=%d/%d", measureCalls, cache.commitMeasures)
	}
	if aliveCalls != 2 || cache.liveReads != 2 {
		t.Fatalf("expired-TTL render did not refresh liveInventory: calls=%d/%d", aliveCalls, cache.liveReads)
	}
	if !strings.Contains(out3, "fak_fleet_sessions 2\n") {
		t.Fatalf("expired-TTL render missing refreshed fak_fleet_sessions 2")
	}
}

func TestFleetMetricsCacheProviderCostAndCacheValueStatKeyed(t *testing.T) {
	dir := t.TempDir()
	costPath := filepath.Join(dir, "provider-cost.jsonl")
	cacheValPath := filepath.Join(dir, "cache-value.jsonl")
	t0 := time.Date(2026, 12, 8, 12, 0, 0, 0, time.UTC)

	appendProviderCost := func(rowID, sessionID string, micro int64) {
		t.Helper()
		amount := providercost.MicroUSD(micro)
		row := providercost.Row{
			Schema:         providercost.Schema,
			Provider:       "anthropic",
			ProviderRowID:  rowID,
			SessionID:      sessionID,
			IntervalStart:  t0.Format(time.RFC3339),
			IntervalEnd:    t0.Add(time.Minute).Format(time.RFC3339),
			BilledMicroUSD: &amount,
			Currency:       "USD",
			ExportID:       "exp-1",
			ExportedAt:     t0.Format(time.RFC3339),
			Source:         "billing-export",
		}
		b, err := json.Marshal(row)
		if err != nil {
			t.Fatal(err)
		}
		f, err := os.OpenFile(costPath, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		if _, err := f.Write(append(b, '\n')); err != nil {
			t.Fatal(err)
		}
	}

	appendCacheValue := func(sessionID string, prompt, reused uint64) {
		t.Helper()
		line, err := cachevalueledger.AppendLedgerLine(cachevalueledger.Row{
			Schema:       cachevalueledger.Schema,
			Date:         "2026-12-08",
			SessionType:  "serve",
			Context:      "test",
			SessionID:    sessionID,
			PID:          1000,
			UnixMillis:   t0.UnixMilli(),
			Turns:        4,
			PromptTokens: prompt,
			ReusedTokens: reused,
			ReuseRatio:   float64(reused) / float64(prompt),
			GeneratedAt:  t0.Format(time.RFC3339),
		})
		if err != nil {
			t.Fatal(err)
		}
		f, err := os.OpenFile(cacheValPath, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		if _, err := f.WriteString(line + "\n"); err != nil {
			t.Fatal(err)
		}
	}

	appendProviderCost("row-1", "sess-1", 5000)
	appendCacheValue("sess-1", 10000, 6000)

	origMeasure := fleetMeasureCommitThroughput
	fleetMeasureCommitThroughput = func(root string, now time.Time) fleetmetrics.CommitThroughput {
		return fleetmetrics.CommitThroughput{Measured: true, Window: fleetmetrics.CommitWindow}
	}
	t.Cleanup(func() { fleetMeasureCommitThroughput = origMeasure })

	cache := newFleetMetricsCache()
	src := fleetTestSources(t)
	src.providerCostLedger = costPath
	src.cacheValueLedger = cacheValPath
	src.cache = cache

	out1 := src.render(t0)
	if cache.providerCostReads != 1 || cache.cacheValueReads != 1 {
		t.Fatalf("first render reads: providerCost=%d cacheValue=%d, want 1/1", cache.providerCostReads, cache.cacheValueReads)
	}
	if !strings.Contains(out1, `fak_fleet_goal_provider_cost_rows_total{attribution="all"} 1`) {
		t.Fatalf("first render missing provider cost total=1")
	}
	if !strings.Contains(out1, `fak_fleet_goal_cache_value_rows_total{attribution="missing"} 1`) {
		t.Fatalf("first render missing cache value rows=1")
	}

	_ = src.render(t0.Add(20 * time.Second))
	if cache.providerCostReads != 1 || cache.cacheValueReads != 1 {
		t.Fatalf("unchanged files re-read: providerCost=%d cacheValue=%d, want 1/1", cache.providerCostReads, cache.cacheValueReads)
	}

	appendProviderCost("row-2", "sess-2", 7000)
	appendCacheValue("sess-2", 12000, 8000)

	out3 := src.render(t0.Add(40 * time.Second))
	if cache.providerCostReads != 2 || cache.cacheValueReads != 2 {
		t.Fatalf("modified files not re-read: providerCost=%d cacheValue=%d, want 2/2", cache.providerCostReads, cache.cacheValueReads)
	}
	if !strings.Contains(out3, `fak_fleet_goal_provider_cost_rows_total{attribution="all"} 2`) {
		t.Fatalf("third render missing provider cost total=2")
	}
	if !strings.Contains(out3, `fak_fleet_goal_cache_value_rows_total{attribution="missing"} 2`) {
		t.Fatalf("third render missing cache value rows=2")
	}
}
