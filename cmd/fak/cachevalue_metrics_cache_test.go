package main

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/cachevalueledger"
	"github.com/anthony-chaudhary/fak/internal/cachevaluereport"
	"github.com/anthony-chaudhary/fak/internal/gatewayusageledger"
)

func TestCachevalueMetricsCacheSkipsUnchangedAndTailsLedgers(t *testing.T) {
	dir := t.TempDir()
	track1Path := filepath.Join(dir, "cache-value.jsonl")
	track2Path := filepath.Join(dir, "cache-savings.jsonl")
	usagePath := filepath.Join(dir, "gateway-usage.jsonl")
	ablationDir := filepath.Join(dir, "ablate")
	if err := os.MkdirAll(ablationDir, 0o755); err != nil {
		t.Fatal(err)
	}

	now := time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC)

	appendLine := func(path string, line string) {
		t.Helper()
		f, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		if _, err := f.WriteString(line + "\n"); err != nil {
			t.Fatal(err)
		}
	}

	writeTrack1 := func(id string, turns, prompt, reused uint64) {
		t.Helper()
		line, err := cachevalueledger.AppendLedgerLine(cachevalueledger.Row{
			Schema:       cachevalueledger.Schema,
			Date:         "2026-12-06",
			SessionType:  "serve",
			Context:      "test",
			SessionID:    id,
			PID:          1000,
			UnixMillis:   now.UnixMilli(),
			Turns:        turns,
			PromptTokens: prompt,
			ReusedTokens: reused,
			ReuseRatio:   float64(reused) / float64(prompt),
			GeneratedAt:  now.Format(time.RFC3339),
		})
		if err != nil {
			t.Fatal(err)
		}
		appendLine(track1Path, line)
	}

	writeTrack2 := func(id string, rebateUSD float64) {
		t.Helper()
		line, err := cachevaluereport.AppendSavingsLine(cachevaluereport.SavingsRow{
			Schema:          cachevaluereport.SavingsLedgerSchema,
			Date:            "2026-12-06",
			Context:         id,
			Provider:        "anthropic",
			Mechanism:       "provider_prompt_cache",
			CacheReadTokens: 100000,
			RebateUSD:       rebateUSD,
			SpendUSD:        1.0,
			GeneratedAt:     now.Format(time.RFC3339),
		})
		if err != nil {
			t.Fatal(err)
		}
		appendLine(track2Path, line)
	}

	writeUsage := func(id string, ts time.Time, admitted int64) {
		t.Helper()
		row := gatewayusageledger.Row{
			Schema:      gatewayusageledger.Schema,
			Kind:        "exit",
			SessionType: "guard",
			SessionID:   id,
			PID:         1000,
			UnixMillis:  ts.UnixMilli(),
			Counters:    gatewayusageledger.Counters{Admitted: admitted, Total: uint64(admitted)},
			GeneratedAt: ts.Format(time.RFC3339),
		}
		b, err := json.Marshal(row)
		if err != nil {
			t.Fatal(err)
		}
		appendLine(usagePath, string(b))
	}

	writeTrack1("s1", 4, 10000, 6000)
	writeTrack1("s2", 4, 10000, 7000)
	writeTrack2("s1", 5.0)
	writeTrack2("s2", 6.0)
	writeUsage("u1", now, 100)
	writeUsage("u2", now.Add(time.Second), 200)

	ablationA := filepath.Join(ablationDir, "a.json")
	mustWrite(t, ablationA, `{"workload_hash":"abc123","baseline_arm":"base","runs":[{"arm_id":"base","workload_hash":"abc123","arm":{"mean_ns":100}}]}`)

	cache := newCachevalueMetricsCache()
	src := cachevalueMetricsSources{
		ledger:        track1Path,
		savingsLedger: track2Path,
		usageLedger:   usagePath,
		ablationDir:   ablationDir,
		stderr:        io.Discard,
		cache:         cache,
	}
	mux := cachevalueMetricsMux(src)

	scrape := func() string {
		t.Helper()
		rr := httptest.NewRecorder()
		mux.ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "/metrics", nil))
		if rr.Code != http.StatusOK {
			t.Fatalf("GET /metrics = %d, want 200", rr.Code)
		}
		return rr.Body.String()
	}

	t.Run("healthz_avoids_disk_reads", func(t *testing.T) {
		rr := httptest.NewRecorder()
		mux.ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "/healthz", nil))
		if rr.Code != http.StatusOK || strings.TrimSpace(rr.Body.String()) != "ok" {
			t.Fatalf("GET /healthz = %d %q, want 200 ok", rr.Code, rr.Body.String())
		}
		st := cache.stats()
		if st.totalBytesRead() != 0 {
			t.Fatalf("healthz read %d bytes, want 0 (%+v)", st.totalBytesRead(), st)
		}
	})

	var afterFirst cachevalueMetricsCacheStats

	t.Run("unchanged_scrapes_read_zero_bytes", func(t *testing.T) {
		out1 := scrape()
		if got := sampleLine(t, out1, "fak_cachevalue_total_sessions", ""); got != "fak_cachevalue_total_sessions 2" {
			t.Fatalf("first scrape total_sessions = %q, want 2", got)
		}
		if got := sampleLine(t, out1, "fak_cachevalue_usage_rows", ""); got != "fak_cachevalue_usage_rows 2" {
			t.Fatalf("first scrape usage_rows = %q, want 2", got)
		}
		if got := sampleLine(t, out1, "fak_ablation_arms", ""); got != "fak_ablation_arms 1" {
			t.Fatalf("first scrape ablation_arms = %q, want 1", got)
		}

		afterFirst = cache.stats()
		if afterFirst.totalBytesRead() == 0 {
			t.Fatalf("first scrape read 0 bytes, expected >0")
		}
		if afterFirst.Track1.FullReads != 1 || afterFirst.Track2.FullReads != 1 || afterFirst.Usage.FullReads != 1 || afterFirst.Ablation.FullReads != 1 {
			t.Fatalf("unexpected first-scrape full reads: %+v", afterFirst)
		}

		out2 := scrape()
		out3 := scrape()
		if got := sampleLine(t, out2, "fak_cachevalue_usage_rows", ""); got != "fak_cachevalue_usage_rows 2" {
			t.Fatalf("second scrape usage_rows = %q, want 2", got)
		}
		if got := sampleLine(t, out3, "fak_cachevalue_total_sessions", ""); got != "fak_cachevalue_total_sessions 2" {
			t.Fatalf("third scrape total_sessions = %q, want 2", got)
		}

		afterSteady := cache.stats()
		deltaBytes := afterSteady.totalBytesRead() - afterFirst.totalBytesRead()
		if deltaBytes != 0 {
			t.Fatalf("steady-state unchanged scrapes read %d bytes, want 0 (before=%+v after=%+v)", deltaBytes, afterFirst, afterSteady)
		}
		if afterSteady.Track1.CacheHits != 2 || afterSteady.Track2.CacheHits != 2 || afterSteady.Usage.CacheHits != 2 || afterSteady.Ablation.CacheHits != 2 {
			t.Fatalf("expected 2 cache hits per source on 2 steady scrapes, got %+v", afterSteady)
		}
	})

	t.Run("appended_ledgers_use_incremental_delta_reads", func(t *testing.T) {
		beforeAppend := cache.stats()
		writeTrack1("s3", 4, 10000, 8000)
		writeTrack2("s3", 7.0)
		writeUsage("u3", now.Add(2*time.Second), 300)

		out := scrape()
		if got := sampleLine(t, out, "fak_cachevalue_total_sessions", ""); got != "fak_cachevalue_total_sessions 3" {
			t.Fatalf("after append total_sessions = %q, want 3", got)
		}
		if got := sampleLine(t, out, "fak_cachevalue_usage_rows", ""); got != "fak_cachevalue_usage_rows 3" {
			t.Fatalf("after append usage_rows = %q, want 3", got)
		}

		afterAppend := cache.stats()
		if afterAppend.Track1.FullReads != 1 || afterAppend.Track1.DeltaReads != 1 {
			t.Fatalf("track1 expected 1 full + 1 delta read, got %+v", afterAppend.Track1)
		}
		if afterAppend.Track2.FullReads != 1 || afterAppend.Track2.DeltaReads != 1 {
			t.Fatalf("track2 expected 1 full + 1 delta read, got %+v", afterAppend.Track2)
		}
		if afterAppend.Usage.FullReads != 1 || afterAppend.Usage.DeltaReads != 1 {
			t.Fatalf("usage expected 1 full + 1 delta read, got %+v", afterAppend.Usage)
		}
		if afterAppend.Ablation.BytesRead != beforeAppend.Ablation.BytesRead {
			t.Fatalf("unchanged ablation dir was re-read: before=%d after=%d", beforeAppend.Ablation.BytesRead, afterAppend.Ablation.BytesRead)
		}
		usageInfo, err := os.Stat(usagePath)
		if err != nil {
			t.Fatal(err)
		}
		usageDeltaBytes := afterAppend.Usage.BytesRead - beforeAppend.Usage.BytesRead
		if usageDeltaBytes >= usageInfo.Size() {
			t.Fatalf("usage delta read %d bytes >= full file size %d", usageDeltaBytes, usageInfo.Size())
		}
	})

	t.Run("ablation_modify_add_delete_updates_cache", func(t *testing.T) {
		beforeMod := cache.stats()
		ablationB := filepath.Join(ablationDir, "b.json")
		mustWrite(t, ablationB, `{"workload_hash":"def456","baseline_arm":"base","runs":[{"arm_id":"base","workload_hash":"def456","arm":{"mean_ns":200}},{"arm_id":"fast","workload_hash":"def456","arm":{"mean_ns":100}}]}`)

		out := scrape()
		if got := sampleLine(t, out, "fak_ablation_arms", ""); got != "fak_ablation_arms 3" {
			t.Fatalf("after adding b.json ablation_arms = %q, want 3", got)
		}
		afterAdd := cache.stats()
		if afterAdd.Ablation.FullReads != beforeMod.Ablation.FullReads+1 {
			t.Fatalf("expected only new b.json to be read (+1), got before=%d after=%d", beforeMod.Ablation.FullReads, afterAdd.Ablation.FullReads)
		}

		mustWrite(t, ablationA, `{"workload_hash":"abc123","baseline_arm":"base","runs":[{"arm_id":"base","workload_hash":"abc123","arm":{"mean_ns":100}},{"arm_id":"vdso","workload_hash":"abc123","arm":{"mean_ns":50}}]}`)
		future := time.Now().Add(2 * time.Second)
		_ = os.Chtimes(ablationA, future, future)

		out2 := scrape()
		if got := sampleLine(t, out2, "fak_ablation_arms", ""); got != "fak_ablation_arms 4" {
			t.Fatalf("after modifying a.json ablation_arms = %q, want 4", got)
		}

		if err := os.Remove(ablationB); err != nil {
			t.Fatal(err)
		}
		out3 := scrape()
		if got := sampleLine(t, out3, "fak_ablation_arms", ""); got != "fak_ablation_arms 2" {
			t.Fatalf("after deleting b.json ablation_arms = %q, want 2", got)
		}
	})

	t.Run("truncated_and_deleted_ledgers_reload_accurately", func(t *testing.T) {
		beforeTrunc := cache.stats()
		row := gatewayusageledger.Row{
			Schema:      gatewayusageledger.Schema,
			Kind:        "exit",
			SessionType: "guard",
			SessionID:   "u-rotated",
			PID:         2000,
			UnixMillis:  now.Add(10 * time.Second).UnixMilli(),
			Counters:    gatewayusageledger.Counters{Admitted: 42, Total: 42},
			GeneratedAt: now.Add(10 * time.Second).Format(time.RFC3339),
		}
		b, err := json.Marshal(row)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(usagePath, append(b, '\n'), 0o644); err != nil {
			t.Fatal(err)
		}

		out := scrape()
		if got := sampleLine(t, out, "fak_cachevalue_usage_rows", ""); got != "fak_cachevalue_usage_rows 1" {
			t.Fatalf("after truncation usage_rows = %q, want 1", got)
		}
		afterTrunc := cache.stats()
		if afterTrunc.Usage.FullReads != beforeTrunc.Usage.FullReads+1 {
			t.Fatalf("expected full reload after truncation, got before=%+v after=%+v", beforeTrunc.Usage, afterTrunc.Usage)
		}

		if err := os.Remove(usagePath); err != nil {
			t.Fatal(err)
		}
		out2 := scrape()
		if got := sampleLine(t, out2, "fak_cachevalue_usage_rows", ""); got != "fak_cachevalue_usage_rows 0" {
			t.Fatalf("after deletion usage_rows = %q, want 0", got)
		}
		afterDel := cache.stats()
		_ = scrape()
		afterDel2 := cache.stats()
		if afterDel2.Usage.BytesRead != afterDel.Usage.BytesRead {
			t.Fatalf("deleted ledger re-read bytes on steady scrape: before=%d after=%d", afterDel.Usage.BytesRead, afterDel2.Usage.BytesRead)
		}
	})
}
