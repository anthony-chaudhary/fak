package h2hbench

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

// fakeEngine streams an OpenAI SSE answer after a delay proportional to the
// uncached prompt, with a prefix cache keyed on the longest previously seen
// prompt, so the runner's TTFT, prefill, decode and cache readings are checkable.
type fakeEngine struct {
	mu          sync.Mutex
	seen        []string
	perTokenDur time.Duration
	reportCache bool
	timings     bool
	noUsage     bool
}

func (f *fakeEngine) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Messages []message `json:"messages"`
		Max      int       `json:"max_tokens"`
	}
	_ = json.NewDecoder(r.Body).Decode(&req)
	var sb strings.Builder
	for _, m := range req.Messages {
		sb.WriteString(m.Role + ":" + m.Content + "\n")
	}
	prompt := sb.String()
	tokens := len(strings.Fields(prompt))
	f.mu.Lock()
	cachedChars := 0
	for _, s := range f.seen {
		n := 0
		for n < len(s) && n < len(prompt) && s[n] == prompt[n] {
			n++
		}
		if n > cachedChars {
			cachedChars = n
		}
	}
	f.seen = append(f.seen, prompt)
	f.mu.Unlock()
	cached := len(strings.Fields(prompt[:cachedChars]))
	if cached > tokens {
		cached = tokens
	}
	time.Sleep(time.Duration(tokens-cached) * f.perTokenDur)
	w.Header().Set("Content-Type", "text/event-stream")
	fl := w.(http.Flusher)
	for i := 0; i < req.Max; i++ {
		fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":\"w%d \"}}]}\n\n", i)
		fl.Flush()
		time.Sleep(time.Millisecond)
	}
	usage := map[string]any{"prompt_tokens": tokens, "completion_tokens": req.Max}
	if f.reportCache {
		usage["prompt_tokens_details"] = map[string]int{"cached_tokens": cached}
	}
	final := map[string]any{"choices": []any{}, "usage": usage}
	if f.noUsage {
		delete(final, "usage")
	}
	if f.timings {
		final["timings"] = ServerTimings{CacheN: cached, PromptN: tokens - cached, PredictedN: req.Max, PredictedMS: 5, PredictedPerSecond: 99}
	}
	b, _ := json.Marshal(final)
	fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", b)
}

// An arm that streams no usage block has unknown token counts: the row keeps its
// measured TTFT but derives no decode rate from SSE delta counts.
func TestRunWithoutUsageLeavesDecodeRateUnknown(t *testing.T) {
	srv := httptest.NewServer(&fakeEngine{noUsage: true})
	defer srv.Close()
	arm, _ := ParseArm("fak=" + srv.URL + "/v1")
	rows, err := Run(context.Background(), Config{RunID: "nu", Model: "m", Arms: []Arm{arm}, Reps: 1, DecodeTokens: 12})
	if err != nil {
		t.Fatal(err)
	}
	if len(rows) == 0 {
		t.Fatal("no rows")
	}
	for _, r := range rows {
		if !r.OK || r.TTFTMS <= 0 || r.CompletionTokens != 0 || r.DecodeTPS != 0 {
			t.Fatalf("row without usage = %+v, want measured ttft and no token count or decode rate", r)
		}
	}
}

func TestRunMeasuresAllScenariosAndKeepsArmsCacheIsolated(t *testing.T) {
	// Both arms share ONE upstream: the nonce must stop arm B riding arm A's cache.
	eng := &fakeEngine{perTokenDur: 20 * time.Microsecond, reportCache: true, timings: true}
	srv := httptest.NewServer(eng)
	defer srv.Close()
	fakArm, _ := ParseArm("fak-serve=" + srv.URL + "/v1/")
	llamaArm, _ := ParseArm("llama=" + srv.URL + "/v1")
	if fakArm.Role != RoleFak || llamaArm.Role != RoleBaseline || strings.HasSuffix(fakArm.BaseURL, "/") {
		t.Fatalf("ParseArm roles/url: %+v %+v", fakArm, llamaArm)
	}
	var sunk int
	rows, err := Run(context.Background(), Config{
		RunID: "t1", Model: "m", Arms: []Arm{fakArm, llamaArm},
		ColdSizes: []int{200, 800}, Reps: 2, DecodeTokens: 12, Turns: 3, SystemTokens: 400, TurnTokens: 40, AnswerTokens: 4,
		Sink: func(Row) error { sunk++; return nil },
	})
	if err != nil {
		t.Fatal(err)
	}
	// cold 2 sizes*2 reps*2 arms + decode 2 reps*2 arms + multiturn 2 convs*3 turns*2 arms
	if want := 8 + 4 + 12; len(rows) != want || sunk != want {
		t.Fatalf("rows=%d sunk=%d want %d", len(rows), sunk, want)
	}
	for _, r := range rows {
		if !r.OK || r.TTFTMS <= 0 || r.E2EMS < r.TTFTMS || r.Schema != Schema {
			t.Fatalf("bad row %+v", r)
		}
		switch r.Scenario {
		case ScenarioCold:
			// The nonce sits in front of the shared body: nothing beyond the chat
			// role prefix may be served from cache, even for the second arm.
			if r.CacheRatio > 0.05 {
				t.Fatalf("cold row rode another arm's cache: %+v", r)
			}
		case ScenarioMultiTurn:
			if r.Size >= 2 && r.CacheRatio < 0.8 {
				t.Fatalf("turn %d should reuse the conversation prefix, cache_ratio=%.2f", r.Size, r.CacheRatio)
			}
		case ScenarioDecode:
			if r.CompletionTokens != 12 || r.DecodeTPS <= 0 {
				t.Fatalf("decode row %+v", r)
			}
		}
		if r.Server == nil || r.Server.PredictedPerSecond != 99 {
			t.Fatalf("server timings not kept: %+v", r.Server)
		}
	}
	rep := Summarize(rows)
	if rep.RunID != "t1" || len(rep.Cells) != 2*(2+1+3+1) {
		t.Fatalf("cells=%d run=%q", len(rep.Cells), rep.RunID)
	}
}

func TestCachedTokensFallBackToServerTimings(t *testing.T) {
	eng := &fakeEngine{timings: true}
	srv := httptest.NewServer(eng)
	defer srv.Close()
	arm, _ := ParseArm("llama=" + srv.URL + "/v1")
	rows, err := Run(context.Background(), Config{RunID: "t", Model: "m", Arms: []Arm{arm}, Turns: 2, SystemTokens: 200, TurnTokens: 10, AnswerTokens: 2})
	if err != nil {
		t.Fatal(err)
	}
	if rows[1].CachedTokens == 0 {
		t.Fatalf("turn 2 cached tokens should come from timings.cache_n: %+v", rows[1])
	}
}

func TestCompareNamesLossesAgainstBestRival(t *testing.T) {
	cells := []Cell{
		{Arm: "fak", Role: RoleFak, Scenario: ScenarioCold, Size: 2048, N: 3, TTFTP50: 1200, PrefillP50: 1700},
		{Arm: "llama", Role: RoleBaseline, Scenario: ScenarioCold, Size: 2048, N: 3, TTFTP50: 1000, PrefillP50: 2000},
		{Arm: "vllm", Role: RoleBaseline, Scenario: ScenarioCold, Size: 2048, N: 3, TTFTP50: 1500, PrefillP50: 1400},
		{Arm: "fak", Role: RoleFak, Scenario: ScenarioDecode, Size: 256, N: 3, DecodeP50: 20},
		{Arm: "llama", Role: RoleBaseline, Scenario: ScenarioDecode, Size: 256, N: 3, DecodeP50: 10},
		{Arm: "fak", Role: RoleFak, Scenario: ScenarioMultiTurn, Size: WarmTurns, N: 3, TTFTP50: 100, CacheRatio: 0.98},
		{Arm: "llama", Role: RoleBaseline, Scenario: ScenarioMultiTurn, Size: WarmTurns, N: 3, TTFTP50: 102, CacheRatio: 0},
		// Per-turn cells carry order bias and are never graded.
		{Arm: "fak", Role: RoleFak, Scenario: ScenarioMultiTurn, Size: 3, N: 3, TTFTP50: 900, CacheRatio: 0.98},
		{Arm: "llama", Role: RoleBaseline, Scenario: ScenarioMultiTurn, Size: 3, N: 3, TTFTP50: 100, CacheRatio: 0.98},
	}
	losses, wins := Compare(cells)
	if len(losses) != 2 {
		t.Fatalf("losses=%+v", losses)
	}
	for _, l := range losses {
		if l.Rival != "llama" || l.Scenario != ScenarioCold {
			t.Fatalf("loss must be vs the BEST rival on cold: %+v", l)
		}
	}
	if losses[0].Metric != "ttft_ms_p50" { // 1200 vs 1000 = 16.7% > 1700 vs 2000 = 15%
		t.Fatalf("losses not sorted worst-first: %+v", losses)
	}
	var sawDecode, sawCache bool
	for _, w := range wins {
		sawDecode = sawDecode || w.Metric == "decode_tps_p50"
		sawCache = sawCache || w.Metric == "cache_ratio_mean"
		if w.Metric == "ttft_ms_p50" {
			t.Fatalf("a 2%% TTFT gap is a tie, not a win: %+v", w)
		}
	}
	if !sawDecode || !sawCache {
		t.Fatalf("wins=%+v", wins)
	}
}

func TestLedgerRoundTripSelectsLatestRun(t *testing.T) {
	path := filepath.Join(t.TempDir(), "h2h.jsonl")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	enc := json.NewEncoder(f)
	_ = enc.Encode(Row{Schema: Schema, RunID: "old", UnixMS: 1, Arm: "a", Scenario: ScenarioCold, OK: true})
	_, _ = f.WriteString("not json\n")
	_ = enc.Encode(Row{Schema: Schema, RunID: "new", UnixMS: 5, Arm: "a", Scenario: ScenarioCold, OK: true})
	_ = enc.Encode(Row{Schema: Schema, RunID: "new", UnixMS: 6, Arm: "b", Scenario: ScenarioCold, OK: false, Error: "x"})
	f.Close()
	rows, err := ReadLedger(path)
	if err != nil || len(rows) != 3 {
		t.Fatalf("rows=%d err=%v", len(rows), err)
	}
	if got := SelectRun(rows, ""); len(got) != 2 || got[0].RunID != "new" {
		t.Fatalf("latest run = %+v", got)
	}
	if got := SelectRun(rows, "old"); len(got) != 1 {
		t.Fatalf("explicit run = %+v", got)
	}
	rep := Summarize(SelectRun(rows, ""))
	var sb strings.Builder
	Render(&sb, rep)
	if !strings.Contains(sb.String(), "h2h run new") {
		t.Fatalf("render: %s", sb.String())
	}
}

func TestForeignSlotLoadIsFlaggedAndExcluded(t *testing.T) {
	busy := 0
	mux := http.NewServeMux()
	mux.Handle("/v1/chat/completions", &fakeEngine{})
	mux.HandleFunc("/slots", func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintf(w, `[{"id":0,"is_processing":%v},{"id":1,"is_processing":false}]`, busy > 0)
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()
	arm, _ := ParseArm("llama=" + srv.URL + "/v1")
	cfg := Config{RunID: "c", Model: "m", Arms: []Arm{arm}, ColdSizes: []int{50}, Reps: 2, AnswerTokens: 2, SlotsURL: srv.URL + "/slots"}
	clean, err := Run(context.Background(), cfg)
	if err != nil || len(clean) != 2 || clean[0].BusySlots == nil || clean[0].Contended() {
		t.Fatalf("idle upstream: rows=%+v err=%v", clean, err)
	}
	busy = 1
	dirty, _ := Run(context.Background(), cfg)
	if !dirty[0].Contended() {
		t.Fatalf("busy upstream not flagged: %+v", dirty[0])
	}
	cells := Summarize(append(clean, dirty...)).Cells
	if len(cells) != 1 || cells[0].N != 2 || cells[0].Contended != 2 {
		t.Fatalf("contended rows must be counted but kept out of the fold: %+v", cells)
	}
}

func TestBusyGPUMarksRowContended(t *testing.T) {
	busyFile := filepath.Join(t.TempDir(), "gpu_busy_percent")
	defer func(d time.Duration) { gpuBusySettle = d }(gpuBusySettle)
	gpuBusySettle = 200 * time.Millisecond
	srv := httptest.NewServer(&fakeEngine{})
	defer srv.Close()
	arm, _ := ParseArm("llama=" + srv.URL + "/v1")
	cfg := Config{RunID: "g", Model: "m", Arms: []Arm{arm}, ColdSizes: []int{20}, AnswerTokens: 2, GPUBusyPath: busyFile}
	for _, tc := range []struct {
		pct       string
		contended bool
	}{{"3 ", false}, {"87 ", true}} {
		if err := os.WriteFile(busyFile, []byte(tc.pct), 0o644); err != nil {
			t.Fatal(err)
		}
		rows, err := Run(context.Background(), cfg)
		if err != nil || rows[0].GPUBusyPct == nil || rows[0].Contended() != tc.contended {
			t.Fatalf("gpu busy %q: row=%+v err=%v", tc.pct, rows[0], err)
		}
	}
}

func TestPositionBalancedMedianIgnoresWhoRanSecond(t *testing.T) {
	// Both arms pay +400 ms when second; fak ran second twice, llama once.
	mk := func(arm, role string, pos int, ttft float64) Row {
		return Row{Schema: Schema, RunID: "p", Arm: arm, Role: role, Scenario: ScenarioCold, Size: 1, Pos: pos, OK: true, TTFTMS: ttft, PromptTokens: 10}
	}
	rows := []Row{
		mk("fak", RoleFak, 0, 1500), mk("fak", RoleFak, 1, 1900), mk("fak", RoleFak, 1, 1910),
		mk("llama", RoleBaseline, 1, 1905), mk("llama", RoleBaseline, 0, 1495), mk("llama", RoleBaseline, 0, 1490),
	}
	rep := Summarize(rows)
	if len(rep.Losses) != 0 || len(rep.Wins) != 0 {
		t.Fatalf("order luck graded as a result: losses=%+v wins=%+v cells=%+v", rep.Losses, rep.Wins, rep.Cells)
	}
}

func TestEveryArmVisitsEveryPosition(t *testing.T) {
	srv := httptest.NewServer(&fakeEngine{})
	defer srv.Close()
	var arms []Arm
	for _, n := range []string{"fak-a", "fak-b", "llama"} {
		a, _ := ParseArm(n + "=" + srv.URL + "/v1")
		arms = append(arms, a)
	}
	rows, err := Run(context.Background(), Config{RunID: "o", Model: "m", Arms: arms, ColdSizes: []int{10}, Reps: 3, AnswerTokens: 2})
	if err != nil {
		t.Fatal(err)
	}
	seen := map[string]map[int]bool{}
	for _, r := range rows {
		if seen[r.Arm] == nil {
			seen[r.Arm] = map[int]bool{}
		}
		seen[r.Arm][r.Pos] = true
	}
	for arm, pos := range seen {
		if len(pos) != 3 {
			t.Fatalf("%s only ran at positions %v", arm, pos)
		}
	}
}

// Concurrent streams each replay the full scenario sequence with their own
// seeds and nonces (streams never warm each other's prompt cache); rows carry
// stream/concurrency tags and Summarize folds per-(C, scenario) cells.
func TestConcurrencyStreamsTagRowsAndFoldCells(t *testing.T) {
	srv := httptest.NewServer(&fakeEngine{reportCache: true, perTokenDur: time.Millisecond})
	defer srv.Close()
	arm, _ := ParseArm("fak=" + srv.URL + "/v1")
	rows, err := Run(context.Background(), Config{RunID: "conc", Model: "m", Arms: []Arm{arm},
		Reps: 1, ColdSizes: []int{64}, DecodeTokens: 0, Turns: 0, Concurrency: 2})
	if err != nil {
		t.Fatal(err)
	}
	if len(rows) != 2 {
		t.Fatalf("rows = %d, want 2 (one per stream)", len(rows))
	}
	streams := map[int]bool{}
	for _, r := range rows {
		if r.Concurrency != 2 {
			t.Fatalf("row concurrency = %d, want 2", r.Concurrency)
		}
		if r.Stream != 0 && r.Stream != 1 {
			t.Fatalf("row stream = %d, want 0 or 1", r.Stream)
		}
		streams[r.Stream] = true
		if !r.OK {
			t.Fatalf("stream %d row not ok: %s", r.Stream, r.Error)
		}
	}
	if len(streams) != 2 {
		t.Fatalf("streams seen = %v, want {0,1}", streams)
	}
	rep := Summarize(rows)
	if len(rep.ConcurrencyCells) != 1 {
		t.Fatalf("concurrency cells = %d, want 1", len(rep.ConcurrencyCells))
	}
	c := rep.ConcurrencyCells[0]
	if c.Concurrency != 2 || c.Requests != 2 || c.Errors != 0 || c.WallS <= 0 || c.AggPrefillTPS <= 0 {
		t.Fatalf("conc cell = %+v, want requests=2 errors=0 wall>0 agg_prefill>0", c)
	}
}

// The default sequential run keeps the legacy row shape: no stream/concurrency
// fields on rows and no concurrency_cells on the report.
func TestSequentialRowsStayLegacyShaped(t *testing.T) {
	srv := httptest.NewServer(&fakeEngine{perTokenDur: time.Millisecond})
	defer srv.Close()
	arm, _ := ParseArm("fak=" + srv.URL + "/v1")
	rows, err := Run(context.Background(), Config{RunID: "seq", Model: "m", Arms: []Arm{arm},
		Reps: 1, ColdSizes: []int{64}, DecodeTokens: 0, Turns: 0})
	if err != nil {
		t.Fatal(err)
	}
	if len(rows) != 1 {
		t.Fatalf("rows = %d, want 1", len(rows))
	}
	b, _ := json.Marshal(rows[0])
	if strings.Contains(string(b), "\"stream\"") || strings.Contains(string(b), "\"concurrency\"") {
		t.Fatalf("sequential row carries concurrency fields: %s", b)
	}
	rep := Summarize(rows)
	if rep.ConcurrencyCells != nil {
		t.Fatalf("sequential report has concurrency cells: %+v", rep.ConcurrencyCells)
	}
}

// fak-test:runtime fast est=1s lane=default
func TestCompareMarksLowSampleCountInconclusive(t *testing.T) {
	cells := []Cell{
		{Arm: "fak", Role: RoleFak, Scenario: ScenarioDecode, Size: 256, N: 1, DecodeP50: 5},
		{Arm: "llama", Role: RoleBaseline, Scenario: ScenarioDecode, Size: 256, N: 1, DecodeP50: 50},
		{Arm: "fak", Role: RoleFak, Scenario: ScenarioCold, Size: 512, N: 2, TTFTP50: 2000},
		{Arm: "llama", Role: RoleBaseline, Scenario: ScenarioCold, Size: 512, N: 5, TTFTP50: 500},
	}
	losses, wins, inc, _ := compareCellsDetailed(cells)
	if len(losses) != 0 || len(wins) != 0 {
		t.Fatalf("N < %d must never emit win/loss: losses=%+v wins=%+v", MinSampleCount, losses, wins)
	}
	if len(inc) != 2 {
		t.Fatalf("inconclusive = %+v, want 2", inc)
	}
	for _, item := range inc {
		if !strings.Contains(item.Reason, "INCONCLUSIVE") {
			t.Fatalf("expected INCONCLUSIVE reason, got %+v", item)
		}
	}
}

// fak-test:runtime fast est=1s lane=default
func TestCompareMarksOverlappingCIsInconclusive(t *testing.T) {
	// High variance causes 95% CIs to overlap even though medians differ by >5%.
	mk := func(arm, role string, vals []float64) []Row {
		var out []Row
		for i, v := range vals {
			out = append(out, Row{
				Schema: Schema, RunID: "ci", Arm: arm, Role: role,
				Scenario: ScenarioDecode, Size: 128, Pos: i % 2, OK: true,
				DecodeTPS: v,
			})
		}
		return out
	}
	rows := append(
		mk("fak", RoleFak, []float64{10, 20, 40}),
		mk("llama", RoleBaseline, []float64{15, 25, 35})...,
	)
	rep := Summarize(rows)
	if len(rep.Losses) != 0 || len(rep.Wins) != 0 {
		t.Fatalf("overlapping CIs must not produce win/loss: losses=%+v wins=%+v", rep.Losses, rep.Wins)
	}
	if len(rep.Inconclusive) != 1 || !strings.Contains(rep.Inconclusive[0].Reason, "INCONCLUSIVE") {
		t.Fatalf("expected 1 overlapping-CI inconclusive entry, got %+v", rep.Inconclusive)
	}
}

// fak-test:runtime fast est=1s lane=default
func TestRelGapUsesRivalDenominatorAndHandlesNonPositive(t *testing.T) {
	// lowerBetter: (fak - rival) / rival
	if got := relGap(1200, 1000, true); got < 0.1999 || got > 0.2001 {
		t.Fatalf("relGap(1200, 1000, lowerBetter) = %v, want 0.20", got)
	}
	// higherBetter: (rival - fak) / rival
	if got := relGap(20, 10, false); got < -1.0001 || got > -0.9999 {
		t.Fatalf("relGap(20, 10, higherBetter) = %v, want -1.0", got)
	}
	// rival <= 0 handled safely without NaN/Inf
	if got := relGap(10, 0, true); got != 1 {
		t.Fatalf("relGap(10, 0, lowerBetter) = %v, want 1", got)
	}
	if got := relGap(0.98, 0, false); got != -1 {
		t.Fatalf("relGap(0.98, 0, higherBetter) = %v, want -1", got)
	}
	if got := relGap(0, 0, false); got != 0 {
		t.Fatalf("relGap(0, 0, higherBetter) = %v, want 0", got)
	}
	if got := relGap(10, -5, false); got != -1 {
		t.Fatalf("relGap(10, -5, higherBetter) = %v, want -1", got)
	}
}

func TestThermalIdleGateAndBelowResolutionAndSameGGUF(t *testing.T) {
	if err := (ThermalIdleGate{MaxTempC: 75, MaxUtilPct: 10}).Check(); err == nil {
		t.Fatal("missing probe must fail closed")
	}
	if err := (ThermalIdleGate{MaxTempC: 75, MaxUtilPct: 10, Probe: func() (float64, float64, bool) { return 80, 2, true }}).Check(); err == nil {
		t.Fatal("hot GPU must fail closed")
	}
	if err := (ThermalIdleGate{MaxTempC: 75, MaxUtilPct: 10, Probe: func() (float64, float64, bool) { return 55, 1, true }}).Check(); err != nil {
		t.Fatalf("settled host failed: %v", err)
	}
	if got := GradeABDelta(10.0, 10.2, 0.5); got != VerdictBelowResolution {
		t.Fatalf("GradeABDelta = %q, want %q", got, VerdictBelowResolution)
	}
	if err := VerifySameGGUFBytes([]ArmGGUFSpec{
		{Arm: "fak", GGUFSHA256: "abc123"},
		{Arm: "ollama", GGUFSHA256: "def456"},
	}); err == nil {
		t.Fatal("mismatched GGUF sha256 must fail closed")
	}
	if err := VerifySameGGUFBytes([]ArmGGUFSpec{
		{Arm: "fak", GGUFSHA256: "ABC123"},
		{Arm: "ollama", GGUFSHA256: "abc123"},
	}); err != nil {
		t.Fatalf("matching GGUF sha256 failed: %v", err)
	}
	toks, err := CountPromptTokensWithTemplate("<|im_start|>{{prompt}}<|im_end|>", []string{"hi", "there"}, func(s string) (int, error) {
		return len(strings.Fields(s)), nil
	})
	if err != nil || toks != 2 {
		t.Fatalf("CountPromptTokensWithTemplate = %d, %v", toks, err)
	}
}
