// Package h2hbench is the engine head-to-head benchmark: the same seeded
// workload replayed against several OpenAI-compatible serving arms (fak serve,
// stock llama-server, vLLM, ollama, ...) on one box, measuring the four numbers
// the inference-engine goal is graded on: TTFT, prefill rate, decode rate, and
// multi-turn prompt-cache reuse.
//
// Every request becomes one Row appended to a JSONL ledger (beside the gateway
// perf ledger) so agents read results back with `fak bench h2h report --json`
// instead of scraping terminal output. Summarize folds the rows per arm and
// scenario; Compare names every cell where a fak arm trails the best rival.
//
// Fairness rules the runner enforces:
//   - Each request opens with a per-(run, arm, conversation) nonce, so one arm
//     can never warm the prompt cache for another when they share an upstream.
//   - Arms are interleaved request by request (order alternates per rep), so
//     thermal and background drift lands on every arm alike.
//   - Rates are computed client-side the same way for every arm; server-reported
//     llama.cpp timings are kept alongside as diagnostics, never mixed in.
package h2hbench

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/timingspan"
)

const (
	// Schema is the per-request ledger row schema.
	Schema = "fak.bench.h2h.v1"
	// ReportSchema is the folded report schema `report --json` emits.
	ReportSchema = "fak.bench.h2h-report.v1"
	// DefaultLedgerRel sits beside perfledger.DefaultLedgerRel.
	DefaultLedgerRel = ".fak/nightrun/bench-h2h.jsonl"

	ScenarioCold      = "cold"      // unique long prompt, short answer: TTFT + prefill
	ScenarioDecode    = "decode"    // short prompt, long answer: decode rate
	ScenarioMultiTurn = "multiturn" // growing conversation: cache reuse + warm TTFT

	RoleFak      = "fak"
	RoleBaseline = "baseline"

	// lossTolerance is the relative gap below which a cell is a tie, not a loss.
	lossTolerance = 0.05

	// MinSampleCount is the minimum number of uncontended samples required on
	// each side before Compare emits a win or loss verdict. Below this floor,
	// comparisons are marked INCONCLUSIVE.
	MinSampleCount = 3

	// WarmTurns is the multiturn cell Size that pools every turn from 2 on.
	// Per-turn cells carry an order bias (whichever arm runs second in a
	// back-to-back pair is measured ~400 ms slower on llama-server, strix3),
	// and arms alternate order per turn, so only the pooled cell is graded.
	WarmTurns = 0
)

// Arm is one serving endpoint under test.
type Arm struct {
	Name    string `json:"name"`
	BaseURL string `json:"base_url"` // OpenAI-compatible root ending in /v1
	Role    string `json:"role"`     // RoleFak or RoleBaseline
	APIKey  string `json:"-"`
}

// ParseArm parses "name=url". An arm whose name starts with "fak" is a fak arm.
func ParseArm(s string) (Arm, error) {
	name, url, ok := strings.Cut(strings.TrimSpace(s), "=")
	name, url = strings.TrimSpace(name), strings.TrimSpace(url)
	if !ok || name == "" || url == "" {
		return Arm{}, fmt.Errorf("arm %q: want name=http://host:port/v1", s)
	}
	role := RoleBaseline
	if strings.HasPrefix(strings.ToLower(name), "fak") {
		role = RoleFak
	}
	return Arm{Name: name, BaseURL: strings.TrimRight(url, "/"), Role: role}, nil
}

// Config is one run's workload.
type Config struct {
	SpeculativeModes  []string // nil preserves a single server-default workload
	speculativeMode   string
	requestedDraftCap *int
	RunID             string
	Host              string
	Model             string
	Arms              []Arm
	ColdSizes         []int // approximate prompt tokens per cold request
	Reps              int
	DecodeTokens      int // max_tokens for the decode scenario; 0 skips it
	Turns             int // multi-turn conversation length; 0 skips it
	SystemTokens      int // multi-turn shared system prefix size
	TurnTokens        int // new user tokens per turn
	AnswerTokens      int // max_tokens for cold and multi-turn answers
	Timeout           time.Duration
	Client            *http.Client
	DisableThink      bool // send chat_template_kwargs.enable_thinking=false
	Progress          io.Writer
	Sink              func(Row) error
	ConversationsN    int // multi-turn conversations per arm (default Reps)
	// SlotsURL is a llama-server /slots endpoint on the shared upstream. When
	// set, each row records how many slots OTHER clients held around it, so a
	// reading taken under foreign load is flagged and kept out of the medians.
	SlotsURL string
	// GPUBusyPath is an amdgpu gpu_busy_percent file. When set, the GPU is
	// sampled just before each request: a GPU already busy means another
	// process (a second server, a tuning run) shares the device, which /slots
	// cannot see.
	GPUBusyPath string
	// Concurrency is the number of in-flight client streams that replay the
	// full scenario sequence simultaneously (1 = sequential default, legacy
	// row shape). Each stream gets its own seeds and nonces so streams never
	// warm each other's prompt caches; rows carry stream/concurrency tags and
	// Summarize folds per-(concurrency, scenario) aggregate cells.
	Concurrency int
}

// gpuBusyContended is the idle-GPU busy percentage above which a reading is
// treated as shared with a foreign process.
const gpuBusyContended = 20

// GPUBusyAuto returns the first amdgpu gpu_busy_percent file on this host, or "".
func GPUBusyAuto() string {
	m, _ := filepath.Glob("/sys/class/drm/card*/device/gpu_busy_percent")
	if len(m) == 0 {
		return ""
	}
	sort.Strings(m)
	return m[0]
}

// gpuBusySettle bounds how long gpuBusy waits for the device to go idle. The
// amdgpu counter decays with a ~1 s half-life after our own previous request
// (measured on strix3: 74% -> under 20% in ~1.3 s), so a busy reading that
// survives this window is foreign load, not our own tail.
var gpuBusySettle = 3 * time.Second

// gpuBusy waits for the device to settle below gpuBusyContended and returns the
// lowest busy percentage seen, or -1 when the counter is unreadable.
func gpuBusy(path string) int {
	if path == "" {
		return -1
	}
	low := -1
	deadline := time.Now().Add(gpuBusySettle)
	for {
		b, err := os.ReadFile(path)
		if err != nil {
			return -1
		}
		v, err := strconv.Atoi(strings.TrimSpace(string(b)))
		if err != nil {
			return -1
		}
		if low < 0 || v < low {
			low = v
		}
		if low < gpuBusyContended || time.Now().After(deadline) {
			return low
		}
		time.Sleep(100 * time.Millisecond)
	}
}

// ServerTimings is llama.cpp's own per-request accounting, when the arm returns it.
type ServerTimings struct {
	CacheN             int     `json:"cache_n"`
	PromptN            int     `json:"prompt_n"`
	PromptMS           float64 `json:"prompt_ms"`
	PromptPerSecond    float64 `json:"prompt_per_second"`
	PredictedN         int     `json:"predicted_n"`
	PredictedMS        float64 `json:"predicted_ms"`
	PredictedPerSecond float64 `json:"predicted_per_second"`
	DraftN             int     `json:"draft_n,omitempty"`
	DraftAccepted      int     `json:"draft_n_accepted,omitempty"`
	draftPresent       bool
	acceptedPresent    bool
}

// Row is one measured request.
type Row struct {
	RequestedSpeculation string `json:"requested_speculation,omitempty"`
	RequestedDraftCap    *int   `json:"requested_draft_cap,omitempty"`
	SpeculationEvidence  string `json:"speculation_evidence"`
	SpeculativeHeader    string `json:"speculative_header,omitempty"`
	SpeculativeTrailer   string `json:"speculative_trailer,omitempty"`
	SpeculativeDowngrade string `json:"speculative_downgrade,omitempty"`
	Schema               string `json:"schema"`
	RunID                string `json:"run_id"`
	UnixMS               int64  `json:"unix_ms"`
	Host                 string `json:"host,omitempty"`
	Model                string `json:"model"`
	Arm                  string `json:"arm"`
	Role                 string `json:"role"`
	Scenario             string `json:"scenario"`
	Size                 int    `json:"size"` // cold: target prompt tokens; decode: max tokens; multiturn: turn number
	Rep                  int    `json:"rep"`
	// Pos is this request's place in its back-to-back group of arms. On
	// llama-server the second request of a pair measured ~400 ms slower on warm
	// multi-turn TTFT regardless of arm (strix3), so the fold balances by Pos.
	Pos int `json:"pos"`
	// Stream is the in-flight stream index when Concurrency > 1; both fields
	// are omitted on sequential runs so legacy ledgers stay byte-compatible.
	Stream           int     `json:"stream,omitempty"`
	Concurrency      int     `json:"concurrency,omitempty"`
	OK               bool    `json:"ok"`
	Error            string  `json:"error,omitempty"`
	PromptTokens     int     `json:"prompt_tokens"`
	CachedTokens     int     `json:"cached_tokens"`
	CompletionTokens int     `json:"completion_tokens"`
	TTFTMS           float64 `json:"ttft_ms"`
	// TTFTAnyMS is the first streamed delta of any kind (answer or reasoning). It
	// equals TTFTMS and is named explicitly so it is never read as the visible TTFT.
	TTFTAnyMS float64 `json:"ttft_any_ms,omitempty"`
	// TTFTVisibleMS is the first delta carrying Delta.Content, the user-visible
	// answer text. A reasoning-only prefix does not count. Zero with
	// TTFTVisibleUnmeasured set means no visible delta arrived.
	TTFTVisibleMS         float64 `json:"ttft_visible_ms,omitempty"`
	TTFTVisibleUnmeasured string  `json:"ttft_visible_unmeasured,omitempty"`
	// AdmissionWaitMS is client time from request send to response headers. It
	// includes any server-side admission queue and is reported apart from
	// PrefillTPS, which is the server prefill clock alone.
	AdmissionWaitMS float64 `json:"admission_wait_ms,omitempty"`
	E2EMS           float64 `json:"e2e_ms"`
	// PrefillTPS is uncached prompt tokens per second of the server's own prefill
	// clock (prefill_start..prefill_end). It is 0 when the arm reported no such
	// clock; client TTFT never stands in, because it also holds HTTP and any
	// reasoning decode. PrefillUnmeasured then says why the rate is absent.
	PrefillTPS float64 `json:"prefill_tps"`
	// PrefillSpan names the clock behind PrefillTPS; empty when no prefill clock was reported.
	PrefillSpan string `json:"prefill_span,omitempty"`
	// PrefillUnmeasured is "no_server_prefill_clock" on a served row with prompt
	// tokens but no prefill clock; empty when PrefillTPS was measured.
	PrefillUnmeasured string `json:"prefill_unmeasured,omitempty"`
	// DecodeTPS is (predicted_n - 1) over the server's decode clock
	// (prefill_end..last_token). Client E2E-minus-TTFT is never used: it would
	// count reasoning tokens against a client-side boundary.
	DecodeTPS float64 `json:"decode_tps"`
	// DecodeSpan names the clock behind DecodeTPS; empty when no decode clock was reported.
	DecodeSpan string `json:"decode_span,omitempty"`
	// DecodeUnmeasured is "no_server_decode_clock" on a served row with more than
	// one completion token but no decode clock; empty when DecodeTPS was measured.
	DecodeUnmeasured string  `json:"decode_unmeasured,omitempty"`
	CacheRatio       float64 `json:"cache_ratio"` // cached / prompt
	// BusySlots is the most upstream slots other clients held just before or
	// just after this request (nil = not probed). >0 marks a contended reading.
	BusySlots *int `json:"busy_slots,omitempty"`
	// GPUBusyPct is the device's busy percentage just before the request was
	// sent (nil = not probed); >= gpuBusyContended marks a contended reading.
	GPUBusyPct *int           `json:"gpu_busy_pct,omitempty"`
	Server     *ServerTimings `json:"server,omitempty"`
}

// Contended reports whether another client shared the upstream with this request.
func (r Row) Contended() bool {
	return (r.BusySlots != nil && *r.BusySlots > 0) || (r.GPUBusyPct != nil && *r.GPUBusyPct >= gpuBusyContended)
}

// busySlots counts processing slots on a llama-server /slots endpoint; -1 = unknown.
func busySlots(ctx context.Context, client *http.Client, url string) int {
	if url == "" {
		return -1
	}
	rctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(rctx, http.MethodGet, url, nil)
	if err != nil {
		return -1
	}
	resp, err := client.Do(req)
	if err != nil {
		return -1
	}
	defer resp.Body.Close()
	var slots []struct {
		IsProcessing bool `json:"is_processing"`
	}
	if resp.StatusCode/100 != 2 || json.NewDecoder(resp.Body).Decode(&slots) != nil {
		return -1
	}
	n := 0
	for _, s := range slots {
		if s.IsProcessing {
			n++
		}
	}
	return n
}

type message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// words is a fixed vocabulary of common single-token English words, so a
// prompt of N words is close to N tokens on every BPE tokenizer in use.
var words = strings.Fields(`the of and to in is that it for on with as was at by be this from or have an are not
but had his they you were her she which all their there been one would will we can more when if out so up
said what about into than them only other new some could time these two may then first any like now my
such make over our even most made after also did many before must through back years where much your way
well down should because each just those people how too little state good very world still own see men
work long here get both between life being under never day same another know while last might us great
old year off come since against go came right used take three states himself few house use during
without again place around however home small found thought went say part once general high upon school
every point form number end system order level case water give fact group play stand increase early
course change help line city put close need report table value cache token model serve engine decode`)

// filler returns about n words of seeded text.
func filler(r *rand.Rand, n int) string {
	var b strings.Builder
	for i := 0; i < n; i++ {
		if i > 0 {
			if i%16 == 0 {
				b.WriteString(".\n")
			} else {
				b.WriteByte(' ')
			}
		}
		b.WriteString(words[r.Intn(len(words))])
	}
	b.WriteByte('.')
	return b.String()
}

// nonce makes each conversation's prefix unique to (run, arm, conversation).
func nonce(runID, arm, tag string) string {
	return fmt.Sprintf("[h2h run=%s arm=%s conv=%s]\n", runID, arm, tag)
}

// Run replays the workload across every arm and hands each row to cfg.Sink.
func Run(ctx context.Context, cfg Config) ([]Row, error) {
	if len(cfg.SpeculativeModes) > 0 {
		modes, err := ParseSpeculativeModes(strings.Join(cfg.SpeculativeModes, ","))
		if err != nil {
			return nil, err
		}
		var rows []Row
		for _, mode := range modes {
			next := cfg
			next.SpeculativeModes = nil
			next.speculativeMode = mode
			if mode != "server-default" {
				n, _ := strconv.Atoi(mode)
				next.requestedDraftCap = &n
			}
			part, err := Run(ctx, next)
			rows = append(rows, part...)
			if err != nil {
				return rows, err
			}
		}
		return rows, nil
	}
	if len(cfg.Arms) == 0 {
		return nil, errors.New("h2hbench: no arms")
	}
	if cfg.Reps <= 0 {
		cfg.Reps = 1
	}
	if cfg.AnswerTokens <= 0 {
		cfg.AnswerTokens = 16
	}
	if cfg.Timeout <= 0 {
		cfg.Timeout = 10 * time.Minute
	}
	if cfg.Client == nil {
		cfg.Client = &http.Client{}
	}
	if cfg.Concurrency <= 0 {
		cfg.Concurrency = 1
	}
	if cfg.ConversationsN <= 0 {
		cfg.ConversationsN = cfg.Reps
	}
	var rows []Row
	var mu sync.Mutex
	emit := func(r Row) error {
		mu.Lock()
		defer mu.Unlock()
		rows = append(rows, r)
		if cfg.Progress != nil {
			status := "ok"
			if !r.OK {
				status = "ERR " + r.Error
			}
			fmt.Fprintf(cfg.Progress, "%-9s %-10s size=%-6d rep=%d prompt=%-6d cached=%-6d ttft=%8.1fms prefill=%7.1ft/s decode=%6.2ft/s %s\n",
				r.Scenario, r.Arm, r.Size, r.Rep, r.PromptTokens, r.CachedTokens, r.TTFTMS, r.PrefillTPS, r.DecodeTPS, status)
		}
		if cfg.Sink != nil {
			return cfg.Sink(r)
		}
		return nil
	}
	// Rotate, don't reverse: with three or more arms a reversal pins the middle
	// arm to the middle slot forever, and Pos matters (see Row.Pos).
	order := func(rep int) []Arm {
		n := len(cfg.Arms)
		arms := make([]Arm, n)
		for i := range arms {
			arms[i] = cfg.Arms[(i+rep)%n]
		}
		return arms
	}
	base := func(arm Arm, scenario string, size, rep, stream int) Row {
		r := Row{Schema: Schema, RunID: cfg.RunID, Host: cfg.Host, Model: cfg.Model,
			Arm: arm.Name, Role: arm.Role, Scenario: scenario, Size: size, Rep: rep,
			RequestedSpeculation: cfg.speculativeMode, RequestedDraftCap: cfg.requestedDraftCap, SpeculationEvidence: "unknown"}
		if cfg.Concurrency > 1 {
			r.Stream, r.Concurrency = stream, cfg.Concurrency
		}
		return r
	}

	// runSequence replays the full scenario workload once. stream < cfg.Concurrency
	// indexes an in-flight stream; with Concurrency == 1 it is the legacy
	// sequential run (identical seeds, nonces, and row shape).
	runSequence := func(stream int) error {
		// Stream-scoped seeds and nonces: streams never share filler text or
		// cache nonces, so one stream cannot warm another's prompt cache.
		seed := func(base int64) int64 { return base + int64(stream)*10_000_000 }
		nonceID := func(id string) string {
			if cfg.Concurrency <= 1 {
				return id
			}
			return fmt.Sprintf("s%d-%s", stream, id)
		}
		// Cold prefill: identical seeded body per (size, rep), unique nonce per arm.
		for _, size := range cfg.ColdSizes {
			for rep := 0; rep < cfg.Reps; rep++ {
				body := filler(rand.New(rand.NewSource(seed(int64(size*1000+rep)))), size)
				for pos, arm := range order(rep) {
					if err := ctx.Err(); err != nil {
						return err
					}
					msgs := []message{{Role: "user", Content: nonce(speculativeNonceID(cfg), arm.Name, nonceID(fmt.Sprintf("cold-%d-%d", size, rep))) + body +
						"\n\nIn one short sentence, what is the most frequent word above?"}}
					r := base(arm, ScenarioCold, size, rep, stream)
					r.Pos = pos
					if _, err := measure(ctx, cfg, arm, msgs, cfg.AnswerTokens, &r); err != nil {
						r.Error = err.Error()
					}
					if err := emit(r); err != nil {
						return err
					}
				}
			}
		}

		// Decode: short prompt, long answer.
		if cfg.DecodeTokens > 0 {
			for rep := 0; rep < cfg.Reps; rep++ {
				for pos, arm := range order(rep) {
					if err := ctx.Err(); err != nil {
						return err
					}
					msgs := []message{{Role: "user", Content: nonce(speculativeNonceID(cfg), arm.Name, nonceID(fmt.Sprintf("decode-%d", rep))) +
						"Write the integers from 1 to 1000 in English words, separated by commas. Do not stop early."}}
					r := base(arm, ScenarioDecode, cfg.DecodeTokens, rep, stream)
					r.Pos = pos
					if _, err := measure(ctx, cfg, arm, msgs, cfg.DecodeTokens, &r); err != nil {
						r.Error = err.Error()
					}
					if err := emit(r); err != nil {
						return err
					}
				}
			}
		}

		// Multi-turn: one conversation per arm per rep, turns interleaved across arms
		// so every arm's turn t runs back to back.
		if cfg.Turns > 0 {
			for conv := 0; conv < cfg.ConversationsN; conv++ {
				r0 := rand.New(rand.NewSource(seed(int64(7_000_000 + conv))))
				system := filler(r0, cfg.SystemTokens)
				turnText := make([]string, cfg.Turns)
				for t := range turnText {
					turnText[t] = filler(r0, cfg.TurnTokens)
				}
				hist := map[string][]message{}
				for _, arm := range cfg.Arms {
					hist[arm.Name] = []message{{Role: "system", Content: nonce(speculativeNonceID(cfg), arm.Name, nonceID(fmt.Sprintf("mt-%d", conv))) +
						"You are a terse assistant. Reference material follows.\n" + system}}
				}
				for t := 0; t < cfg.Turns; t++ {
					for pos, arm := range order(conv + t) {
						if err := ctx.Err(); err != nil {
							return err
						}
						h := append(hist[arm.Name], message{Role: "user", Content: fmt.Sprintf("Turn %d notes:\n%s\nReply with one short sentence.", t+1, turnText[t])})
						r := base(arm, ScenarioMultiTurn, t+1, conv, stream)
						r.Pos = pos
						answer, err := measure(ctx, cfg, arm, h, cfg.AnswerTokens, &r)
						if err != nil {
							r.Error = err.Error()
							answer = "ok."
						}
						if strings.TrimSpace(answer) == "" {
							answer = "ok."
						}
						hist[arm.Name] = append(h, message{Role: "assistant", Content: answer})
						if err := emit(r); err != nil {
							return err
						}
					}
				}
			}
		}
		return nil
	}

	if cfg.Concurrency > 1 {
		errs := make([]error, cfg.Concurrency)
		var wg sync.WaitGroup
		for s := 0; s < cfg.Concurrency; s++ {
			wg.Add(1)
			go func(s int) {
				defer wg.Done()
				errs[s] = runSequence(s)
			}(s)
		}
		wg.Wait()
		for _, err := range errs {
			if err != nil {
				return rows, err
			}
		}
		return rows, nil
	}
	if err := runSequence(0); err != nil {
		return rows, err
	}
	return rows, nil
}

// measure sends one streaming chat request and fills r. It returns the answer text.
func measure(ctx context.Context, cfg Config, arm Arm, msgs []message, maxTokens int, r *Row) (string, error) {
	// GPU settle first, so the previous request's slot has been released too.
	if g := gpuBusy(cfg.GPUBusyPath); g >= 0 {
		r.GPUBusyPct = &g
	}
	before := busySlots(ctx, cfg.Client, cfg.SlotsURL)
	// Mid-stream, our own request holds exactly one slot: anything above that
	// is another client. Probing at the first token avoids the release race an
	// after-the-fact probe has.
	during := make(chan int, 1)
	fired := false
	onFirst := func() {
		fired = true
		go func() { during <- busySlots(ctx, cfg.Client, cfg.SlotsURL) - 1 }()
	}
	answer, err := measureOnce(ctx, cfg, arm, msgs, maxTokens, r, onFirst)
	if before >= 0 {
		busy := before
		if fired {
			select {
			case d := <-during:
				busy = max(busy, d)
			case <-time.After(5 * time.Second):
			}
		}
		r.BusySlots = &busy
	}
	return answer, err
}

func measureOnce(ctx context.Context, cfg Config, arm Arm, msgs []message, maxTokens int, r *Row, onFirst func()) (string, error) {
	r.UnixMS = time.Now().UnixMilli()
	payload := map[string]any{
		"model":          cfg.Model,
		"messages":       msgs,
		"max_tokens":     maxTokens,
		"temperature":    0,
		"stream":         true,
		"stream_options": map[string]bool{"include_usage": true},
	}
	if cfg.requestedDraftCap != nil {
		payload["speculative.n_max"] = *cfg.requestedDraftCap
	}
	if cfg.DisableThink {
		payload["chat_template_kwargs"] = map[string]bool{"enable_thinking": false}
	}
	body, err := json.Marshal(payload)
	if err != nil {
		return "", err
	}
	rctx, cancel := context.WithTimeout(ctx, cfg.Timeout)
	defer cancel()
	req, err := http.NewRequestWithContext(rctx, http.MethodPost, arm.BaseURL+"/chat/completions", bytes.NewReader(body))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	if arm.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+arm.APIKey)
	}
	start := time.Now()
	resp, err := cfg.Client.Do(req)
	headersAt := time.Now()
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	r.SpeculativeHeader = resp.Header.Get("X-Fak-Speculative")
	defer func() {
		r.SpeculativeTrailer = resp.Trailer.Get("X-Fak-Speculative")
		r.SpeculativeDowngrade = resp.Trailer.Get("X-Fak-Speculative-Downgrade")
		if r.SpeculativeDowngrade == "" {
			r.SpeculativeDowngrade = resp.Header.Get("X-Fak-Speculative-Downgrade")
		}
		r.SpeculationEvidence = "unknown"
		if r.SpeculativeHeader != "" || r.SpeculativeTrailer != "" {
			r.SpeculationEvidence = "route-reported"
		}
		if r.SpeculativeDowngrade != "" {
			r.SpeculationEvidence = "downgraded"
		}
		if r.Server != nil && r.Server.draftPresent && r.Server.acceptedPresent && r.Server.DraftN > 0 && r.Server.DraftAccepted >= 0 && r.Server.DraftAccepted <= r.Server.DraftN {
			r.SpeculationEvidence = "draft-observed"
		}
	}()
	if resp.StatusCode/100 != 2 {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return "", fmt.Errorf("http %d: %s", resp.StatusCode, strings.TrimSpace(string(b)))
	}
	var first, firstVisible, end time.Time
	var answer strings.Builder
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 0, 64<<10), 4<<20)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		data, ok := strings.CutPrefix(line, "data:")
		if !ok {
			continue
		}
		data = strings.TrimSpace(data)
		if data == "[DONE]" {
			// Stop the request clock before draining response trailers.
			end = time.Now()
			if _, err := io.Copy(io.Discard, resp.Body); err != nil {
				return answer.String(), err
			}
			break
		}
		var ch struct {
			Choices []struct {
				Delta struct {
					Content          string `json:"content"`
					ReasoningContent string `json:"reasoning_content"`
					Reasoning        string `json:"reasoning"`
				} `json:"delta"`
			} `json:"choices"`
			Usage *struct {
				PromptTokens        int `json:"prompt_tokens"`
				CompletionTokens    int `json:"completion_tokens"`
				PromptTokensDetails *struct {
					CachedTokens int `json:"cached_tokens"`
				} `json:"prompt_tokens_details"`
			} `json:"usage"`
			Timings *ServerTimings `json:"timings"`
		}
		if json.Unmarshal([]byte(data), &ch) != nil {
			continue
		}
		for _, c := range ch.Choices {
			if c.Delta.Content != "" && firstVisible.IsZero() {
				firstVisible = time.Now()
			}
			if c.Delta.Content == "" && c.Delta.ReasoningContent == "" && c.Delta.Reasoning == "" {
				continue
			}
			if first.IsZero() {
				first = time.Now()
				if onFirst != nil {
					onFirst()
				}
			}
			answer.WriteString(c.Delta.Content)
		}
		if u := ch.Usage; u != nil {
			r.PromptTokens = u.PromptTokens
			r.CompletionTokens = u.CompletionTokens
			if u.PromptTokensDetails != nil {
				r.CachedTokens = u.PromptTokensDetails.CachedTokens
			}
		}
		if ch.Timings != nil {
			r.Server = ch.Timings
		}
	}
	if err := sc.Err(); err != nil {
		return answer.String(), err
	}
	if end.IsZero() {
		end = time.Now()
	}
	r.E2EMS = ms(end.Sub(start))
	if first.IsZero() {
		return answer.String(), errors.New("no output tokens streamed")
	}
	r.TTFTMS = ms(first.Sub(start))
	r.TTFTAnyMS = r.TTFTMS
	r.AdmissionWaitMS = ms(headersAt.Sub(start))
	if firstVisible.IsZero() {
		r.TTFTVisibleUnmeasured = "no_visible_delta"
	} else {
		r.TTFTVisibleMS = ms(firstVisible.Sub(start))
	}
	// An arm that streams no usage leaves CompletionTokens unknown (0), so no
	// decode rate is derived: an SSE delta is not a token.
	if r.Server != nil && r.CachedTokens == 0 && r.Server.CacheN > 0 {
		r.CachedTokens = r.Server.CacheN
	}
	deriveRates(r)
	r.OK = true
	return answer.String(), nil
}

// deriveRates folds the rates a row reports. PrefillTPS needs a prefill clock:
// client TTFT also carries HTTP and any reasoning decode, so it never stands in.
func deriveRates(r *Row) {
	if r.PromptTokens > 0 {
		r.CacheRatio = float64(r.CachedTokens) / float64(r.PromptTokens)
	}
	r.PrefillTPS, r.PrefillSpan, r.PrefillUnmeasured = 0, "", ""
	if r.Server != nil && r.Server.PromptMS > 0 && r.Server.PromptN > 0 {
		r.PrefillTPS = float64(r.Server.PromptN) / (r.Server.PromptMS / 1000)
		r.PrefillSpan = timingspan.PromptSpan.String()
	} else if r.PromptTokens > 0 {
		r.PrefillUnmeasured = "no_server_prefill_clock"
	}
	r.DecodeTPS, r.DecodeSpan, r.DecodeUnmeasured = 0, "", ""
	if r.Server != nil && r.Server.PredictedMS > 0 && r.Server.PredictedN > 1 {
		r.DecodeTPS = float64(r.Server.PredictedN-1) / (r.Server.PredictedMS / 1000)
		r.DecodeSpan = timingspan.DecodeSpan.String()
	} else if r.CompletionTokens > 1 {
		r.DecodeUnmeasured = "no_server_decode_clock"
	}
}

// Metric is one rate and the span its clock covered.
type Metric struct {
	Value float64
	Span  timingspan.Span
}

// RatioOf forms num/den only when both were timed over the same span.
func RatioOf(num, den Metric) (float64, error) {
	if err := timingspan.RequireSameSpan(num.Span, den.Span); err != nil {
		return 0, err
	}
	if den.Value == 0 {
		return 0, errors.New("ratio: zero denominator")
	}
	return num.Value / den.Value, nil
}

func ms(d time.Duration) float64 { return float64(d.Microseconds()) / 1000 }

// Cell is one (arm, scenario, size) fold.
type Cell struct {
	RequestedSpeculation string  `json:"requested_speculation,omitempty"`
	Concurrency          int     `json:"concurrency,omitempty"` // >1 only on concurrent runs
	DraftObserved        int     `json:"draft_observed"`
	SpeculationUnknown   int     `json:"speculation_unknown"`
	Arm                  string  `json:"arm"`
	Role                 string  `json:"role"`
	Scenario             string  `json:"scenario"`
	Size                 int     `json:"size"`
	N                    int     `json:"n"`
	Errors               int     `json:"errors"`
	Contended            int     `json:"contended"` // rows dropped: another client shared the upstream
	PromptTokens         int     `json:"prompt_tokens_p50"`
	TTFTP50              float64 `json:"ttft_ms_p50"`
	TTFTP90              float64 `json:"ttft_ms_p90"`
	PrefillP50           float64 `json:"prefill_tps_p50"`
	// PrefillSpan is the clock every PrefillP50 sample timed; "mixed" when the
	// samples disagree, and empty when no row reported a prefill clock.
	PrefillSpan string `json:"prefill_span,omitempty"`
	// PrefillDropped counts measured rows that carried no server prefill clock,
	// so they contribute no prefill rate. Their absence is surfaced, not silent.
	PrefillDropped int `json:"prefill_dropped,omitempty"`
	// DecodeSpan is the clock every DecodeP50 sample timed; "mixed" when the samples disagree.
	DecodeSpan string `json:"decode_span,omitempty"`
	// DecodeDropped counts rows with completion tokens but no server decode clock.
	DecodeDropped int     `json:"decode_dropped,omitempty"`
	DecodeP50     float64 `json:"decode_tps_p50"`
	CacheRatio    float64 `json:"cache_ratio_mean"`
	// 95% confidence interval bounds computed from uncontended samples when N >= MinSampleCount.
	TTFTCI95Low     float64 `json:"ttft_ci95_low,omitempty"`
	TTFTCI95High    float64 `json:"ttft_ci95_high,omitempty"`
	PrefillCI95Low  float64 `json:"prefill_ci95_low,omitempty"`
	PrefillCI95High float64 `json:"prefill_ci95_high,omitempty"`
	DecodeCI95Low   float64 `json:"decode_ci95_low,omitempty"`
	DecodeCI95High  float64 `json:"decode_ci95_high,omitempty"`
	CacheCI95Low    float64 `json:"cache_ci95_low,omitempty"`
	CacheCI95High   float64 `json:"cache_ci95_high,omitempty"`
}

// Loss is one cell where a fak arm trails the best rival by more than lossTolerance.
type Loss struct {
	RequestedSpeculation string  `json:"requested_speculation,omitempty"`
	Scenario             string  `json:"scenario"`
	Size                 int     `json:"size"`
	Metric               string  `json:"metric"`
	FakArm               string  `json:"fak_arm"`
	FakValue             float64 `json:"fak_value"`
	Rival                string  `json:"rival"`
	RivalVal             float64 `json:"rival_value"`
	// Gap is how far fak trails, as a fraction of the rival value: 0.25 = fak is 25% worse.
	Gap float64 `json:"gap"`
}

// Inconclusive records a fak-vs-rival comparison withheld from wins/losses
// because sample count is below MinSampleCount or confidence intervals overlap.
type Inconclusive struct {
	RequestedSpeculation string  `json:"requested_speculation,omitempty"`
	Scenario             string  `json:"scenario"`
	Size                 int     `json:"size"`
	Metric               string  `json:"metric"`
	FakArm               string  `json:"fak_arm"`
	FakN                 int     `json:"fak_n"`
	FakValue             float64 `json:"fak_value"`
	Rival                string  `json:"rival"`
	RivalN               int     `json:"rival_n"`
	RivalVal             float64 `json:"rival_value"`
	Reason               string  `json:"reason"`
}

// ConcCell folds one (concurrency, scenario, size) group of a concurrent run:
// aggregate throughput over the group's wall window plus latency percentiles
// across its requests. The wall window runs from the first request's start to
// the last request's end (UnixMS is the request start; end = UnixMS + E2EMS);
// aggregate tok/s is the summed token count over that wall window, which is
// the batching-efficiency curve a concurrency sweep is read from.
type ConcCell struct {
	Concurrency   int     `json:"concurrency"`
	Scenario      string  `json:"scenario"`
	Size          int     `json:"size"`
	Requests      int     `json:"requests"`
	Errors        int     `json:"errors"`
	WallS         float64 `json:"wall_s"`
	SumPrompt     int     `json:"sum_uncached_prompt_tokens"`
	SumDecode     int     `json:"sum_decode_tokens"`
	AggPrefillTPS float64 `json:"aggregate_prefill_tps"`
	AggDecodeTPS  float64 `json:"aggregate_decode_tps"`
	TTFTP50       float64 `json:"ttft_ms_p50"`
	TTFTP90       float64 `json:"ttft_ms_p90"`
	// TTFTVisibleP50/P90 are percentiles of Row.TTFTVisibleMS (answer text only).
	TTFTVisibleP50 float64 `json:"ttft_visible_ms_p50"`
	TTFTVisibleP90 float64 `json:"ttft_visible_ms_p90"`
	// AdmissionWaitP50 is the median Row.AdmissionWaitMS, kept apart from prefill TPS.
	AdmissionWaitP50 float64 `json:"admission_wait_ms_p50"`
	TPOP50           float64 `json:"tpot_ms_p50"`
	TPOTP90          float64 `json:"tpot_ms_p90"`
	// Contended counts rows in the group that shared the upstream (see Row.Contended).
	Contended int `json:"contended"`
	// Grade is a closed vocabulary: errored > contended > single > clean (see gradeConcCell).
	Grade string `json:"grade"`
}

// Report is the folded, agent-readable view of one run.
type Report struct {
	Schema string `json:"schema"`
	RunID  string `json:"run_id"`
	Host   string `json:"host,omitempty"`
	Model  string `json:"model,omitempty"`
	Rows   int    `json:"rows"`
	Cells  []Cell `json:"cells"`
	// ConcurrencyCells is non-empty only when the run used Concurrency > 1.
	ConcurrencyCells []ConcCell     `json:"concurrency_cells,omitempty"`
	Losses           []Loss         `json:"losses"`
	Wins             []Loss         `json:"wins"` // same shape; Gap is how far fak leads
	Inconclusive     []Inconclusive `json:"inconclusive,omitempty"`
	// SpanRefusals names each fak-vs-rival comparison withheld because the two
	// sides timed different declared spans. Legacy cells with no declared span
	// stay comparable.
	SpanRefusals []string `json:"span_refusals,omitempty"`
}

// tCrit95 returns the two-sided 95% Student-t critical value for df = n - 1.
func tCrit95(n int) float64 {
	// Table for df = 2..29 (n = 3..30), then z = 1.96 for n > 30.
	table := map[int]float64{
		2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
		8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160,
		14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
		20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
		26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045,
	}
	df := n - 1
	if df < 2 {
		return 0
	}
	if t, ok := table[df]; ok {
		return t
	}
	return 1.96
}

// ci95 computes the 95% Student-t confidence interval for xs when len(xs) >= MinSampleCount.
func ci95(xs []float64) (low, high float64) {
	n := len(xs)
	if n < MinSampleCount {
		return 0, 0
	}
	var sum float64
	for _, x := range xs {
		sum += x
	}
	mean := sum / float64(n)
	var ss float64
	for _, x := range xs {
		d := x - mean
		ss += d * d
	}
	sd := math.Sqrt(ss / float64(n-1))
	margin := tCrit95(n) * sd / math.Sqrt(float64(n))
	return mean - margin, mean + margin
}

func flattenByPos(byPos map[int][]float64) []float64 {
	var out []float64
	for _, xs := range byPos {
		out = append(out, xs...)
	}
	return out
}

func quantile(xs []float64, q float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	s := append([]float64(nil), xs...)
	sort.Float64s(s)
	i := int(math.Ceil(q*float64(len(s)))) - 1
	if i < 0 {
		i = 0
	}
	return s[i]
}

// balancedMedian is the mean of the per-position medians, so an arm that
// happened to run second more often than first is not graded on that luck.
func balancedMedian(byPos map[int][]float64) float64 {
	var sum float64
	n := 0
	for _, xs := range byPos {
		if len(xs) > 0 {
			sum += quantile(xs, 0.5)
			n++
		}
	}
	if n == 0 {
		return 0
	}
	return sum / float64(n)
}

// Summarize folds rows (already filtered to one run) into a report.
func Summarize(rows []Row) Report {
	rep := Report{Schema: ReportSchema, Rows: len(rows), Losses: []Loss{}, Wins: []Loss{}}
	type key struct {
		arm, scenario, speculation string
		size                       int
		conc                       int
	}
	type acc struct {
		cell                     Cell
		ttft, prompts, caches    []float64
		ttftP, prefillP, decodeP map[int][]float64 // by Pos
		cache                    float64
		prefillSpan              string // clock of the prefill samples; "mixed" when they disagree
		decodeSpan               string // clock of the decode samples; "mixed" when they disagree
	}
	accs := map[key]*acc{}
	var keys []key
	for _, r := range rows {
		if rep.RunID == "" {
			rep.RunID, rep.Host, rep.Model = r.RunID, r.Host, r.Model
		}
		ks := []key{{r.Arm, r.Scenario, r.RequestedSpeculation, r.Size, r.Concurrency}}
		if r.Scenario == ScenarioMultiTurn && r.Size >= 2 {
			ks = append(ks, key{r.Arm, r.Scenario, r.RequestedSpeculation, WarmTurns, r.Concurrency})
		}
		for _, k := range ks {
			a := accs[k]
			if a == nil {
				a = &acc{cell: Cell{Arm: r.Arm, Role: r.Role, Scenario: k.scenario, Size: k.size, RequestedSpeculation: k.speculation, Concurrency: k.conc},
					ttftP: map[int][]float64{}, prefillP: map[int][]float64{}, decodeP: map[int][]float64{}}
				accs[k] = a
				keys = append(keys, k)
			}
			switch {
			case !r.OK:
				a.cell.Errors++
			case r.Contended():
				a.cell.Contended++
			default:
				a.cell.N++
				if r.SpeculationEvidence == "draft-observed" {
					a.cell.DraftObserved++
				} else {
					a.cell.SpeculationUnknown++
				}
				a.ttft = append(a.ttft, r.TTFTMS)
				a.ttftP[r.Pos] = append(a.ttftP[r.Pos], r.TTFTMS)
				a.prompts = append(a.prompts, float64(r.PromptTokens))
				if r.PrefillTPS > 0 {
					a.prefillP[r.Pos] = append(a.prefillP[r.Pos], r.PrefillTPS)
					a.prefillSpan = joinClock(a.prefillSpan, r.PrefillSpan)
				} else if r.PrefillUnmeasured != "" {
					a.cell.PrefillDropped++
				}
				if r.DecodeTPS > 0 {
					a.decodeP[r.Pos] = append(a.decodeP[r.Pos], r.DecodeTPS)
					a.decodeSpan = joinClock(a.decodeSpan, r.DecodeSpan)
				} else if r.DecodeUnmeasured != "" {
					a.cell.DecodeDropped++
				}
				a.cache += r.CacheRatio
				a.caches = append(a.caches, r.CacheRatio)
			}
		}
	}
	sort.SliceStable(keys, func(i, j int) bool {
		if keys[i].scenario != keys[j].scenario {
			return scenarioRank(keys[i].scenario) < scenarioRank(keys[j].scenario)
		}
		if keys[i].size != keys[j].size {
			return keys[i].size < keys[j].size
		}
		if keys[i].conc != keys[j].conc {
			return keys[i].conc < keys[j].conc
		}
		if keys[i].speculation != keys[j].speculation {
			return keys[i].speculation < keys[j].speculation
		}
		return keys[i].arm < keys[j].arm
	})
	for _, k := range keys {
		a := accs[k]
		c := a.cell
		c.TTFTP50, c.TTFTP90 = balancedMedian(a.ttftP), quantile(a.ttft, 0.9)
		c.PrefillP50, c.DecodeP50 = balancedMedian(a.prefillP), balancedMedian(a.decodeP)
		c.PrefillSpan = a.prefillSpan
		c.DecodeSpan = a.decodeSpan
		c.PromptTokens = int(quantile(a.prompts, 0.5))
		if c.N > 0 {
			c.CacheRatio = a.cache / float64(c.N)
		}
		c.TTFTCI95Low, c.TTFTCI95High = ci95(a.ttft)
		c.PrefillCI95Low, c.PrefillCI95High = ci95(flattenByPos(a.prefillP))
		c.DecodeCI95Low, c.DecodeCI95High = ci95(flattenByPos(a.decodeP))
		c.CacheCI95Low, c.CacheCI95High = ci95(a.caches)
		rep.Cells = append(rep.Cells, c)
	}
	rep.Losses, rep.Wins, rep.Inconclusive, rep.SpanRefusals = compareCellsDetailed(rep.Cells)
	rep.ConcurrencyCells = foldConcurrency(rows)
	return rep
}

// foldConcurrency builds the per-(concurrency, scenario, size) aggregate cells
// for concurrent runs; sequential rows (Concurrency <= 1) are skipped.
func foldConcurrency(rows []Row) []ConcCell {
	type ckey struct {
		conc     int
		scenario string
		size     int
	}
	type cacc struct {
		cell                       ConcCell
		start, end                 int64
		ttft, tpot, ttftVis, admit []float64
	}
	caccs := map[ckey]*cacc{}
	var ckeys []ckey
	for _, r := range rows {
		if r.Concurrency <= 1 {
			continue
		}
		k := ckey{r.Concurrency, r.Scenario, r.Size}
		a := caccs[k]
		if a == nil {
			a = &cacc{cell: ConcCell{Concurrency: r.Concurrency, Scenario: r.Scenario, Size: r.Size}}
			caccs[k] = a
			ckeys = append(ckeys, k)
		}
		a.cell.Requests++
		if r.Contended() {
			a.cell.Contended++
		}
		if a.start == 0 || r.UnixMS < a.start {
			a.start = r.UnixMS
		}
		if !r.OK {
			a.cell.Errors++
			continue
		}
		if e := r.UnixMS + int64(r.E2EMS); e > a.end {
			a.end = e
		}
		a.cell.SumPrompt += r.PromptTokens - r.CachedTokens
		if r.CompletionTokens > 1 {
			a.cell.SumDecode += r.CompletionTokens - 1
			if dt := r.E2EMS - r.TTFTMS; dt > 0 {
				a.tpot = append(a.tpot, dt/float64(r.CompletionTokens-1))
			}
		}
		a.ttft = append(a.ttft, r.TTFTMS)
		if r.TTFTVisibleMS > 0 {
			a.ttftVis = append(a.ttftVis, r.TTFTVisibleMS)
		}
		if r.AdmissionWaitMS > 0 {
			a.admit = append(a.admit, r.AdmissionWaitMS)
		}
	}
	if len(ckeys) == 0 {
		return nil
	}
	sort.SliceStable(ckeys, func(i, j int) bool {
		if ckeys[i].conc != ckeys[j].conc {
			return ckeys[i].conc < ckeys[j].conc
		}
		if ckeys[i].scenario != ckeys[j].scenario {
			return scenarioRank(ckeys[i].scenario) < scenarioRank(ckeys[j].scenario)
		}
		return ckeys[i].size < ckeys[j].size
	})
	out := make([]ConcCell, 0, len(ckeys))
	for _, k := range ckeys {
		c := caccs[k].cell
		a := caccs[k]
		if a.end > a.start {
			c.WallS = float64(a.end-a.start) / 1000
			c.AggPrefillTPS = float64(c.SumPrompt) / c.WallS
			c.AggDecodeTPS = float64(c.SumDecode) / c.WallS
		}
		c.TTFTP50, c.TTFTP90 = quantile(a.ttft, 0.5), quantile(a.ttft, 0.9)
		c.TPOP50, c.TPOTP90 = quantile(a.tpot, 0.5), quantile(a.tpot, 0.9)
		c.TTFTVisibleP50, c.TTFTVisibleP90 = quantile(a.ttftVis, 0.5), quantile(a.ttftVis, 0.9)
		c.AdmissionWaitP50 = quantile(a.admit, 0.5)
		c.Grade = gradeConcCell(c)
		out = append(out, c)
	}
	return out
}

func scenarioRank(s string) int {
	switch s {
	case ScenarioCold:
		return 0
	case ScenarioDecode:
		return 1
	case ScenarioMultiTurn:
		return 2
	}
	return 3
}

// Compare pits every fak cell against the best baseline cell of the same
// (scenario, size) on the metrics that scenario is built to measure.
func Compare(cells []Cell) (losses, wins []Loss) {
	losses, wins, _ = compareCells(cells)
	return losses, wins
}

// joinClock folds one row's clock into the clock of a set of samples.
func joinClock(have, next string) string {
	switch {
	case have == "":
		return next
	case have != next:
		return "mixed"
	}
	return have
}

// sameClock refuses a comparison whose two declared spans differ. A side with no
// declaration is a legacy cell and stays comparable, as before spans were recorded.
func sameClock(fakSpan, rivalSpan string) error {
	if fakSpan == "" || rivalSpan == "" {
		return nil
	}
	fs, ferr := timingspan.ParseSpan(fakSpan)
	rs, rerr := timingspan.ParseSpan(rivalSpan)
	if ferr != nil || rerr != nil {
		return fmt.Errorf("clock not a declared span (fak %q, rival %q)", fakSpan, rivalSpan)
	}
	return timingspan.RequireSameSpan(fs, rs)
}

func compareCells(cells []Cell) (losses, wins []Loss, refusals []string) {
	losses, wins, _, refusals = compareCellsDetailed(cells)
	return losses, wins, refusals
}

func compareCellsDetailed(cells []Cell) (losses, wins []Loss, inconclusive []Inconclusive, refusals []string) {
	losses, wins = []Loss{}, []Loss{}
	type sk struct {
		scenario, speculation string
		size                  int
	}
	groups := map[sk][]Cell{}
	var order []sk
	for _, c := range cells {
		k := sk{c.Scenario, c.RequestedSpeculation, c.Size}
		if _, ok := groups[k]; !ok {
			order = append(order, k)
		}
		groups[k] = append(groups[k], c)
	}
	type metric struct {
		name        string
		get         func(Cell) float64
		ci          func(Cell) (float64, float64)
		lowerBetter bool
		span        func(Cell) string // nil when the metric has no declared clock
	}
	for _, k := range order {
		var ms []metric
		switch k.scenario {
		case ScenarioCold:
			ms = []metric{
				{"ttft_ms_p50", func(c Cell) float64 { return c.TTFTP50 }, func(c Cell) (float64, float64) { return c.TTFTCI95Low, c.TTFTCI95High }, true, nil},
				{"prefill_tps_p50", func(c Cell) float64 { return c.PrefillP50 }, func(c Cell) (float64, float64) { return c.PrefillCI95Low, c.PrefillCI95High }, false, func(c Cell) string { return c.PrefillSpan }},
			}
		case ScenarioDecode:
			ms = []metric{
				{"decode_tps_p50", func(c Cell) float64 { return c.DecodeP50 }, func(c Cell) (float64, float64) { return c.DecodeCI95Low, c.DecodeCI95High }, false, func(c Cell) string { return c.DecodeSpan }},
			}
		case ScenarioMultiTurn:
			if k.size != WarmTurns {
				continue
			}
			ms = []metric{
				{"ttft_ms_p50", func(c Cell) float64 { return c.TTFTP50 }, func(c Cell) (float64, float64) { return c.TTFTCI95Low, c.TTFTCI95High }, true, nil},
				{"cache_ratio_mean", func(c Cell) float64 { return c.CacheRatio }, func(c Cell) (float64, float64) { return c.CacheCI95Low, c.CacheCI95High }, false, nil},
			}
		}
		for _, m := range ms {
			var best *Cell
			for i := range groups[k] {
				c := groups[k][i]
				// A zero rate means "not observed"; a zero cache ratio is a real reading.
				if c.Role != RoleBaseline || c.N == 0 || (m.get(c) <= 0 && m.name != "cache_ratio_mean") {
					continue
				}
				if best == nil || better(m.get(c), m.get(*best), m.lowerBetter) {
					cc := c
					best = &cc
				}
			}
			if best == nil {
				continue
			}
			for _, c := range groups[k] {
				if c.Role != RoleFak || c.N == 0 {
					continue
				}
				fv, bv := m.get(c), m.get(*best)
				if m.span != nil {
					if err := sameClock(m.span(c), m.span(*best)); err != nil {
						refusals = append(refusals, fmt.Sprintf("%s %s size=%d %s: %v", k.scenario, c.Arm, k.size, m.name, err))
						continue
					}
				}
				if c.N < MinSampleCount || best.N < MinSampleCount {
					inconclusive = append(inconclusive, Inconclusive{
						RequestedSpeculation: k.speculation, Scenario: k.scenario, Size: k.size, Metric: m.name,
						FakArm: c.Arm, FakN: c.N, FakValue: fv, Rival: best.Arm, RivalN: best.N, RivalVal: bv,
						Reason: fmt.Sprintf("INCONCLUSIVE: insufficient samples (fak n=%d, rival n=%d; need >= %d)", c.N, best.N, MinSampleCount),
					})
					continue
				}
				if m.ci != nil {
					fl, fh := m.ci(c)
					rl, rh := m.ci(*best)
					hasFakCI := fl != 0 || fh != 0
					hasRivalCI := rl != 0 || rh != 0
					if hasFakCI && hasRivalCI && fl <= rh && rl <= fh {
						inconclusive = append(inconclusive, Inconclusive{
							RequestedSpeculation: k.speculation, Scenario: k.scenario, Size: k.size, Metric: m.name,
							FakArm: c.Arm, FakN: c.N, FakValue: fv, Rival: best.Arm, RivalN: best.N, RivalVal: bv,
							Reason: fmt.Sprintf("INCONCLUSIVE: overlapping 95%% CIs (fak [%.2f, %.2f], rival [%.2f, %.2f])", fl, fh, rl, rh),
						})
						continue
					}
				}
				gap := relGap(fv, bv, m.lowerBetter)
				l := Loss{RequestedSpeculation: k.speculation, Scenario: k.scenario, Size: k.size, Metric: m.name, FakArm: c.Arm, FakValue: fv, Rival: best.Arm, RivalVal: bv}
				switch {
				case gap > lossTolerance:
					l.Gap = gap
					losses = append(losses, l)
				case gap < -lossTolerance:
					l.Gap = -gap
					wins = append(wins, l)
				}
			}
		}
	}
	sort.SliceStable(losses, func(i, j int) bool { return losses[i].Gap > losses[j].Gap })
	sort.SliceStable(wins, func(i, j int) bool { return wins[i].Gap > wins[j].Gap })
	return losses, wins, inconclusive, refusals
}

func better(a, b float64, lowerBetter bool) bool {
	if lowerBetter {
		return a < b
	}
	return a > b
}

// relGap is how much worse fak is than the rival, as a fraction of the rival
// value; negative means fak is ahead. Handles rival <= 0 safely without
// dividing by zero.
func relGap(fak, rival float64, lowerBetter bool) float64 {
	if lowerBetter {
		if fak <= 0 {
			return 0
		}
		if rival <= 0 {
			return 1
		}
		return (fak - rival) / rival
	}
	if rival <= 0 {
		if fak > 0 {
			return -1
		}
		return 0
	}
	return (rival - fak) / rival
}

// ReadLedger loads every row from a JSONL ledger, skipping malformed lines.
func ReadLedger(path string) ([]Row, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var rows []Row
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64<<10), 4<<20)
	for sc.Scan() {
		var r Row
		if json.Unmarshal(sc.Bytes(), &r) == nil && r.Schema == Schema {
			rows = append(rows, r)
		}
	}
	return rows, sc.Err()
}

// SelectRun returns the rows of runID, or of the most recent run when runID is "".
func SelectRun(rows []Row, runID string) []Row {
	if runID == "" {
		var lastMS int64
		for _, r := range rows {
			if r.UnixMS >= lastMS {
				lastMS, runID = r.UnixMS, r.RunID
			}
		}
	}
	var out []Row
	for _, r := range rows {
		if r.RunID == runID {
			out = append(out, r)
		}
	}
	return out
}

// Render prints the report as a compact table plus the loss list.
func Render(w io.Writer, rep Report) {
	fmt.Fprintf(w, "h2h run %s  host=%s  model=%s  rows=%d\n\n", rep.RunID, rep.Host, rep.Model, rep.Rows)
	fmt.Fprintf(w, "%-9s %6s %-12s %4s %4s %4s %8s %10s %10s %11s %10s %6s\n", "scenario", "size", "arm", "n", "err", "busy", "prompt", "ttft_p50", "ttft_p90", "prefill t/s", "decode t/s", "cache")
	for _, c := range rep.Cells {
		fmt.Fprintf(w, "%-9s %6s %-12s %4d %4d %4d %8d %10.1f %10.1f %11.1f %10.2f %5.0f%%\n",
			c.Scenario, sizeLabel(c.Scenario, c.Size), c.Arm+requestedModeLabel(c.RequestedSpeculation), c.N, c.Errors, c.Contended, c.PromptTokens, c.TTFTP50, c.TTFTP90, c.PrefillP50, c.DecodeP50, 100*c.CacheRatio)
	}
	fmt.Fprintf(w, "\nwhere fak loses (gap > %.0f%%):\n", 100*lossTolerance)
	if len(rep.Losses) == 0 {
		fmt.Fprintln(w, "  none")
	}
	for _, l := range rep.Losses {
		fmt.Fprintf(w, "  %-9s size=%-6s %-16s %s=%.2f vs %s=%.2f  (fak %.0f%% behind)\n", l.Scenario, sizeLabel(l.Scenario, l.Size), l.Metric+requestedModeLabel(l.RequestedSpeculation), l.FakArm, l.FakValue, l.Rival, l.RivalVal, 100*l.Gap)
	}
	if len(rep.Wins) > 0 {
		fmt.Fprintln(w, "where fak leads:")
		for _, l := range rep.Wins {
			fmt.Fprintf(w, "  %-9s size=%-6s %-16s %s=%.2f vs %s=%.2f  (fak %.0f%% ahead)\n", l.Scenario, sizeLabel(l.Scenario, l.Size), l.Metric+requestedModeLabel(l.RequestedSpeculation), l.FakArm, l.FakValue, l.Rival, l.RivalVal, 100*l.Gap)
		}
	}
	if len(rep.Inconclusive) > 0 {
		fmt.Fprintln(w, "inconclusive:")
		for _, inc := range rep.Inconclusive {
			fmt.Fprintf(w, "  %-9s size=%-6s %-16s %s=%.2f(n=%d) vs %s=%.2f(n=%d)  (%s)\n", inc.Scenario, sizeLabel(inc.Scenario, inc.Size), inc.Metric+requestedModeLabel(inc.RequestedSpeculation), inc.FakArm, inc.FakValue, inc.FakN, inc.Rival, inc.RivalVal, inc.RivalN, inc.Reason)
		}
	}
}

func sizeLabel(scenario string, size int) string {
	if scenario == ScenarioMultiTurn && size == WarmTurns {
		return "warm"
	}
	return strconv.Itoa(size)
}

func requestedModeLabel(mode string) string {
	if mode == "" {
		return ""
	}
	return "[requested=" + mode + "]"
}

// VerdictBelowResolution is emitted when an A/B difference lies within the noise floor.
const VerdictBelowResolution = "below resolution"

// ThermalIdleGate enforces a fail-closed thermal and host-utilization settle
// check before benchmark measurement begins.
type ThermalIdleGate struct {
	MaxTempC   float64
	MaxUtilPct float64
	Probe      func() (tempC, utilPct float64, ok bool)
}

// Check fails closed if the probe is missing, fails, or reports temperature or
// utilization above the configured settle thresholds.
func (g ThermalIdleGate) Check() error {
	if g.Probe == nil {
		return errors.New("h2hbench: thermal/idle gate probe unavailable")
	}
	tempC, utilPct, ok := g.Probe()
	if !ok {
		return errors.New("h2hbench: thermal/idle probe failed")
	}
	if g.MaxTempC > 0 && tempC > g.MaxTempC {
		return fmt.Errorf("h2hbench: temperature %.1fC exceeds settle ceiling %.1fC", tempC, g.MaxTempC)
	}
	if g.MaxUtilPct > 0 && utilPct > g.MaxUtilPct {
		return fmt.Errorf("h2hbench: utilization %.1f%% exceeds settle ceiling %.1f%%", utilPct, g.MaxUtilPct)
	}
	return nil
}

// GradeABDelta classifies a paired A/B difference, returning VerdictBelowResolution
// when |a - b| does not exceed noiseFloor.
func GradeABDelta(a, b, noiseFloor float64) string {
	if math.Abs(a-b) <= noiseFloor {
		return VerdictBelowResolution
	}
	if a < b {
		return "a_lower"
	}
	return "b_lower"
}

// ArmGGUFSpec binds a benchmark arm to the exact GGUF byte digest and chat template
// it is required to serve.
type ArmGGUFSpec struct {
	Arm          string
	GGUFSHA256   string
	ChatTemplate string
}

// VerifySameGGUFBytes fails closed unless every arm declares a non-empty,
// identical GGUF SHA-256 digest.
func VerifySameGGUFBytes(arms []ArmGGUFSpec) error {
	if len(arms) == 0 {
		return errors.New("h2hbench: no arms supplied for GGUF digest verification")
	}
	want := strings.ToLower(strings.TrimSpace(arms[0].GGUFSHA256))
	if want == "" {
		return fmt.Errorf("h2hbench: arm %q missing GGUF sha256", arms[0].Arm)
	}
	for _, a := range arms[1:] {
		got := strings.ToLower(strings.TrimSpace(a.GGUFSHA256))
		if got == "" {
			return fmt.Errorf("h2hbench: arm %q missing GGUF sha256", a.Arm)
		}
		if got != want {
			return fmt.Errorf("h2hbench: arm %q GGUF sha256 %s != %s", a.Arm, got, want)
		}
	}
	return nil
}

// CountPromptTokensWithTemplate renders prompt turns using the GGUF's own
// template and counts tokens host-side via countTokens.
func CountPromptTokensWithTemplate(tmpl string, turns []string, countTokens func(rendered string) (int, error)) (int, error) {
	if countTokens == nil {
		return 0, errors.New("h2hbench: host token counter is required")
	}
	rendered := strings.ReplaceAll(tmpl, "{{prompt}}", strings.Join(turns, "\n"))
	return countTokens(rendered)
}
