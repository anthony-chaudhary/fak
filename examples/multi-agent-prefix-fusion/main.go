// Command multi-agent-prefix-fusion demonstrates cross-agent cold-prefix fusion and multi-turn radix reuse against warm per-agent and naive baselines.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/radixkv"
)

const (
	receiptSchema = "fak.multi-agent-prefix-fusion/1"
	minSharedTok  = 32
)

type config struct {
	Agents    int
	Turns     int
	Prefix    int
	Suffix    int
	Layers    int
	Hidden    int
	Reps      int
	Seed      uint64
	FakURL    string
	SGLangURL string
	VLLMURL   string
	ModelName string
	Check     bool
	AsJSON    bool
}

type armStats struct {
	Name               string  `json:"name"`
	WallMS             float64 `json:"wall_ms_best"`
	PrefillTokens      int     `json:"prefill_tokens"`
	TotalPromptTokens  int     `json:"total_prompt_tokens"`
	EliminatedFraction float64 `json:"eliminated_fraction"`
	CoalescedLeaders   int64   `json:"coalesced_leaders,omitempty"`
	CoalescedFollowers int64   `json:"coalesced_followers,omitempty"`
	MaxAbsDiff         float64 `json:"max_abs_diff"`
	Correctness        bool    `json:"correctness_bit_identical"`
	Failure            string  `json:"failure,omitempty"`
}

type httpArmResult struct {
	Name            string  `json:"name"`
	Endpoint        string  `json:"endpoint"`
	Requests        int     `json:"requests"`
	Errors          int     `json:"errors"`
	WallMS          float64 `json:"wall_ms"`
	AvgLatencyMS    float64 `json:"avg_latency_ms"`
	PromptTokens    int     `json:"prompt_tokens"`
	CachedTokens    int     `json:"cached_tokens"`
	CompletionTok   int     `json:"completion_tokens"`
	ThroughputReqPS float64 `json:"requests_per_sec"`
}

type fleetReference struct {
	Source         string  `json:"source"`
	FakMinutes     float64 `json:"fak_minutes"`
	WarmKVMinutes  float64 `json:"warm_kv_minutes"`
	SpeedupVsWarm  float64 `json:"speedup_vs_warm_kv"`
	SpeedupVsNaive float64 `json:"speedup_vs_naive"`
}

type receipt struct {
	Schema             string          `json:"schema"`
	Provenance         string          `json:"provenance"`
	Agents             int             `json:"agents"`
	Turns              int             `json:"turns"`
	PrefixTokens       int             `json:"prefix_tokens"`
	SuffixTokens       int             `json:"suffix_tokens"`
	FakPrefixFusion    armStats        `json:"fak_prefix_fusion"`
	WarmPerAgentKV     armStats        `json:"warm_per_agent_kv"`
	NaiveStateless     armStats        `json:"naive_stateless"`
	TokenRatioVsWarmKV float64         `json:"token_ratio_vs_warm_kv"`
	TokenRatioVsNaive  float64         `json:"token_ratio_vs_naive"`
	PublishedFleetRef  fleetReference  `json:"published_fleet_reference"`
	LiveHTTPComparison []httpArmResult `json:"live_http_comparison,omitempty"`
}

func main() {
	os.Exit(run(os.Stdout, os.Stderr, os.Args[1:]))
}

func run(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("multi-agent-prefix-fusion", flag.ContinueOnError)
	fs.SetOutput(stderr)
	var cfg config
	fs.IntVar(&cfg.Agents, "agents", 5, "number of concurrent agents sharing a system prefix")
	fs.IntVar(&cfg.Turns, "turns", 10, "turns per agent")
	fs.IntVar(&cfg.Prefix, "prefix", 256, "shared system+tool prefix length in tokens")
	fs.IntVar(&cfg.Suffix, "suffix", 32, "per-turn user+tool delta length in tokens")
	fs.IntVar(&cfg.Layers, "layers", 4, "synthetic model layers")
	fs.IntVar(&cfg.Hidden, "hidden", 128, "synthetic model hidden dimension")
	fs.IntVar(&cfg.Reps, "reps", 3, "best-of-N repetitions for wall-clock timing")
	fs.Uint64Var(&cfg.Seed, "seed", 1, "deterministic token seed")
	fs.StringVar(&cfg.FakURL, "fak-url", "", "optional live fak /v1/chat/completions URL")
	fs.StringVar(&cfg.SGLangURL, "sglang-url", "", "optional live SGLang /v1/chat/completions URL")
	fs.StringVar(&cfg.VLLMURL, "vllm-url", "", "optional live vLLM /v1/chat/completions URL")
	fs.StringVar(&cfg.ModelName, "model", "mock", "model id for HTTP h2h endpoints")
	fs.BoolVar(&cfg.Check, "check", false, "assert coalescing and bit-identical logits")
	fs.BoolVar(&cfg.AsJSON, "json", false, "emit machine-readable JSON receipt")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if cfg.Agents < 2 || cfg.Turns < 1 || cfg.Prefix < minSharedTok || cfg.Suffix < 1 {
		fmt.Fprintf(stderr, "invalid config: require agents>=2, turns>=1, prefix>=%d, suffix>=1\n", minSharedTok)
		return 2
	}

	r, err := runInProcess(cfg)
	if err != nil {
		fmt.Fprintf(stderr, "multi-agent-prefix-fusion: %v\n", err)
		return 1
	}

	endpoints := collectEndpoints(cfg)
	if len(endpoints) > 0 {
		r.LiveHTTPComparison = runHTTPBenchmark(context.Background(), &http.Client{Timeout: 60 * time.Second}, cfg, endpoints)
	}

	if cfg.Check && (!r.FakPrefixFusion.Correctness || !r.WarmPerAgentKV.Correctness || !r.NaiveStateless.Correctness) {
		fmt.Fprintln(stderr, "multi-agent-prefix-fusion: correctness gate failed")
		return 1
	}

	if cfg.AsJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(r)
		return 0
	}
	printSummary(stdout, r)
	return 0
}

func runInProcess(cfg config) (receipt, error) {
	mCfg := model.Config{
		HiddenSize:        cfg.Hidden,
		NumLayers:         cfg.Layers,
		NumHeads:          8,
		NumKVHeads:        4,
		HeadDim:           cfg.Hidden / 8,
		IntermediateSize:  cfg.Hidden * 2,
		VocabSize:         512,
		RMSNormEps:        1e-5,
		RopeTheta:         10000,
		TieWordEmbeddings: true,
		EOSTokenID:        -1,
	}
	m := model.NewSynthetic(mCfg)
	prompts := buildFleetPrompts(cfg.Agents, cfg.Turns, cfg.Prefix, cfg.Suffix, mCfg.VocabSize, cfg.Seed)
	oracles := make([][][]float32, cfg.Agents)
	for a := 0; a < cfg.Agents; a++ {
		oracles[a] = make([][]float32, cfg.Turns)
		for t := 0; t < cfg.Turns; t++ {
			s := m.NewSession()
			oracles[a][t] = s.Prefill(prompts[a][t])
		}
	}

	fakArm, err := bestOf(cfg.Reps, func() armStats { return runFakFusion(m, prompts, oracles) })
	if err != nil {
		return receipt{}, err
	}
	warmArm, err := bestOf(cfg.Reps, func() armStats { return runWarmPerAgent(m, prompts, oracles) })
	if err != nil {
		return receipt{}, err
	}
	naiveArm, err := bestOf(cfg.Reps, func() armStats { return runNaiveStateless(m, prompts, oracles) })
	if err != nil {
		return receipt{}, err
	}

	var ratioWarm, ratioNaive float64
	if fakArm.PrefillTokens > 0 {
		ratioWarm = float64(warmArm.PrefillTokens) / float64(fakArm.PrefillTokens)
		ratioNaive = float64(naiveArm.PrefillTokens) / float64(fakArm.PrefillTokens)
	}

	return receipt{
		Schema:             receiptSchema,
		Provenance:         "SW-VERIFIED",
		Agents:             cfg.Agents,
		Turns:              cfg.Turns,
		PrefixTokens:       cfg.Prefix,
		SuffixTokens:       cfg.Suffix,
		FakPrefixFusion:    fakArm,
		WarmPerAgentKV:     warmArm,
		NaiveStateless:     naiveArm,
		TokenRatioVsWarmKV: round3(ratioWarm),
		TokenRatioVsNaive:  round3(ratioNaive),
		PublishedFleetRef: fleetReference{
			Source:         "experiments/session/headline-qwen-50x5.json",
			FakMinutes:     19.0,
			WarmKVMinutes:  78.0,
			SpeedupVsWarm:  4.11,
			SpeedupVsNaive: 60.35,
		},
	}, nil
}

func buildFleetPrompts(agents, turns, prefixLen, suffixLen, vocab int, seed uint64) [][][]int {
	shared := lcgTokens(prefixLen, vocab, seed)
	out := make([][][]int, agents)
	for a := 0; a < agents; a++ {
		out[a] = make([][]int, turns)
		cur := append([]int(nil), shared...)
		for t := 0; t < turns; t++ {
			delta := lcgTokens(suffixLen, vocab, seed+uint64((a+1)*1009+(t+1)*97))
			if t == 0 {
				delta[0] = a % vocab
			}
			cur = append(append([]int(nil), cur...), delta...)
			out[a][t] = cur
		}
	}
	return out
}

func bestOf(reps int, fn func() armStats) (armStats, error) {
	if reps < 1 {
		reps = 1
	}
	var best armStats
	best.WallMS = 1e18
	for i := 0; i < reps; i++ {
		res := fn()
		if !res.Correctness {
			return res, fmt.Errorf("%s failed correctness: %s", res.Name, res.Failure)
		}
		if res.WallMS < best.WallMS {
			best = res
		}
	}
	return best, nil
}

func runFakFusion(m *model.Model, prompts [][][]int, oracles [][][]float32) armStats {
	agents := len(prompts)
	turns := len(prompts[0])
	flight := radixkv.NewPrefixFlightGroup(nil)
	tree := radixkv.New(0)
	var treeMu sync.Mutex

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	type agentOutcome struct {
		prefillTok int
		totalTok   int
		maxDiff    float64
		err        error
	}
	outcomes := make([]agentOutcome, agents)
	start := make(chan struct{})
	var wg sync.WaitGroup

	t0 := time.Now()
	for a := 0; a < agents; a++ {
		wg.Add(1)
		go func(a int) {
			defer wg.Done()
			<-start
			var o agentOutcome
			p0 := prompts[a][0]
			o.totalTok += len(p0)

			kv, logits, matched, leader, err := flight.CoalesceSharedPrefixNS(
				ctx, "", p0, minSharedTok,
				func(ctx context.Context) (*model.KVCache, []float32, error) {
					if err := waitFollowers(ctx, flight, int64(agents-1)); err != nil {
						cancel()
						return nil, nil, err
					}
					s := m.NewSession()
					lg := s.Prefill(p0)
					return s.Cache, lg, nil
				},
			)
			if err != nil {
				o.err = err
				outcomes[a] = o
				return
			}

			var curCache *model.KVCache
			var curLogits []float32
			if leader {
				curCache = kv
				curLogits = logits
				o.prefillTok += len(p0)
			} else {
				s := m.SessionFromPrefix(kv)
				curLogits = s.Prefill(p0[matched:])
				curCache = s.Cache
				o.prefillTok += len(p0) - matched
			}
			if diff := maxAbsDiff(curLogits, oracles[a][0]); diff > o.maxDiff {
				o.maxDiff = diff
			}
			if !bitEqual(curLogits, oracles[a][0]) {
				o.err = fmt.Errorf("agent %d turn 0 logits mismatch", a)
				outcomes[a] = o
				return
			}

			treeMu.Lock()
			b0, m0 := tree.Lookup(p0)
			leaf := tree.Insert(b0, p0[m0:], curCache.Clone())
			if b0 != nil {
				tree.Done(b0)
			}
			tree.Done(leaf)
			treeMu.Unlock()

			for t := 1; t < turns; t++ {
				pt := prompts[a][t]
				o.totalTok += len(pt)

				treeMu.Lock()
				b, mt := tree.Lookup(pt)
				var s *model.Session
				if b != nil && mt > 0 {
					s = m.SessionFromPrefix(b.KV())
					tree.Done(b)
				} else {
					if b != nil {
						tree.Done(b)
					}
					s = m.NewSession()
					mt = 0
				}
				treeMu.Unlock()

				lg := s.Prefill(pt[mt:])
				o.prefillTok += len(pt) - mt
				if diff := maxAbsDiff(lg, oracles[a][t]); diff > o.maxDiff {
					o.maxDiff = diff
				}
				if !bitEqual(lg, oracles[a][t]) {
					o.err = fmt.Errorf("agent %d turn %d logits mismatch", a, t)
					outcomes[a] = o
					return
				}

				treeMu.Lock()
				bt, mtt := tree.Lookup(pt)
				n := tree.Insert(bt, pt[mtt:], s.Cache.Clone())
				if bt != nil {
					tree.Done(bt)
				}
				tree.Done(n)
				treeMu.Unlock()
			}
			outcomes[a] = o
		}(a)
	}
	close(start)
	wg.Wait()
	wall := msSince(t0)

	res := armStats{
		Name:               "fak_prefix_fusion",
		WallMS:             round3(wall),
		CoalescedLeaders:   flight.Leaders(),
		CoalescedFollowers: flight.Coalesced(),
		Correctness:        true,
	}
	for _, o := range outcomes {
		res.PrefillTokens += o.prefillTok
		res.TotalPromptTokens += o.totalTok
		if o.maxDiff > res.MaxAbsDiff {
			res.MaxAbsDiff = o.maxDiff
		}
		if o.err != nil {
			res.Correctness = false
			res.Failure = o.err.Error()
		}
	}
	if res.CoalescedLeaders != 1 || res.CoalescedFollowers != int64(agents-1) {
		res.Correctness = false
		res.Failure = fmt.Sprintf("coalesced leaders=%d followers=%d, want 1/%d", res.CoalescedLeaders, res.CoalescedFollowers, agents-1)
	}
	if res.TotalPromptTokens > 0 {
		res.EliminatedFraction = round4(1.0 - float64(res.PrefillTokens)/float64(res.TotalPromptTokens))
	}
	return res
}

func runWarmPerAgent(m *model.Model, prompts [][][]int, oracles [][][]float32) armStats {
	agents := len(prompts)
	turns := len(prompts[0])
	type agentOutcome struct {
		prefillTok int
		totalTok   int
		maxDiff    float64
		err        error
	}
	outcomes := make([]agentOutcome, agents)
	var wg sync.WaitGroup
	t0 := time.Now()
	for a := 0; a < agents; a++ {
		wg.Add(1)
		go func(a int) {
			defer wg.Done()
			tree := radixkv.New(0)
			var o agentOutcome
			for t := 0; t < turns; t++ {
				pt := prompts[a][t]
				o.totalTok += len(pt)
				b, mt := tree.Lookup(pt)
				var s *model.Session
				if b != nil && mt > 0 {
					s = m.SessionFromPrefix(b.KV())
					tree.Done(b)
				} else {
					if b != nil {
						tree.Done(b)
					}
					s = m.NewSession()
					mt = 0
				}
				lg := s.Prefill(pt[mt:])
				o.prefillTok += len(pt) - mt
				if diff := maxAbsDiff(lg, oracles[a][t]); diff > o.maxDiff {
					o.maxDiff = diff
				}
				if !bitEqual(lg, oracles[a][t]) {
					o.err = fmt.Errorf("agent %d turn %d logits mismatch", a, t)
					outcomes[a] = o
					return
				}
				n := tree.Insert(b, pt[mt:], s.Cache.Clone())
				tree.Done(n)
			}
			outcomes[a] = o
		}(a)
	}
	wg.Wait()
	wall := msSince(t0)

	res := armStats{
		Name:        "warm_per_agent_kv",
		WallMS:      round3(wall),
		Correctness: true,
	}
	for _, o := range outcomes {
		res.PrefillTokens += o.prefillTok
		res.TotalPromptTokens += o.totalTok
		if o.maxDiff > res.MaxAbsDiff {
			res.MaxAbsDiff = o.maxDiff
		}
		if o.err != nil {
			res.Correctness = false
			res.Failure = o.err.Error()
		}
	}
	if res.TotalPromptTokens > 0 {
		res.EliminatedFraction = round4(1.0 - float64(res.PrefillTokens)/float64(res.TotalPromptTokens))
	}
	return res
}

func runNaiveStateless(m *model.Model, prompts [][][]int, oracles [][][]float32) armStats {
	agents := len(prompts)
	turns := len(prompts[0])
	res := armStats{
		Name:        "naive_stateless",
		Correctness: true,
	}
	t0 := time.Now()
	for a := 0; a < agents; a++ {
		for t := 0; t < turns; t++ {
			pt := prompts[a][t]
			s := m.NewSession()
			lg := s.Prefill(pt)
			res.PrefillTokens += len(pt)
			res.TotalPromptTokens += len(pt)
			if diff := maxAbsDiff(lg, oracles[a][t]); diff > res.MaxAbsDiff {
				res.MaxAbsDiff = diff
			}
			if !bitEqual(lg, oracles[a][t]) {
				res.Correctness = false
				res.Failure = fmt.Sprintf("agent %d turn %d logits mismatch", a, t)
				return res
			}
		}
	}
	res.WallMS = round3(msSince(t0))
	return res
}

func waitFollowers(ctx context.Context, g *radixkv.PrefixFlightGroup, want int64) error {
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	for g.Coalesced() < want {
		if err := ctx.Err(); err != nil {
			return fmt.Errorf("waiting for %d followers: %w", want, err)
		}
		if g.Leaders() != 1 {
			return fmt.Errorf("admitted %d leaders, want 1", g.Leaders())
		}
		runtime.Gosched()
	}
	return ctx.Err()
}

type httpEndpoint struct {
	Name string
	URL  string
}

func collectEndpoints(cfg config) []httpEndpoint {
	var out []httpEndpoint
	if strings.TrimSpace(cfg.FakURL) != "" {
		out = append(out, httpEndpoint{Name: "fak", URL: strings.TrimSpace(cfg.FakURL)})
	}
	if strings.TrimSpace(cfg.SGLangURL) != "" {
		out = append(out, httpEndpoint{Name: "sglang", URL: strings.TrimSpace(cfg.SGLangURL)})
	}
	if strings.TrimSpace(cfg.VLLMURL) != "" {
		out = append(out, httpEndpoint{Name: "vllm", URL: strings.TrimSpace(cfg.VLLMURL)})
	}
	return out
}

func runHTTPBenchmark(ctx context.Context, client *http.Client, cfg config, endpoints []httpEndpoint) []httpArmResult {
	sysPrompt := strings.Repeat("You are an audited fleet worker sharing system rules and tool schemas. ", 16)
	results := make([]httpArmResult, 0, len(endpoints))
	for _, ep := range endpoints {
		results = append(results, benchHTTPEndpoint(ctx, client, cfg, ep, sysPrompt))
	}
	return results
}

func benchHTTPEndpoint(ctx context.Context, client *http.Client, cfg config, ep httpEndpoint, sysPrompt string) httpArmResult {
	type callStat struct {
		latencyMS float64
		promptTok int
		cachedTok int
		compTok   int
		failed    bool
	}
	stats := make([]callStat, cfg.Agents*cfg.Turns)
	var wg sync.WaitGroup
	start := make(chan struct{})

	t0 := time.Now()
	for a := 0; a < cfg.Agents; a++ {
		wg.Add(1)
		go func(a int) {
			defer wg.Done()
			<-start
			var history []map[string]string
			history = append(history, map[string]string{"role": "system", "content": sysPrompt})
			for t := 0; t < cfg.Turns; t++ {
				idx := a*cfg.Turns + t
				history = append(history, map[string]string{
					"role":    "user",
					"content": fmt.Sprintf("agent-%d turn-%d: verify shared policy and execute step %d", a, t, t),
				})
				payload, _ := json.Marshal(map[string]any{
					"model":       cfg.ModelName,
					"temperature": 0,
					"max_tokens":  16,
					"messages":    history,
				})
				reqStart := time.Now()
				req, err := http.NewRequestWithContext(ctx, http.MethodPost, ep.URL, bytes.NewReader(payload))
				if err != nil {
					stats[idx].failed = true
					continue
				}
				req.Header.Set("Content-Type", "application/json")
				resp, err := client.Do(req)
				if err != nil {
					stats[idx].failed = true
					continue
				}
				body, _ := io.ReadAll(resp.Body)
				_ = resp.Body.Close()
				stats[idx].latencyMS = msSince(reqStart)
				if resp.StatusCode < 200 || resp.StatusCode >= 300 {
					stats[idx].failed = true
					continue
				}
				var parsed struct {
					Usage struct {
						PromptTokens        int `json:"prompt_tokens"`
						CompletionTokens    int `json:"completion_tokens"`
						PromptTokensDetails struct {
							CachedTokens int `json:"cached_tokens"`
						} `json:"prompt_tokens_details"`
					} `json:"usage"`
				}
				if json.Unmarshal(body, &parsed) == nil {
					stats[idx].promptTok = parsed.Usage.PromptTokens
					stats[idx].compTok = parsed.Usage.CompletionTokens
					stats[idx].cachedTok = parsed.Usage.PromptTokensDetails.CachedTokens
				}
				history = append(history, map[string]string{"role": "assistant", "content": "ok"})
			}
		}(a)
	}
	close(start)
	wg.Wait()
	wall := msSince(t0)

	res := httpArmResult{
		Name:     ep.Name,
		Endpoint: ep.URL,
		Requests: len(stats),
		WallMS:   round3(wall),
	}
	var latSum float64
	for _, st := range stats {
		if st.failed {
			res.Errors++
			continue
		}
		latSum += st.latencyMS
		res.PromptTokens += st.promptTok
		res.CachedTokens += st.cachedTok
		res.CompletionTok += st.compTok
	}
	okCount := res.Requests - res.Errors
	if okCount > 0 {
		res.AvgLatencyMS = round3(latSum / float64(okCount))
	}
	if wall > 0 {
		res.ThroughputReqPS = round3(float64(okCount) / (wall / 1000.0))
	}
	return res
}

func printSummary(w io.Writer, r receipt) {
	fmt.Fprintf(w, "fak multi-agent prefix-fusion demo [%s] (agents=%d, turns=%d, prefix=%d, suffix=%d)\n\n",
		r.Provenance, r.Agents, r.Turns, r.PrefixTokens, r.SuffixTokens)
	fmt.Fprintf(w, "%-22s %12s %12s %12s %10s %10s\n", "arm", "prefill_tok", "total_tok", "elim_frac", "wall_ms", "max|diff|")
	for _, a := range []armStats{r.FakPrefixFusion, r.WarmPerAgentKV, r.NaiveStateless} {
		fmt.Fprintf(w, "%-22s %12d %12d %11.2f%% %10.3f %10.1g\n",
			a.Name, a.PrefillTokens, a.TotalPromptTokens, a.EliminatedFraction*100, a.WallMS, a.MaxAbsDiff)
	}
	fmt.Fprintf(w, "\ncoalescing: leaders=%d followers=%d (bit-identical=%v)\n",
		r.FakPrefixFusion.CoalescedLeaders, r.FakPrefixFusion.CoalescedFollowers, r.FakPrefixFusion.Correctness)
	fmt.Fprintf(w, "prefill token savings: %.2fx vs warm per-agent KV, %.2fx vs naive stateless\n",
		r.TokenRatioVsWarmKV, r.TokenRatioVsNaive)
	fmt.Fprintf(w, "published 50x5 fleet ref (%s): %.0f min vs %.0f min warm KV (%.2fx), %.2fx vs naive\n",
		r.PublishedFleetRef.Source, r.PublishedFleetRef.FakMinutes, r.PublishedFleetRef.WarmKVMinutes,
		r.PublishedFleetRef.SpeedupVsWarm, r.PublishedFleetRef.SpeedupVsNaive)
	if len(r.LiveHTTPComparison) > 0 {
		fmt.Fprintln(w, "\nlive HTTP h2h comparison:")
		fmt.Fprintf(w, "%-10s %8s %6s %10s %10s %10s %10s\n", "engine", "reqs", "errs", "wall_ms", "avg_ms", "prompt_tok", "cached_tok")
		for _, h := range r.LiveHTTPComparison {
			fmt.Fprintf(w, "%-10s %8d %6d %10.2f %10.2f %10d %10d\n",
				h.Name, h.Requests, h.Errors, h.WallMS, h.AvgLatencyMS, h.PromptTokens, h.CachedTokens)
		}
	}
}

func lcgTokens(n, vocab int, seed uint64) []int {
	ids := make([]int, n)
	x := seed*6364136223846793005 + 1442695040888963407
	for i := range ids {
		x = x*6364136223846793005 + 1442695040888963407
		ids[i] = int((x >> 33) % uint64(vocab))
	}
	return ids
}

func bitEqual(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func maxAbsDiff(a, b []float32) float64 {
	if len(a) != len(b) {
		return math.Inf(1)
	}
	best := 0.0
	for i := range a {
		d := math.Abs(float64(a[i]) - float64(b[i]))
		if d > best {
			best = d
		}
	}
	return best
}

func msSince(t time.Time) float64 { return float64(time.Since(t).Nanoseconds()) / 1e6 }
func round3(x float64) float64    { return math.Round(x*1000) / 1000 }
func round4(x float64) float64    { return math.Round(x*10000) / 10000 }
