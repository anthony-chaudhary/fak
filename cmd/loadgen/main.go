// Command loadgen is a pure-Go (stdlib-only) load generator for OpenAI-compatible
// /v1/chat/completions endpoints. It runs a concurrency sweep against streaming
// completions with two-tier in-flight capping — a session slot per request plus a
// prefill slot released at first content (TTFT) — and writes a MATRIX.json with
// usage-based end-to-end output tok/s
// (wall includes per-request prefill/TTFT), client first-content timing, chunk
// cadence, and latency percentiles per concurrency point. Chunk cadence is not
// token/decode throughput; token throughput is unavailable when usage is missing.
//
// Optional pacing: -rate targets requests/sec per concurrency point (0 = off,
// issue as fast as workers consume) and -max-catch-up bounds the catch-up
// window before the paced schedule re-anchors to now (0 = default 10ms).
//
//	go run ./cmd/loadgen -url http://127.0.0.1:8080/v1/chat/completions \
//	  -model smollm2-135m -concurrency 1,4,16 -requests-per 32 -out MATRIX.json
package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
)

func main() {
	var (
		url             = flag.String("url", "", "full /v1/chat/completions endpoint URL")
		model           = flag.String("model", "mock", "model id to send")
		stack           = flag.String("stack", "", "stack label for the report (e.g. fak-engine, raw-sglang)")
		prompt          = flag.String("prompt", "Write one sentence about why benchmarks matter.", "prompt text")
		maxTokens       = flag.Int("max-tokens", 64, "max_tokens per request")
		concurrency     = flag.String("concurrency", "1,4,16", "comma-separated concurrency levels")
		prefillConc     = flag.Int("prefill-concurrency", 0, "max requests awaiting first content (TTFT) at once; 0 ties it to each concurrency level")
		requestsPer     = flag.Int("requests-per", 32, "requests per concurrency level")
		apiKeyEnv       = flag.String("api-key-env", "", "env var holding the API key (optional)")
		maxErrorRate    = flag.Float64("max-error-rate", 0.0, "fail if any point exceeds this error rate")
		rate            = flag.Float64("rate", 0, "target request rate per second per concurrency point; 0 = off (issue as fast as workers consume)")
		maxCatchUp      = flag.Duration("max-catch-up", 0, "bounded pacing catch-up window before re-anchoring to now; 0 = default 10ms")
		arrival         = flag.String("arrival", "", "inter-arrival pattern: poisson, gamma, constant, or concurrency_burst (empty = fixed-rate pacer / unpaced)")
		arrivalRate     = flag.Float64("arrival-rate", 0, "request rate (req/s) for -arrival; 0 falls back to -rate")
		smoothness      = flag.Float64("arrival-smoothness", 0, "Gamma shape for -arrival=gamma (1.0 = Poisson-equivalent; <1 burstier, >1 more regular); 0 = 1.0")
		arrivalSeed     = flag.Int64("arrival-seed", 0, "seed for the -arrival generator so a shaped run is reproducible")
		noCacheNonce    = flag.Bool("no-cache-nonce", false, "inject a unique per-request nonce and Cache-Control: no-store header")
		uniquePrompts   = flag.Bool("unique-prompts", false, "make each synthetic request prompt unique instead of repeating a fixed prompt (otherwise tagged warm_prefix_only)")
		datasetData     = flag.String("dataset-data", "", "path to mmap dataset.dat payload file (requires -dataset-index)")
		datasetIndex    = flag.String("dataset-index", "", "path to mmap index.dat dataset index file (requires -dataset-data)")
		datasetPrefault = flag.Bool("dataset-prefault", true, "prefault mapped dataset pages (MADV_WILLNEED + page walk) before issuing requests")
		timeout         = flag.Duration("timeout", 20*time.Minute, "overall timeout")
		out             = flag.String("out", "", "write MATRIX.json here (default: stdout)")
	)
	flag.Parse()
	if *url == "" {
		fmt.Fprintln(os.Stderr, "loadgen: -url is required")
		os.Exit(2)
	}
	concs, err := parseInts(*concurrency)
	if err != nil {
		fmt.Fprintln(os.Stderr, "loadgen: bad -concurrency:", err)
		os.Exit(2)
	}
	apiKey := ""
	if *apiKeyEnv != "" && *apiKeyEnv != "NONE_LOCAL" {
		apiKey = os.Getenv(*apiKeyEnv)
	}

	cfg := &Config{
		URL: *url, Model: *model, Stack: *stack, Prompt: *prompt,
		MaxTokens: *maxTokens, Concurrencies: concs, RequestsPer: *requestsPer,
		PrefillConcurrency: *prefillConc, RatePerSec: *rate, MaxCatchUp: *maxCatchUp,
		ArrivalRate: *arrivalRate, ArrivalSmoothness: *smoothness, ArrivalSeed: *arrivalSeed,
		UniquePrompts: *uniquePrompts,
		APIKey:        apiKey,
	}
	pattern, perr := parseArrivalPattern(*arrival)
	if perr != nil {
		fmt.Fprintln(os.Stderr, "loadgen:", perr)
		os.Exit(2)
	}
	cfg.Arrival = pattern
	if *noCacheNonce {
		cfg.HTTPClient = newNoCacheNonceClient(&http.Client{Timeout: 120 * time.Second, Transport: socketDefaultsTransport()})
	}
	ds, err := openDatasetForRun(*datasetData, *datasetIndex, *datasetPrefault)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	if ds != nil {
		defer ds.Close()
		cfg.Dataset = ds
	}
	if err := validateConfig(cfg); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	ctx, cancel := context.WithTimeout(context.Background(), *timeout)
	defer cancel()

	res := Run(ctx, cfg)
	if err := writeMatrixOutput(*out, res); err != nil {
		fmt.Fprintln(os.Stderr, "loadgen: write:", err)
		os.Exit(1)
	}

	// Summary + error-rate gate to stderr so JSON stdout stays clean.
	worst := 0.0
	for _, p := range res.Points {
		tokenRate := fmt.Sprintf("%.1f", p.TokensPerSecond)
		if p.TokenUsageMissingRequests > 0 || p.Requests == p.Errors {
			tokenRate = "n/a"
		}
		fmt.Fprintf(os.Stderr, "  c=%-4d tok/s=%-8s p50=%-7.1fms p95=%-7.1fms err=%.0f%% missing-usage=%d\n",
			p.Concurrency, tokenRate, p.P50LatencyMS, p.P95LatencyMS, p.ErrorRate*100, p.TokenUsageMissingRequests)
		if p.ErrorRate > worst {
			worst = p.ErrorRate
		}
	}
	if res.Canceled {
		fmt.Fprintln(os.Stderr, "loadgen: canceled before completing concurrency sweep")
		os.Exit(1)
	}
	if worst > *maxErrorRate {
		fmt.Fprintf(os.Stderr, "loadgen: FAIL worst error rate %.1f%% > max %.1f%%\n", worst*100, *maxErrorRate*100)
		os.Exit(1)
	}
}

func writeMatrixOutput(outPath string, res MatrixResult) error {
	if envEnabled("FAK_LOADGEN_BOUNDED_JSON") {
		recs := make([]any, len(res.Points))
		for i, pt := range res.Points {
			recs[i] = pt
		}
		chunks, err := BoundedJSONChunks(recs, 0)
		if err != nil {
			return err
		}
		if outPath == "" {
			for _, ch := range chunks {
				fmt.Println(string(ch))
			}
			return nil
		}
		for i, ch := range chunks {
			part := fmt.Sprintf("%s.chunk-%03d.json", outPath, i)
			if err := os.WriteFile(part, ch, 0o644); err != nil {
				return err
			}
		}
		fmt.Fprintf(os.Stderr, "loadgen: wrote %d bounded JSON chunks for %s\n", len(chunks), outPath)
		return nil
	}
	enc, err := json.MarshalIndent(res, "", "  ")
	if err != nil {
		return err
	}
	if outPath == "" {
		fmt.Println(string(enc))
		return nil
	}
	if err := os.WriteFile(outPath, enc, 0o644); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loadgen: wrote %s (%d points)\n", outPath, len(res.Points))
	return nil
}

func openDatasetForRun(dataPath, indexPath string, prefault bool) (*DatasetClient, error) {
	if dataPath == "" && indexPath == "" {
		return nil, nil
	}
	if dataPath == "" || indexPath == "" {
		return nil, fmt.Errorf("loadgen: -dataset-data and -dataset-index must both be set")
	}
	return OpenDatasetClientWithPrefault(dataPath, indexPath, prefault)
}

func parseInts(s string) ([]int, error) {
	var out []int
	for _, part := range strings.Split(s, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		n, err := strconv.Atoi(part)
		if err != nil {
			return nil, err
		}
		out = append(out, n)
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("no concurrency values")
	}
	return out, nil
}

type nonceRoundTripper struct {
	base    http.RoundTripper
	counter atomic.Uint64
}

func newNoCacheNonceClient(baseClient *http.Client) *http.Client {
	if baseClient == nil {
		baseClient = &http.Client{Timeout: 120 * time.Second, Transport: socketDefaultsTransport()}
	}
	base := baseClient.Transport
	if base == nil {
		base = http.DefaultTransport
	}
	clone := *baseClient
	clone.Transport = &nonceRoundTripper{base: base}
	return &clone
}

func (n *nonceRoundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	clone := req.Clone(req.Context())
	clone.Header.Set("Cache-Control", "no-store")
	if req.Body != nil {
		raw, err := io.ReadAll(req.Body)
		_ = req.Body.Close()
		if err != nil {
			return nil, err
		}
		nonce := n.nextNonce()
		mutated := injectRequestNonce(raw, nonce)
		clone.Body = io.NopCloser(bytes.NewReader(mutated))
		clone.ContentLength = int64(len(mutated))
		clone.GetBody = func() (io.ReadCloser, error) {
			return io.NopCloser(bytes.NewReader(mutated)), nil
		}
	}
	return n.base.RoundTrip(clone)
}

func (n *nonceRoundTripper) nextNonce() string {
	seq := n.counter.Add(1)
	var b [6]byte
	_, _ = rand.Read(b[:])
	return fmt.Sprintf("%d-%s", seq, hex.EncodeToString(b[:]))
}

func injectRequestNonce(raw []byte, nonce string) []byte {
	var payload map[string]any
	if err := json.Unmarshal(raw, &payload); err != nil || payload == nil {
		return raw
	}
	tag := "\n[nonce:" + nonce + "]"
	msgs, ok := payload["messages"].([]any)
	if !ok {
		return raw
	}
	updated := false
	for i := len(msgs) - 1; i >= 0; i-- {
		m, ok := msgs[i].(map[string]any)
		if !ok {
			continue
		}
		role, _ := m["role"].(string)
		if role == "user" {
			content, _ := m["content"].(string)
			m["content"] = content + tag
			updated = true
			break
		}
	}
	if !updated {
		payload["messages"] = append(msgs, map[string]any{"role": "user", "content": strings.TrimPrefix(tag, "\n")})
	}
	out, err := json.Marshal(payload)
	if err != nil {
		return raw
	}
	return out
}
