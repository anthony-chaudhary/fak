package webbench

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const ServingParitySchema = "fak.serving-parity.v1"

type ServingTrack string

const (
	TrackOurs           ServingTrack = "ours"
	TrackSGLang         ServingTrack = "sglang"
	TrackVLLM           ServingTrack = "vllm"
	TrackFakFrontsFleet ServingTrack = "fak-fronts-fleet"
)

var AllServingTracks = []ServingTrack{
	TrackOurs,
	TrackSGLang,
	TrackVLLM,
	TrackFakFrontsFleet,
}

// ParseServingTrack is the track-selector extension point for issue #44.
func ParseServingTrack(s string) (ServingTrack, error) {
	n := strings.ToLower(strings.TrimSpace(s))
	n = strings.ReplaceAll(n, "_", "-")
	switch ServingTrack(n) {
	case TrackOurs, TrackSGLang, TrackVLLM, TrackFakFrontsFleet:
		return ServingTrack(n), nil
	default:
		return "", fmt.Errorf("unknown serving track %q", s)
	}
}

func ParseServingTracks(s string) ([]ServingTrack, error) {
	if strings.TrimSpace(s) == "" {
		return append([]ServingTrack(nil), AllServingTracks...), nil
	}
	seen := make(map[ServingTrack]bool)
	var tracks []ServingTrack
	for _, part := range strings.Split(s, ",") {
		tr, err := ParseServingTrack(part)
		if err != nil {
			return nil, err
		}
		if !seen[tr] {
			seen[tr] = true
			tracks = append(tracks, tr)
		}
	}
	return tracks, nil
}

type ServingPlan struct {
	Track    ServingTrack `json:"track"`
	Model    string       `json:"model,omitempty"`
	BaseURL  string       `json:"base_url,omitempty"`
	Replicas int          `json:"replicas,omitempty"`
}

// ScriptFor returns the operator command shape for a track. It is deliberately
// descriptive: the harness measures OpenAI-compatible endpoints and does not
// fork or vendor vLLM/SGLang internals.
func ScriptFor(p ServingPlan) (string, error) {
	track, err := ParseServingTrack(string(p.Track))
	if err != nil {
		return "", err
	}
	model := p.Model
	if model == "" {
		model = "<model>"
	}
	baseURL := strings.TrimRight(p.BaseURL, "/")
	if baseURL == "" {
		baseURL = "<engine-or-router-base-url>/v1"
	}
	replicas := p.Replicas
	if replicas <= 0 {
		replicas = 1
	}
	switch track {
	case TrackOurs:
		return "go build -o fak ./cmd/fak && ./fak serve --engine inkernel --addr 127.0.0.1:8080", nil
	case TrackSGLang:
		return fmt.Sprintf("python -m sglang.launch_server --model-path %s --host 127.0.0.1 --port 30000", model), nil
	case TrackVLLM:
		return fmt.Sprintf("vllm serve %s --host 127.0.0.1 --port 8000", model), nil
	case TrackFakFrontsFleet:
		return fmt.Sprintf("start %d OpenAI-compatible engine replica(s) behind a fleet router, then: go build -o fak ./cmd/fak && ./fak serve --provider openai --base-url %s --model %s --addr 127.0.0.1:8080", replicas, baseURL, model), nil
	default:
		return "", fmt.Errorf("unknown serving track %q", p.Track)
	}
}

type ChatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type ServingRequest struct {
	ID                   string        `json:"id"`
	Messages             []ChatMessage `json:"messages"`
	MaxOutputTokens      int           `json:"max_output_tokens"`
	PromptTokensEstimate int           `json:"prompt_tokens_estimate"`
	Nonce                string        `json:"nonce,omitempty"`
}

func BuildServingWorkload(d *Dataset, gm GeometryModel, limit, agents, maxOutputTokens int, sharedPrefix string) []ServingRequest {
	if d == nil || d.Len() == 0 {
		return nil
	}
	if limit <= 0 || limit > d.Len() {
		limit = d.Len()
	}
	if agents <= 0 {
		agents = limit
	}
	if maxOutputTokens <= 0 {
		maxOutputTokens = 64
	}
	if strings.TrimSpace(sharedPrefix) == "" {
		sharedPrefix = "Shared browser-agent serving prefix: answer each task concisely. This prefix is intentionally identical across requests so vLLM, SGLang, and fak-fronted fleet runs exercise the same cacheable prompt prefix."
	}

	base := make([]ServingRequest, 0, limit)
	for i := 0; i < limit; i++ {
		in := d.Instances[i]
		geom := gm.Derive(in)
		body := strings.TrimSpace(in.Description + "\n" + in.Instructions)
		if body == "" {
			body = in.TaskID
		}
		id := in.TaskID
		if id == "" {
			id = fmt.Sprintf("task-%03d", i+1)
		}
		base = append(base, ServingRequest{
			ID: id,
			Messages: []ChatMessage{
				{Role: "system", Content: sharedPrefix},
				{Role: "user", Content: "Task: " + body},
			},
			MaxOutputTokens:      maxOutputTokens,
			PromptTokensEstimate: geom.Prefix,
		})
	}

	out := make([]ServingRequest, 0, agents)
	for len(out) < agents {
		for _, req := range base {
			if len(out) >= agents {
				break
			}
			cp := req
			if agents > len(base) {
				cp.ID = fmt.Sprintf("%s#agent-%03d", req.ID, len(out)+1)
			}
			out = append(out, cp)
		}
	}
	return out
}

// servingWorkloadMode classifies whether a serving workload repeats an identical
// sharedPrefix across requests without per-request nonces.
func servingWorkloadMode(workload []ServingRequest, noCacheNonce bool) string {
	if noCacheNonce || len(workload) == 0 {
		return ""
	}
	first := workload[0]
	if len(first.Messages) == 0 || first.Messages[0].Role != "system" || strings.TrimSpace(first.Messages[0].Content) == "" || first.Nonce != "" {
		return ""
	}
	prefix := first.Messages[0].Content
	for _, req := range workload[1:] {
		if len(req.Messages) == 0 || req.Messages[0].Role != "system" || req.Messages[0].Content != prefix || req.Nonce != "" {
			return ""
		}
	}
	return "warm_prefix_only"
}

type ServingTrackConfig struct {
	Track      ServingTrack `json:"track"`
	BaseURL    string       `json:"base_url,omitempty"`
	MetricsURL string       `json:"metrics_url,omitempty"`
	Model      string       `json:"model,omitempty"`
	APIKey     string       `json:"-"`
	APIKeyEnv  string       `json:"api_key_env,omitempty"`
	ProjectArm string       `json:"project_arm,omitempty"`
	Replicas   int          `json:"replicas,omitempty"`
}

type ServingParityConfig struct {
	GeneratedAt  string
	MachineID    string
	Model        string
	Tracks       []ServingTrackConfig
	Workload     []ServingRequest
	Concurrency  int
	SLO          time.Duration
	Timeout      time.Duration
	Client       *http.Client
	NoCacheNonce bool
}

type ServingParityReport struct {
	Schema          string                 `json:"schema"`
	GeneratedAt     string                 `json:"generated_at"`
	MachineID       string                 `json:"machine_id"`
	Model           string                 `json:"model"`
	Workload        ServingWorkloadInfo    `json:"workload"`
	Tracks          []ServingTrackResult   `json:"tracks"`
	OursVsSGLangTax ServingTaxReport       `json:"ours_vs_sglang_tax"`
	Honesty         ServingHonestyContract `json:"honesty"`
	Artifact        string                 `json:"artifact,omitempty"`
}

type ServingWorkloadInfo struct {
	Requests        int    `json:"requests"`
	Concurrency     int    `json:"concurrency"`
	SLOMillis       int64  `json:"slo_ms"`
	TokenCountBasis string `json:"token_count_basis"`
	WorkloadMode    string `json:"workload_mode,omitempty"`
}

type ServingHonestyContract struct {
	IdenticalWorkload bool     `json:"identical_workload"`
	AbsentAs          string   `json:"absent_as"`
	RequiredTracks    []string `json:"required_tracks"`
	ParityClaimGate   string   `json:"parity_claim_gate"`
}

type ServingTrackResult struct {
	dispatchQPS float64
	Track       ServingTrack    `json:"track"`
	Status      string          `json:"status"`
	Reason      string          `json:"reason,omitempty"`
	BaseURL     string          `json:"base_url,omitempty"`
	MetricsURL  string          `json:"metrics_url,omitempty"`
	ProjectArm  string          `json:"project_arm,omitempty"`
	PlanScript  string          `json:"plan_script,omitempty"`
	Samples     []ServingSample `json:"samples,omitempty"`
	Stats       ServingStats    `json:"stats"`
}

// ServingUsage retains only token counts observed on this request's response.
// Every field is nullable so an omitted provider counter stays distinguishable
// from a witnessed zero.
type ServingUsage struct {
	PromptTokens     *int `json:"prompt_tokens"`
	CompletionTokens *int `json:"completion_tokens"`
	TotalTokens      *int `json:"total_tokens"`
	CachedTokens     *int `json:"cached_tokens"`
	ReasoningTokens  *int `json:"reasoning_tokens,omitempty"`
}

type ServingSample struct {
	ID                    string        `json:"id"`
	Status                string        `json:"status"`
	Error                 string        `json:"error,omitempty"`
	ErrorClass            string        `json:"error_class,omitempty"`
	HTTPStatus            int           `json:"http_status,omitempty"`
	StreamMode            string        `json:"stream_mode,omitempty"`
	TTFTMillis            *float64      `json:"ttft_ms,omitempty"`
	TTFTReasoningMillis   *float64      `json:"ttft_reasoning_ms,omitempty"`
	ITLMillis             []float64     `json:"itl_ms,omitempty"`
	TPOTMillis            *float64      `json:"tpot_ms,omitempty"`
	EndToEndMillis        float64       `json:"end_to_end_ms"`
	OutputEvents          int           `json:"output_events"`
	ReasoningEvents       int           `json:"reasoning_events,omitempty"`
	OutputTokenEstimate   int           `json:"output_token_estimate"`
	OutputTokensExact     *int          `json:"output_tokens_exact,omitempty"`
	OutputTokenCountBasis string        `json:"output_token_count_basis,omitempty"`
	PromptTokensEstimate  int           `json:"prompt_tokens_estimate"`
	Usage                 *ServingUsage `json:"usage"`
}

type ServingStats struct {
	Requests                       int            `json:"requests"`
	OK                             int            `json:"ok"`
	Failed                         int            `json:"failed"`
	TTFTMillis                     QuantileMetric `json:"ttft_ms"`
	ITLMillis                      QuantileMetric `json:"itl_ms"`
	TPOTMillis                     QuantileMetric `json:"tpot_ms"`
	EndToEndMillis                 QuantileMetric `json:"end_to_end_ms"`
	ThroughputTokensS              ScalarMetric   `json:"throughput_tok_s"`
	GoodputRPS                     ScalarMetric   `json:"goodput_rps"`
	GoodputTokensS                 ScalarMetric   `json:"goodput_tok_s"`
	PrefixCacheHitRate             ScalarMetric   `json:"prefix_cache_hit_rate"`
	TokenCountBasis                string         `json:"token_count_basis"`
	WallSeconds                    *float64       `json:"wall_seconds,omitempty"`
	GoodputSLOSeconds              *float64       `json:"goodput_slo_seconds,omitempty"`
	SuccessfulOutputTokensExact    *int64         `json:"successful_output_tokens_exact,omitempty"`
	SLOSuccessfulOutputTokensExact *int64         `json:"slo_successful_output_tokens_exact,omitempty"`
	ObservedMaxInFlight            *int           `json:"observed_max_in_flight,omitempty"`
	ObservedInFlightBasis          string         `json:"observed_in_flight_basis,omitempty"`
}

type QuantileMetric struct {
	Status string   `json:"status"`
	Unit   string   `json:"unit,omitempty"`
	P50    *float64 `json:"p50,omitempty"`
	P90    *float64 `json:"p90,omitempty"`
	P95    *float64 `json:"p95,omitempty"`
	P99    *float64 `json:"p99,omitempty"`
	Reason string   `json:"reason,omitempty"`
}

type ServingTaxReport struct {
	Status         string                      `json:"status"`
	OursTrack      ServingTrack                `json:"ours_track"`
	RawTrack       ServingTrack                `json:"raw_track"`
	SourceQuantile string                      `json:"source_quantile,omitempty"`
	Reason         string                      `json:"reason,omitempty"`
	Metrics        map[string]ServingTaxMetric `json:"metrics,omitempty"`
}

type ServingTaxMetric struct {
	Status       string   `json:"status"`
	Unit         string   `json:"unit,omitempty"`
	Ours         *float64 `json:"ours,omitempty"`
	Raw          *float64 `json:"raw,omitempty"`
	OursMinusRaw *float64 `json:"ours_minus_raw,omitempty"`
	OursDivRaw   *float64 `json:"ours_div_raw,omitempty"`
	Reason       string   `json:"reason,omitempty"`
}

type ScalarMetric struct {
	Status string   `json:"status"`
	Unit   string   `json:"unit,omitempty"`
	Value  *float64 `json:"value,omitempty"`
	Reason string   `json:"reason,omitempty"`
	Source string   `json:"source,omitempty"`
}

func RunServingParity(ctx context.Context, cfg ServingParityConfig) (*ServingParityReport, error) {
	if len(cfg.Tracks) == 0 {
		for _, tr := range AllServingTracks {
			cfg.Tracks = append(cfg.Tracks, ServingTrackConfig{Track: tr})
		}
	}
	if len(cfg.Workload) == 0 {
		return nil, errors.New("serving parity workload is empty")
	}
	if cfg.GeneratedAt == "" {
		cfg.GeneratedAt = time.Now().UTC().Format(time.RFC3339)
	}
	if cfg.MachineID == "" {
		cfg.MachineID = "unknown"
	}
	if cfg.Model == "" {
		cfg.Model = "unknown"
	}
	if cfg.Concurrency <= 0 {
		cfg.Concurrency = 1
	}
	if cfg.SLO <= 0 {
		cfg.SLO = 2 * time.Second
	}
	if cfg.Timeout <= 0 {
		cfg.Timeout = 60 * time.Second
	}
	if cfg.Client == nil {
		cfg.Client = &http.Client{Timeout: cfg.Timeout + 5*time.Second}
	}

	rep := &ServingParityReport{
		Schema:      ServingParitySchema,
		GeneratedAt: cfg.GeneratedAt,
		MachineID:   cfg.MachineID,
		Model:       cfg.Model,
		Workload: ServingWorkloadInfo{
			Requests:        len(cfg.Workload),
			Concurrency:     cfg.Concurrency,
			SLOMillis:       cfg.SLO.Milliseconds(),
			TokenCountBasis: "sample.output_token_count_basis",
			WorkloadMode:    servingWorkloadMode(cfg.Workload, cfg.NoCacheNonce),
		},
		Honesty: ServingHonestyContract{
			IdenticalWorkload: true,
			AbsentAs:          "not_measured",
			RequiredTracks:    []string{string(TrackVLLM), string(TrackSGLang), string(TrackFakFrontsFleet)},
			ParityClaimGate:   "A parity-or-better claim requires a serving parity artifact with measured vllm, sglang, and fak-fronts-fleet tracks.",
		},
	}
	if cfg.NoCacheNonce {
		cfg.Workload = withUniqueServingNonces(cfg.Workload)
	}
	for _, tc := range cfg.Tracks {
		tr, err := measureTrack(ctx, cfg, tc)
		if err != nil {
			return nil, err
		}
		rep.Tracks = append(rep.Tracks, tr)
	}
	rep.OursVsSGLangTax = servingOursVsSGLangTax(rep.Tracks)
	return rep, nil
}

func measureTrack(ctx context.Context, cfg ServingParityConfig, tc ServingTrackConfig) (ServingTrackResult, error) {
	track, err := ParseServingTrack(string(tc.Track))
	if err != nil {
		return ServingTrackResult{}, err
	}
	tc.Track = track
	model := tc.Model
	if model == "" {
		model = cfg.Model
	}
	script, _ := ScriptFor(ServingPlan{Track: track, Model: model, BaseURL: tc.BaseURL, Replicas: tc.Replicas})
	res := ServingTrackResult{
		Track:      track,
		BaseURL:    tc.BaseURL,
		MetricsURL: tc.MetricsURL,
		ProjectArm: tc.ProjectArm,
		PlanScript: script,
	}
	if strings.TrimSpace(tc.BaseURL) == "" {
		res.Status = "not_measured"
		res.Reason = "no base URL configured for this track"
		res.Stats = emptyServingStats("track was not measured")
		return res, nil
	}

	start := time.Now()
	samples, observedMaxInFlight := runSamples(ctx, cfg.Client, tc, model, cfg.Workload, cfg.Concurrency, cfg.Timeout)
	wallSeconds := observedTrackWallSeconds(time.Since(start), samples)
	res.Samples = samples
	res.Status = "measured"
	res.Stats = FoldServingSamples(samples, wallSeconds, cfg.SLO)
	setServingOverlapEvidence(&res.Stats, observedMaxInFlight)
	res.Stats.PrefixCacheHitRate = FetchPrefixCacheHitRate(ctx, cfg.Client, tc.MetricsURL)
	return res, nil
}

func observedTrackWallSeconds(elapsed time.Duration, samples []ServingSample) float64 {
	if elapsed > 0 {
		return elapsed.Seconds()
	}
	for _, sample := range samples {
		if sampleExecutedOnWire(sample) {
			return time.Nanosecond.Seconds()
		}
	}
	return 0
}

func sampleExecutedOnWire(s ServingSample) bool {
	if s.Status == "ok" || s.HTTPStatus != 0 {
		return true
	}
	switch s.ErrorClass {
	case "transport", "timeout", "http_status", "stream_read", "stream_error", "api_error":
		return true
	default:
		return false
	}
}

func emptyServingStats(reason string) ServingStats {
	return ServingStats{
		TTFTMillis:         notMeasuredQuantile("ms", reason),
		ITLMillis:          notMeasuredQuantile("ms", reason),
		TPOTMillis:         notMeasuredQuantile("ms", reason),
		EndToEndMillis:     notMeasuredQuantile("ms", reason),
		ThroughputTokensS:  notMeasuredScalar("stream_content_events/s", reason),
		GoodputRPS:         notMeasuredScalar("requests/s", reason),
		GoodputTokensS:     notMeasuredScalar("usage.completion_tokens/s", reason),
		PrefixCacheHitRate: notMeasuredScalar("ratio", reason),
		TokenCountBasis:    "stream_content_events",
	}
}

func runSamples(ctx context.Context, client *http.Client, tc ServingTrackConfig, model string, workload []ServingRequest, concurrency int, timeout time.Duration) ([]ServingSample, *int) {
	samples, overlap, _ := runSamplesAtRate(ctx, client, tc, model, workload, concurrency, timeout, 0)
	return samples, overlap
}

func runSamplesAtRate(ctx context.Context, client *http.Client, tc ServingTrackConfig, model string, workload []ServingRequest, concurrency int, timeout time.Duration, qps float64) ([]ServingSample, *int, float64) {
	type job struct {
		index int
		req   ServingRequest
	}
	if concurrency <= 0 {
		concurrency = 1
	}
	if concurrency > len(workload) {
		concurrency = len(workload)
	}
	out := make([]ServingSample, len(workload))
	jobs := make(chan job)
	overlap := &servingInFlightTracker{}
	var wg sync.WaitGroup
	for i := 0; i < concurrency; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := range jobs {
				out[j.index] = measureSSERequest(ctx, client, tc, model, j.req, timeout, overlap)
			}
		}()
	}
	var first, last time.Time
	sent := 0
dispatch:
	for i, req := range workload {
		if qps > 0 && sent > 0 {
			timer := time.NewTimer(time.Duration(math.Ceil(float64(time.Second) / qps)))
			select {
			case <-ctx.Done():
				timer.Stop()
				break dispatch
			case <-timer.C:
			}
		}
		select {
		case <-ctx.Done():
			break dispatch
		case jobs <- job{index: i, req: req}:
		}
		last = time.Now()
		if sent == 0 {
			first = last
		}
		sent++
	}
	for i := sent; i < len(out); i++ {
		out[i] = ServingSample{ID: workload[i].ID, Status: "fail", Error: "dispatch cancelled", ErrorClass: "cancelled"}
	}
	close(jobs)
	wg.Wait()
	max := overlap.maxObserved()
	var rate float64
	if sent > 1 && last.After(first) {
		rate = float64(sent-1) / last.Sub(first).Seconds()
	}
	return out, &max, rate
}

func MeasureSSERequest(ctx context.Context, client *http.Client, tc ServingTrackConfig, model string, req ServingRequest, timeout time.Duration) ServingSample {
	return measureSSERequest(ctx, client, tc, model, req, timeout, nil)
}

func measureSSERequest(ctx context.Context, client *http.Client, tc ServingTrackConfig, model string, req ServingRequest, timeout time.Duration, overlap *servingInFlightTracker) ServingSample {
	sample := ServingSample{
		ID:                   req.ID,
		Status:               "fail",
		PromptTokensEstimate: req.PromptTokensEstimate,
	}
	if timeout <= 0 {
		timeout = 60 * time.Second
	}
	if req.MaxOutputTokens <= 0 {
		req.MaxOutputTokens = 64
	}
	messages := req.Messages
	if req.Nonce != "" {
		messages = applyServingNonce(messages, req.Nonce)
	}
	payload := map[string]any{
		"model":       model,
		"messages":    messages,
		"max_tokens":  req.MaxOutputTokens,
		"temperature": 0,
		"stream":      true,
		"stream_options": map[string]bool{
			"include_usage": true,
		},
	}
	body, err := json.Marshal(payload)
	if err != nil {
		sample.Error = err.Error()
		sample.ErrorClass = "request_encode"
		return sample
	}
	url := strings.TrimRight(tc.BaseURL, "/") + "/chat/completions"
	reqCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	httpReq, err := http.NewRequestWithContext(reqCtx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		sample.Error = err.Error()
		sample.ErrorClass = "request_build"
		return sample
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Accept", "text/event-stream")
	if req.Nonce != "" {
		httpReq.Header.Set("Cache-Control", "no-store")
	}
	if arm := strings.TrimSpace(tc.ProjectArm); arm != "" {
		httpReq.Header.Set("X-Fak-Project-Arm", arm)
	}
	if key := tc.APIKey; key != "" {
		httpReq.Header.Set("Authorization", "Bearer "+key)
	} else if tc.APIKeyEnv != "" {
		if key := os.Getenv(tc.APIKeyEnv); key != "" {
			httpReq.Header.Set("Authorization", "Bearer "+key)
		}
	}

	finishOverlap := overlap.begin()
	defer finishOverlap()
	start := time.Now()
	resp, err := client.Do(httpReq)
	if err != nil {
		sample.EndToEndMillis = millis(time.Since(start))
		sample.Error = err.Error()
		sample.ErrorClass = classifyServingRequestError(err)
		return sample
	}
	defer resp.Body.Close()
	sample.HTTPStatus = resp.StatusCode
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		sample.EndToEndMillis = millis(time.Since(start))
		sample.Error = strings.TrimSpace(string(b))
		if sample.Error == "" {
			sample.Error = resp.Status
		}
		sample.ErrorClass = "http_status"
		return sample
	}

	ct := strings.ToLower(resp.Header.Get("Content-Type"))
	if !strings.Contains(ct, "text/event-stream") {
		b, readErr := io.ReadAll(resp.Body)
		sample.StreamMode = "non_sse"
		sample.EndToEndMillis = millis(time.Since(start))
		sample.TTFTMillis = nil
		sample.ITLMillis = nil
		sample.TPOTMillis = nil
		sample.OutputEvents = 0
		sample.ReasoningEvents = 0
		if readErr != nil {
			sample.Error = readErr.Error()
			sample.ErrorClass = "stream_read"
			return sample
		}
		content, exactTokens, usage, wireErr := completionContentAndUsage(b)
		sample.Usage = usage
		if wireErr != "" {
			sample.Error = wireErr
			sample.ErrorClass = "api_error"
			return sample
		}
		sample.Status = "ok"
		if exactTokens != nil {
			sample.OutputTokensExact = exactTokens
			sample.OutputTokenEstimate = *exactTokens
			sample.OutputTokenCountBasis = "usage.completion_tokens"
		} else {
			sample.OutputTokenEstimate = EstimateTokens(content)
			sample.OutputTokenCountBasis = "estimated_content_tokens"
		}
		return sample
	}

	sample.StreamMode = "sse"
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	var firstEvent, firstVisible, firstReasoning, last time.Time
	var content strings.Builder
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if data == "" {
			continue
		}
		if data == "[DONE]" {
			break
		}
		chunk, ok := streamChunk(data)
		if !ok {
			continue
		}
		if chunk.StreamError != "" {
			sample.EndToEndMillis = millis(time.Since(start))
			sample.Error = chunk.StreamError
			sample.ErrorClass = "stream_error"
			return sample
		}
		if chunk.OutputTokens != nil {
			sample.OutputTokensExact = chunk.OutputTokens
		}
		if chunk.Usage != nil {
			sample.Usage = chunk.Usage
		}
		if !chunk.hasAnyContent() {
			continue
		}
		now := time.Now()
		if chunk.HasVisibleContent && firstVisible.IsZero() {
			firstVisible = now
			ttft := millis(firstVisible.Sub(start))
			sample.TTFTMillis = &ttft
		}
		if chunk.HasReasoning && firstReasoning.IsZero() {
			firstReasoning = now
			rttft := millis(firstReasoning.Sub(start))
			sample.TTFTReasoningMillis = &rttft
		}
		if firstEvent.IsZero() {
			firstEvent = now
		} else {
			sample.ITLMillis = append(sample.ITLMillis, millis(now.Sub(last)))
		}
		last = now
		sample.OutputEvents++
		if chunk.HasReasoning {
			sample.ReasoningEvents++
		}
		content.WriteString(chunk.Content)
	}
	if err := sc.Err(); err != nil {
		sample.EndToEndMillis = millis(time.Since(start))
		sample.Error = err.Error()
		sample.ErrorClass = "stream_read"
		return sample
	}
	end := time.Now()
	sample.EndToEndMillis = millis(end.Sub(start))
	if sample.OutputTokensExact != nil {
		sample.OutputTokenEstimate = *sample.OutputTokensExact
		sample.OutputTokenCountBasis = "usage.completion_tokens"
	} else if sample.OutputEvents > 0 {
		sample.OutputTokenEstimate = sample.OutputEvents
		sample.OutputTokenCountBasis = "stream_content_events"
	} else {
		sample.OutputTokenEstimate = EstimateTokens(content.String())
		sample.OutputTokenCountBasis = "estimated_content_tokens"
	}
	if sample.OutputEvents > 1 && !firstEvent.IsZero() {
		divisor := float64(sample.OutputEvents - 1)
		if sample.OutputTokensExact != nil && *sample.OutputTokensExact > 1 && *sample.OutputTokensExact >= sample.OutputEvents {
			divisor = float64(*sample.OutputTokensExact - 1)
		}
		tpot := (float64(end.Sub(firstEvent)) / float64(time.Millisecond)) / divisor
		sample.TPOTMillis = floatPtr(tpot)
	}
	sample.Status = "ok"
	return sample
}

type servingStreamChunk struct {
	Content           string
	HasVisibleContent bool
	HasContent        bool
	HasReasoning      bool
	OutputTokens      *int
	Usage             *ServingUsage
	StreamError       string
}

func (c servingStreamChunk) hasAnyContent() bool {
	return c.HasVisibleContent || c.HasContent || c.HasReasoning
}

type servingUsageWire struct {
	PromptTokens        *int `json:"prompt_tokens"`
	InputTokens         *int `json:"input_tokens"`
	CompletionTokens    *int `json:"completion_tokens"`
	OutputTokens        *int `json:"output_tokens"`
	TotalTokens         *int `json:"total_tokens"`
	PromptTokensDetails *struct {
		CachedTokens *int `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
	InputTokensDetails *struct {
		CachedTokens *int `json:"cached_tokens"`
	} `json:"input_tokens_details"`
	CompletionTokensDetails *struct {
		ReasoningTokens *int `json:"reasoning_tokens"`
	} `json:"completion_tokens_details"`
	OutputTokensDetails *struct {
		ReasoningTokens *int `json:"reasoning_tokens"`
	} `json:"output_tokens_details"`
}

func (u *servingUsageWire) observed() *ServingUsage {
	if u == nil {
		return nil
	}
	cached := (*int)(nil)
	if u.PromptTokensDetails != nil && u.PromptTokensDetails.CachedTokens != nil {
		cached = intPtr(*u.PromptTokensDetails.CachedTokens)
	} else if u.InputTokensDetails != nil && u.InputTokensDetails.CachedTokens != nil {
		cached = intPtr(*u.InputTokensDetails.CachedTokens)
	}
	reasoning := (*int)(nil)
	if u.CompletionTokensDetails != nil && u.CompletionTokensDetails.ReasoningTokens != nil {
		reasoning = intPtr(*u.CompletionTokensDetails.ReasoningTokens)
	} else if u.OutputTokensDetails != nil && u.OutputTokensDetails.ReasoningTokens != nil {
		reasoning = intPtr(*u.OutputTokensDetails.ReasoningTokens)
	}
	return &ServingUsage{
		PromptTokens:     usageTokenCount(u.PromptTokens, u.InputTokens),
		CompletionTokens: usageTokenCount(u.CompletionTokens, u.OutputTokens),
		TotalTokens:      copyTokenCount(u.TotalTokens),
		CachedTokens:     cached,
		ReasoningTokens:  reasoning,
	}
}

func streamChunk(data string) (servingStreamChunk, bool) {
	var chunk struct {
		Choices []struct {
			Delta struct {
				Content          string `json:"content"`
				ReasoningContent string `json:"reasoning_content"`
				Reasoning        string `json:"reasoning"`
			} `json:"delta"`
			Text string `json:"text"`
		} `json:"choices"`
		Usage *servingUsageWire `json:"usage"`
		Error json.RawMessage   `json:"error"`
	}
	if err := json.Unmarshal([]byte(data), &chunk); err != nil {
		return servingStreamChunk{StreamError: fmt.Sprintf("malformed SSE JSON: %v", err)}, true
	}
	if errMsg := extractServingWireError(chunk.Error); errMsg != "" {
		return servingStreamChunk{StreamError: errMsg}, true
	}
	usage := chunk.Usage.observed()
	out := servingStreamChunk{Usage: usage}
	if usage != nil {
		out.OutputTokens = copyTokenCount(usage.CompletionTokens)
	}
	for _, ch := range chunk.Choices {
		reasoning := ch.Delta.ReasoningContent
		if reasoning == "" {
			reasoning = ch.Delta.Reasoning
		}
		visible := ch.Delta.Content
		if visible == "" {
			visible = ch.Text
		}
		if visible != "" || reasoning != "" {
			out.Content = reasoning + visible
			out.HasVisibleContent = strings.TrimSpace(visible) != ""
			out.HasContent = out.HasVisibleContent || reasoning != ""
			out.HasReasoning = reasoning != ""
			return out, true
		}
	}
	return out, out.OutputTokens != nil || out.Usage != nil
}

var servingNonceSeq atomic.Uint64

func nextServingNonce() string {
	seq := servingNonceSeq.Add(1)
	var b [6]byte
	_, _ = rand.Read(b[:])
	return fmt.Sprintf("%d-%s", seq, hex.EncodeToString(b[:]))
}

func withUniqueServingNonces(in []ServingRequest) []ServingRequest {
	out := make([]ServingRequest, len(in))
	for i, req := range in {
		cp := req
		if cp.Nonce == "" {
			cp.Nonce = nextServingNonce()
		}
		out[i] = cp
	}
	return out
}

func applyServingNonce(msgs []ChatMessage, nonce string) []ChatMessage {
	out := make([]ChatMessage, len(msgs))
	copy(out, msgs)
	tag := "\n[nonce:" + nonce + "]"
	for i := len(out) - 1; i >= 0; i-- {
		if out[i].Role == "user" {
			out[i].Content += tag
			return out
		}
	}
	return append(out, ChatMessage{Role: "user", Content: strings.TrimPrefix(tag, "\n")})
}

func completionContentAndUsage(data []byte) (string, *int, *ServingUsage, string) {
	var doc struct {
		Choices []struct {
			Message struct {
				Content          string `json:"content"`
				ReasoningContent string `json:"reasoning_content"`
				Reasoning        string `json:"reasoning"`
			} `json:"message"`
			Text string `json:"text"`
		} `json:"choices"`
		Usage *servingUsageWire `json:"usage"`
		Error json.RawMessage   `json:"error"`
	}
	if err := json.Unmarshal(data, &doc); err != nil {
		return string(data), nil, nil, ""
	}
	if errMsg := extractServingWireError(doc.Error); errMsg != "" {
		return "", nil, nil, errMsg
	}
	var b strings.Builder
	for _, ch := range doc.Choices {
		if ch.Message.ReasoningContent != "" {
			b.WriteString(ch.Message.ReasoningContent)
		} else if ch.Message.Reasoning != "" {
			b.WriteString(ch.Message.Reasoning)
		}
		b.WriteString(ch.Message.Content)
		b.WriteString(ch.Text)
	}
	usage := doc.Usage.observed()
	if usage == nil {
		return b.String(), nil, nil, ""
	}
	return b.String(), copyTokenCount(usage.CompletionTokens), usage, ""
}

func extractServingWireError(raw json.RawMessage) string {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) || bytes.Equal(trimmed, []byte(`""`)) || bytes.Equal(trimmed, []byte("false")) {
		return ""
	}
	var obj struct {
		Message string `json:"message"`
	}
	if err := json.Unmarshal(trimmed, &obj); err == nil && strings.TrimSpace(obj.Message) != "" {
		return strings.TrimSpace(obj.Message)
	}
	return string(trimmed)
}

func usageTokenCount(completionTokens, outputTokens *int) *int {
	if completionTokens != nil {
		return intPtr(*completionTokens)
	}
	if outputTokens != nil {
		return intPtr(*outputTokens)
	}
	return nil
}

func copyTokenCount(value *int) *int {
	if value == nil {
		return nil
	}
	return intPtr(*value)
}

func classifyServingRequestError(err error) string {
	if errors.Is(err, context.DeadlineExceeded) || errors.Is(err, context.Canceled) || os.IsTimeout(err) {
		return "timeout"
	}
	return "transport"
}

// ServingSLOs holds optional per-metric latency thresholds for the joint
// goodput definition adapted from vLLM's serving benchmark --goodput option
// (vllm/benchmarks/serve.py@975dca5, Apache-2.0; DistServe, arXiv:2401.09670):
// a request is good iff it meets every configured threshold, and thresholds
// that are not positive are ignored.
type ServingSLOs struct {
	TTFT     time.Duration // time to first token
	TPOT     time.Duration // time per output token
	EndToEnd time.Duration // total request latency
}

// AnySet reports whether at least one SLO threshold is configured.
func (s ServingSLOs) AnySet() bool {
	return s.TTFT > 0 || s.TPOT > 0 || s.EndToEnd > 0
}

// servingMetricWithin reports whether a measured millisecond value stays within
// slo. A missing or non-finite measurement fails closed: an unmeasured metric
// cannot certify a request as good.
func servingMetricWithin(value *float64, slo time.Duration) bool {
	if value == nil {
		return false
	}
	return servingFiniteNonnegative(*value) && *value <= float64(slo)/float64(time.Millisecond)
}

// servingJointWithin reports whether sample meets every configured SLO in slo,
// mirroring upstream's all-of check over the configured keys. With no
// threshold set, no request qualifies.
func servingJointWithin(sample ServingSample, slo ServingSLOs) bool {
	if !slo.AnySet() {
		return false
	}
	if slo.EndToEnd > 0 && !servingWithinSLO(sample.EndToEndMillis, slo.EndToEnd) {
		return false
	}
	if slo.TTFT > 0 && (sample.StreamMode == "non_sse" || !servingMetricWithin(sample.TTFTMillis, slo.TTFT)) {
		return false
	}
	if slo.TPOT > 0 && (sample.StreamMode == "non_sse" || !servingMetricWithin(sample.TPOTMillis, slo.TPOT)) {
		return false
	}
	return true
}

// FoldServingSamples folds samples under the legacy single end-to-end SLO: a
// request is good iff its end-to-end latency is within slo. It maps the single
// SLO onto the EndToEnd threshold of the joint definition, so results are
// identical to FoldServingSamplesWithSLOs(samples, wallSeconds,
// ServingSLOs{EndToEnd: slo}).
func FoldServingSamples(samples []ServingSample, wallSeconds float64, slo time.Duration) ServingStats {
	return foldServingSamples(samples, wallSeconds, func(s ServingSample) bool {
		return servingWithinSLO(s.EndToEndMillis, slo)
	}, slo > 0, "no positive end-to-end SLO configured", slo)
}

// FoldServingSamplesWithSLOs folds samples under the joint goodput definition
// adapted from vLLM's serving benchmark --goodput option
// (vllm/benchmarks/serve.py@975dca5, Apache-2.0; DistServe, arXiv:2401.09670):
// a request is good iff ttft<=TTFT AND tpot<=TPOT AND e2e<=EndToEnd over the
// configured thresholds, with unset thresholds ignored. When no threshold is
// set, GoodputRPS is not measured, matching upstream's omission of the
// goodput metric without a --goodput configuration. Exact-token SLO evidence
// keeps mapping to the EndToEnd threshold through the legacy single-SLO path.
func FoldServingSamplesWithSLOs(samples []ServingSample, wallSeconds float64, slo ServingSLOs) ServingStats {
	return foldServingSamples(samples, wallSeconds, func(s ServingSample) bool {
		return servingJointWithin(s, slo)
	}, slo.AnySet(), "no positive SLO configured", slo.EndToEnd)
}

func foldServingSamples(samples []ServingSample, wallSeconds float64, within func(ServingSample) bool, sloConfigured bool, noSLOReason string, evidenceSLO time.Duration) ServingStats {
	stats := ServingStats{
		Requests:        len(samples),
		TokenCountBasis: "stream_content_events",
	}
	var ttft, itl, tpot, e2e []float64
	var good, tokens int
	tokenBases := make(map[string]int)
	for _, s := range samples {
		if s.Status == "ok" {
			stats.OK++
			e2e = append(e2e, s.EndToEndMillis)
			if within(s) {
				good++
			}
			if s.StreamMode != "non_sse" {
				if s.TTFTMillis != nil {
					ttft = append(ttft, *s.TTFTMillis)
				}
				itl = append(itl, s.ITLMillis...)
				if s.TPOTMillis != nil {
					tpot = append(tpot, *s.TPOTMillis)
				}
			}
			tokens += s.OutputTokenEstimate
			tokenBases[servingSampleTokenBasis(s)]++
		} else {
			stats.Failed++
		}
	}
	stats.TokenCountBasis = servingStatsTokenBasis(tokenBases)
	setServingExactEvidence(&stats, samples, wallSeconds, evidenceSLO)
	stats.TTFTMillis = quantiles(ttft, "ms", "no streaming first-token measurements")
	stats.ITLMillis = quantiles(itl, "ms", "no inter-token measurements")
	stats.TPOTMillis = quantiles(tpot, "ms", "no TPOT measurements")
	stats.EndToEndMillis = quantiles(e2e, "ms", "no successful request latencies")
	throughputUnit := "output_token_estimate/s"
	if stats.TokenCountBasis != "mixed" {
		throughputUnit = stats.TokenCountBasis + "/s"
	}
	if servingFinitePositive(wallSeconds) && tokens > 0 {
		rate := float64(tokens) / wallSeconds
		if servingFiniteNonnegative(rate) {
			stats.ThroughputTokensS = measuredScalar(rate, throughputUnit, "")
		} else {
			stats.ThroughputTokensS = notMeasuredScalar(throughputUnit, "derived token throughput is not finite")
		}
	} else {
		stats.ThroughputTokensS = notMeasuredScalar(throughputUnit, "no output tokens measured")
	}
	if !sloConfigured {
		stats.GoodputRPS = notMeasuredScalar("requests/s", noSLOReason)
	} else if servingFinitePositive(wallSeconds) && stats.OK > 0 {
		rate := float64(good) / wallSeconds
		if servingFiniteNonnegative(rate) {
			stats.GoodputRPS = measuredScalar(rate, "requests/s", "")
		} else {
			stats.GoodputRPS = notMeasuredScalar("requests/s", "derived request goodput is not finite")
		}
	} else {
		stats.GoodputRPS = notMeasuredScalar("requests/s", "no successful requests measured")
	}
	stats.PrefixCacheHitRate = notMeasuredScalar("ratio", "no metrics URL configured")
	return stats
}

func servingSampleTokenBasis(s ServingSample) string {
	if s.OutputTokenCountBasis != "" {
		return s.OutputTokenCountBasis
	}
	if s.OutputTokensExact != nil {
		return "usage.completion_tokens"
	}
	if s.OutputEvents > 0 {
		return "stream_content_events"
	}
	return "estimated_content_tokens"
}

func servingStatsTokenBasis(counts map[string]int) string {
	if len(counts) == 0 {
		return "stream_content_events"
	}
	if len(counts) == 1 {
		for basis := range counts {
			return basis
		}
	}
	return "mixed"
}

func servingOursVsSGLangTax(tracks []ServingTrackResult) ServingTaxReport {
	report := ServingTaxReport{
		Status:         "not_measured",
		OursTrack:      TrackOurs,
		RawTrack:       TrackSGLang,
		SourceQuantile: "p50",
	}
	ours, okOurs := servingTrackResult(tracks, TrackOurs)
	raw, okRaw := servingTrackResult(tracks, TrackSGLang)
	if !okOurs {
		report.Reason = "ours track missing"
		return report
	}
	if !okRaw {
		report.Reason = "sglang raw track missing"
		return report
	}
	if ours.Status != "measured" {
		report.Reason = "ours track not measured"
		return report
	}
	if raw.Status != "measured" {
		report.Reason = "sglang raw track not measured"
		return report
	}

	report.Metrics = map[string]ServingTaxMetric{
		"ttft_ms":          servingTaxFromQuantile(ours.Stats.TTFTMillis, raw.Stats.TTFTMillis, "ms", "p50 latency missing"),
		"itl_ms":           servingTaxFromQuantile(ours.Stats.ITLMillis, raw.Stats.ITLMillis, "ms", "p50 latency missing"),
		"tpot_ms":          servingTaxFromQuantile(ours.Stats.TPOTMillis, raw.Stats.TPOTMillis, "ms", "p50 latency missing"),
		"end_to_end_ms":    servingTaxFromQuantile(ours.Stats.EndToEndMillis, raw.Stats.EndToEndMillis, "ms", "p50 latency missing"),
		"throughput_tok_s": servingThroughputTax(ours.Stats, raw.Stats),
		"goodput_rps":      servingTaxFromScalar(ours.Stats.GoodputRPS, raw.Stats.GoodputRPS, "requests/s", "goodput missing"),
	}
	for _, metric := range report.Metrics {
		if metric.Status == "measured" {
			report.Status = "measured"
			return report
		}
	}
	report.Reason = "no shared measured metrics"
	return report
}

func servingTrackResult(tracks []ServingTrackResult, want ServingTrack) (ServingTrackResult, bool) {
	for _, tr := range tracks {
		if tr.Track == want {
			return tr, true
		}
	}
	return ServingTrackResult{}, false
}

func servingTaxFromQuantile(ours, raw QuantileMetric, unit, reason string) ServingTaxMetric {
	return servingTaxValues(ours.P50, raw.P50, unit, reason)
}

// servingThroughputTax shares the sweep evaluator's unit/basis contract. Raw
// track observations remain available even when their comparison is unavailable.
func servingThroughputTax(ours, raw ServingStats) ServingTaxMetric {
	if !validServingSweepThroughputPair(ours.ThroughputTokensS.Unit, ours.TokenCountBasis) ||
		!validServingSweepThroughputPair(raw.ThroughputTokensS.Unit, raw.TokenCountBasis) {
		return ServingTaxMetric{Status: "not_measured", Reason: "throughput requires a recognized unit and matching non-mixed token count basis"}
	}
	if ours.ThroughputTokensS.Unit != raw.ThroughputTokensS.Unit || ours.TokenCountBasis != raw.TokenCountBasis {
		return ServingTaxMetric{Status: "not_measured", Reason: "throughput unit or token count basis differs between tracks"}
	}
	return servingTaxFromScalar(ours.ThroughputTokensS, raw.ThroughputTokensS, ours.ThroughputTokensS.Unit, "throughput missing")
}

func servingTaxFromScalar(ours, raw ScalarMetric, unit, reason string) ServingTaxMetric {
	if unit == "" || ours.Unit != unit || raw.Unit != unit {
		return ServingTaxMetric{Status: "not_measured", Reason: "scalar metric unit is missing or incompatible"}
	}
	if ours.Status != "measured" || raw.Status != "measured" {
		return ServingTaxMetric{Status: "not_measured", Unit: unit, Reason: reason}
	}
	return servingTaxValues(ours.Value, raw.Value, unit, reason)
}

func servingTaxValues(ours, raw *float64, unit, reason string) ServingTaxMetric {
	if ours == nil || raw == nil {
		return ServingTaxMetric{Status: "not_measured", Unit: unit, Reason: reason}
	}
	delta := round(*ours - *raw)
	metric := ServingTaxMetric{
		Status:       "measured",
		Unit:         unit,
		Ours:         floatPtr(*ours),
		Raw:          floatPtr(*raw),
		OursMinusRaw: &delta,
	}
	if *raw != 0 {
		ratio := round(*ours / *raw)
		metric.OursDivRaw = &ratio
	}
	return metric
}

func FetchPrefixCacheHitRate(ctx context.Context, client *http.Client, metricsURL string) ScalarMetric {
	if strings.TrimSpace(metricsURL) == "" {
		return notMeasuredScalar("ratio", "no metrics URL configured")
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, metricsURL, nil)
	if err != nil {
		return notMeasuredScalar("ratio", err.Error())
	}
	resp, err := client.Do(req)
	if err != nil {
		return notMeasuredScalar("ratio", err.Error())
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return notMeasuredScalar("ratio", resp.Status)
	}
	b, err := io.ReadAll(io.LimitReader(resp.Body, 2<<20))
	if err != nil {
		return notMeasuredScalar("ratio", err.Error())
	}
	value, source, ok := ParsePrefixCacheHitRateMetrics(string(b))
	if !ok {
		return notMeasuredScalar("ratio", "no prefix-cache hit-rate metric found")
	}
	m := measuredScalar(value, "ratio", source)
	return m
}

func ParsePrefixCacheHitRateMetrics(text string) (float64, string, bool) {
	known := []string{
		"vllm:gpu_prefix_cache_hit_rate",
		"vllm:cpu_prefix_cache_hit_rate",
		"vllm:prefix_cache_hit_rate",
		"sglang:prefix_cache_hit_rate",
		"sglang_prefix_cache_hit_rate",
		"fak_gateway_kv_prefix_hit_rate",
		"fak_gateway_kv_prefix_hit_ratio",
	}
	for _, line := range strings.Split(text, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		name := strings.SplitN(fields[0], "{", 2)[0]
		matched := false
		for _, k := range known {
			if name == k {
				matched = true
				break
			}
		}
		if !matched {
			continue
		}
		v, err := strconv.ParseFloat(fields[1], 64)
		if err != nil {
			continue
		}
		if v > 1 && v <= 100 {
			v = v / 100
		}
		return round(v), name, true
	}
	return 0, "", false
}

func quantiles(values []float64, unit, reason string) QuantileMetric {
	if len(values) == 0 {
		return notMeasuredQuantile(unit, reason)
	}
	sort.Float64s(values)
	return QuantileMetric{
		Status: "measured",
		Unit:   unit,
		P50:    floatPtr(percentileFloat(values, 0.50)),
		P90:    floatPtr(percentileFloat(values, 0.90)),
		P95:    floatPtr(percentileFloat(values, 0.95)),
		P99:    floatPtr(percentileFloat(values, 0.99)),
	}
}

func percentileFloat(sorted []float64, q float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	idx := int(math.Ceil(q*float64(len(sorted)))) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return sorted[idx]
}

func notMeasuredQuantile(unit, reason string) QuantileMetric {
	return QuantileMetric{Status: "not_measured", Unit: unit, Reason: reason}
}

func measuredScalar(value float64, unit, source string) ScalarMetric {
	return ScalarMetric{Status: "measured", Unit: unit, Value: floatPtr(value), Source: source}
}

func notMeasuredScalar(unit, reason string) ScalarMetric {
	return ScalarMetric{Status: "not_measured", Unit: unit, Reason: reason}
}

func floatPtr(v float64) *float64 {
	x := round(v)
	return &x
}

func positiveFloatPtr(v float64) *float64 {
	x := round(v)
	if x <= 0 && v > 0 {
		x = v
	}
	return &x
}

func intPtr(v int) *int {
	x := v
	return &x
}

func round(v float64) float64 {
	return math.Round(v*1000) / 1000
}

func millis(d time.Duration) float64 {
	return round(float64(d) / float64(time.Millisecond))
}

func DefaultServingArtifactPath(outDir, machineID, generatedAt string, tracks []ServingTrack) string {
	if outDir == "" {
		outDir = filepath.Join("experiments", "benchmark", "runs", "by-machine")
	}
	if machineID == "" {
		machineID = "unknown"
	}
	ts := generatedAt
	if parsed, err := time.Parse(time.RFC3339, generatedAt); err == nil {
		ts = parsed.UTC().Format("20060102T150405Z")
	}
	if ts == "" {
		ts = time.Now().UTC().Format("20060102T150405Z")
	}
	labels := make([]string, 0, len(tracks))
	for _, tr := range tracks {
		labels = append(labels, sanitizePathPart(string(tr)))
	}
	if len(labels) == 0 {
		labels = []string{"serving"}
	}
	return filepath.Join(outDir, sanitizePathPart(machineID), fmt.Sprintf("%s-serving-parity-%s", ts, strings.Join(labels, "-")), "result.json")
}

func WriteServingParityReport(rep *ServingParityReport, path string) error {
	if rep == nil {
		return errors.New("nil serving parity report")
	}
	rep.Artifact = path
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		return err
	}
	data, err := json.MarshalIndent(rep, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(data, '\n'), 0644)
}

func LoadServingParityReport(path string) (*ServingParityReport, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var rep ServingParityReport
	if err := json.Unmarshal(data, &rep); err != nil {
		return nil, err
	}
	return &rep, nil
}

func ClaimRequiresServingArtifact(text string) bool {
	lower := strings.ToLower(text)
	needles := []string{
		"parity or better",
		"parity-or-better",
		"parity with vllm",
		"parity with sglang",
		"vllm/sglang/native parity",
		"vllm/sGLang/native parity",
	}
	for _, needle := range needles {
		if strings.Contains(lower, strings.ToLower(needle)) {
			return true
		}
	}
	return false
}

func ValidateParityClaim(claim string, rep *ServingParityReport) error {
	if !ClaimRequiresServingArtifact(claim) {
		return nil
	}
	if rep == nil {
		return errors.New("parity-or-better claim requires a serving parity artifact")
	}
	if rep.Schema != ServingParitySchema {
		return fmt.Errorf("serving parity artifact schema = %q, want %q", rep.Schema, ServingParitySchema)
	}
	required := []ServingTrack{TrackVLLM, TrackSGLang, TrackFakFrontsFleet}
	for _, want := range required {
		if !rep.TrackMeasured(want) {
			return fmt.Errorf("parity-or-better claim requires measured %s track", want)
		}
	}
	return nil
}

func (r *ServingParityReport) TrackMeasured(track ServingTrack) bool {
	if r == nil {
		return false
	}
	for _, tr := range r.Tracks {
		if tr.Track == track && tr.Status == "measured" && tr.Stats.OK > 0 {
			return true
		}
	}
	return false
}

func sanitizePathPart(s string) string {
	s = strings.TrimSpace(strings.ToLower(s))
	if s == "" {
		return "unknown"
	}
	var b strings.Builder
	lastDash := false
	for _, r := range s {
		ok := (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9')
		if ok {
			b.WriteRune(r)
			lastDash = false
			continue
		}
		if !lastDash {
			b.WriteByte('-')
			lastDash = true
		}
	}
	out := strings.Trim(b.String(), "-")
	if out == "" {
		return "unknown"
	}
	return out
}
