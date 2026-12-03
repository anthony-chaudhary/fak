package perfledger

import (
	"errors"
	"fmt"
	"math"
	"strings"
)

// ServerMetricKind identifies the Prometheus metric family type.
type ServerMetricKind string

const (
	ServerMetricCounter   ServerMetricKind = "counter"
	ServerMetricGauge     ServerMetricKind = "gauge"
	ServerMetricHistogram ServerMetricKind = "histogram"
)

// NeutralServerMetricName identifies a backend-agnostic inference server metric.
type NeutralServerMetricName string

const (
	NeutralPromptTokensTotal       NeutralServerMetricName = "prompt_tokens_total"
	NeutralGenerationTokensTotal   NeutralServerMetricName = "generation_tokens_total"
	NeutralRequestsSuccessTotal    NeutralServerMetricName = "requests_success_total"
	NeutralRequestsRunning         NeutralServerMetricName = "requests_running"
	NeutralRequestsWaiting         NeutralServerMetricName = "requests_waiting"
	NeutralKVCacheUsagePct         NeutralServerMetricName = "kv_cache_usage_pct"
	NeutralPrefixCacheHitsTotal    NeutralServerMetricName = "prefix_cache_hits_total"
	NeutralPrefixCacheQueriesTotal NeutralServerMetricName = "prefix_cache_queries_total"
	NeutralPrefixCacheHitRatePct   NeutralServerMetricName = "prefix_cache_hit_rate_pct"
)

var (
	// ErrServerMetricTypeMismatch is returned when an observed sample's
	// Prometheus kind disagrees with the expected counter or gauge kind.
	ErrServerMetricTypeMismatch = errors.New("perfledger: server metric kind mismatch")
	// ErrInvalidCounterDelta is returned when a counter delta rate cannot be
	// computed (e.g., non-positive elapsed time or counter reset).
	ErrInvalidCounterDelta = errors.New("perfledger: invalid counter delta or elapsed interval")
)

// RawServerMetric is a single scraped Prometheus sample.
type RawServerMetric struct {
	Name  string
	Kind  ServerMetricKind
	Value float64
}

// ServerMetricChain maps a neutral metric to an ordered vLLM-first,
// SGLang-fallback candidate list with an expected metric kind.
type ServerMetricChain struct {
	Neutral      NeutralServerMetricName
	ExpectedKind ServerMetricKind
	Candidates   []string
	IsRatioPct   bool
}

// DefaultServerMetricChains defines the canonical vLLM-first, SGLang-fallback
// mapping chains. Candidate names are normalized without the `_total` suffix
// because Prometheus text parsers strip `_total` from counter names.
var DefaultServerMetricChains = []ServerMetricChain{
	{
		Neutral:      NeutralPromptTokensTotal,
		ExpectedKind: ServerMetricCounter,
		Candidates:   []string{"vllm:prompt_tokens", "sglang:prompt_tokens"},
	},
	{
		Neutral:      NeutralGenerationTokensTotal,
		ExpectedKind: ServerMetricCounter,
		Candidates:   []string{"vllm:generation_tokens", "sglang:generation_tokens"},
	},
	{
		Neutral:      NeutralRequestsSuccessTotal,
		ExpectedKind: ServerMetricCounter,
		Candidates:   []string{"vllm:request_success", "sglang:num_requests_completed"},
	},
	{
		Neutral:      NeutralRequestsRunning,
		ExpectedKind: ServerMetricGauge,
		Candidates:   []string{"vllm:num_requests_running", "sglang:num_running_reqs"},
	},
	{
		Neutral:      NeutralRequestsWaiting,
		ExpectedKind: ServerMetricGauge,
		Candidates:   []string{"vllm:num_requests_waiting", "sglang:num_queue_reqs"},
	},
	{
		Neutral:      NeutralKVCacheUsagePct,
		ExpectedKind: ServerMetricGauge,
		Candidates:   []string{"vllm:gpu_cache_usage_perc", "vllm:kv_cache_usage_perc", "sglang:token_usage"},
		IsRatioPct:   true,
	},
	{
		Neutral:      NeutralPrefixCacheHitsTotal,
		ExpectedKind: ServerMetricCounter,
		Candidates:   []string{"vllm:prefix_cache_hits", "sglang:cache_hit_num_tokens", "sglang:cached_tokens"},
	},
	{
		Neutral:      NeutralPrefixCacheQueriesTotal,
		ExpectedKind: ServerMetricCounter,
		Candidates:   []string{"vllm:prefix_cache_queries", "sglang:cache_query_num_tokens"},
	},
}

// NormalizeServerMetricName strips a trailing `_total` suffix (matching
// Prometheus parser normalization) and trims whitespace.
func NormalizeServerMetricName(name string) string {
	trimmed := strings.TrimSpace(name)
	return strings.TrimSuffix(trimmed, "_total")
}

// CounterDeltaRate computes (curr - prev) / elapsedSeconds for monotonic counters.
// It rejects non-positive elapsedSeconds, NaN/Inf inputs, and counter resets (curr < prev).
func CounterDeltaRate(prev, curr, elapsedSeconds float64) (float64, error) {
	if elapsedSeconds <= 0 || math.IsNaN(elapsedSeconds) || math.IsInf(elapsedSeconds, 0) {
		return 0, fmt.Errorf("%w: elapsedSeconds=%v", ErrInvalidCounterDelta, elapsedSeconds)
	}
	if math.IsNaN(prev) || math.IsNaN(curr) || math.IsInf(prev, 0) || math.IsInf(curr, 0) {
		return 0, fmt.Errorf("%w: non-finite counter value", ErrInvalidCounterDelta)
	}
	if curr < prev {
		return 0, fmt.Errorf("%w: counter reset (%v < %v)", ErrInvalidCounterDelta, curr, prev)
	}
	return (curr - prev) / elapsedSeconds, nil
}

// ComputeCacheHitRatePct computes (hits / queries) * 100 clamped to [0, 100].
// Non-positive queries returns 0.
func ComputeCacheHitRatePct(hits, queries float64) (float64, error) {
	if math.IsNaN(hits) || math.IsNaN(queries) || math.IsInf(hits, 0) || math.IsInf(queries, 0) {
		return 0, fmt.Errorf("%w: non-finite cache hit/query count", ErrInvalidCounterDelta)
	}
	if queries <= 0 || hits <= 0 {
		return 0, nil
	}
	pct := (hits / queries) * 100.0
	if pct > 100.0 {
		return 100.0, nil
	}
	if pct < 0 {
		return 0, nil
	}
	return pct, nil
}

// NeutralServerSnapshot holds mapped neutral server metrics, derived counter
// delta rates (per second), and which raw metric name satisfied each chain.
type NeutralServerSnapshot struct {
	Values       map[NeutralServerMetricName]float64
	RatesPerSec  map[NeutralServerMetricName]float64
	MatchedNames map[NeutralServerMetricName]string
}

// MapServerMetrics resolves DefaultServerMetricChains against samples using
// vLLM-first/SGLang-fallback ordering, enforces counter-vs-gauge type guards,
// computes counter-delta rates when prevCounters and elapsedSeconds > 0 are
// provided, and derives prefix_cache_hit_rate_pct capped at 100%.
func MapServerMetrics(samples []RawServerMetric, elapsedSeconds float64, prevCounters map[NeutralServerMetricName]float64) (NeutralServerSnapshot, error) {
	byName := make(map[string]RawServerMetric, len(samples))
	for _, s := range samples {
		norm := NormalizeServerMetricName(s.Name)
		if norm == "" {
			continue
		}
		byName[norm] = s
	}

	snap := NeutralServerSnapshot{
		Values:       make(map[NeutralServerMetricName]float64),
		RatesPerSec:  make(map[NeutralServerMetricName]float64),
		MatchedNames: make(map[NeutralServerMetricName]string),
	}

	for _, chain := range DefaultServerMetricChains {
		for _, cand := range chain.Candidates {
			normCand := NormalizeServerMetricName(cand)
			sample, ok := byName[normCand]
			if !ok {
				continue
			}
			if sample.Kind != chain.ExpectedKind {
				return NeutralServerSnapshot{}, fmt.Errorf("%w: %s expected %s, got %s",
					ErrServerMetricTypeMismatch, sample.Name, chain.ExpectedKind, sample.Kind)
			}

			val := sample.Value
			if chain.IsRatioPct && val >= 0 && val <= 1.0 {
				val *= 100.0
			}
			snap.Values[chain.Neutral] = val
			snap.MatchedNames[chain.Neutral] = normCand

			if chain.ExpectedKind == ServerMetricCounter && elapsedSeconds > 0 && prevCounters != nil {
				if prev, hasPrev := prevCounters[chain.Neutral]; hasPrev {
					rate, err := CounterDeltaRate(prev, val, elapsedSeconds)
					if err != nil {
						return NeutralServerSnapshot{}, err
					}
					snap.RatesPerSec[chain.Neutral] = rate
				}
			}
			break
		}
	}

	hits, hasHits := snap.Values[NeutralPrefixCacheHitsTotal]
	queries, hasQueries := snap.Values[NeutralPrefixCacheQueriesTotal]
	if hasHits && hasQueries {
		hitRate, err := ComputeCacheHitRatePct(hits, queries)
		if err != nil {
			return NeutralServerSnapshot{}, err
		}
		snap.Values[NeutralPrefixCacheHitRatePct] = hitRate
	}

	return snap, nil
}
