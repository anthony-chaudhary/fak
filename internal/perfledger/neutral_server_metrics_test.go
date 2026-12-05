package perfledger

import (
	"errors"
	"math"
	"testing"
)

func TestServerMetricMap_VLLMFirstAndSGLangFallback(t *testing.T) {
	// vLLM-first takes precedence when both vLLM and SGLang are present;
	// `_total` suffix is stripped by normalization.
	samples := []RawServerMetric{
		{Name: "vllm:prompt_tokens_total", Kind: ServerMetricCounter, Value: 1500},
		{Name: "sglang:prompt_tokens_total", Kind: ServerMetricCounter, Value: 999},
		{Name: "sglang:num_running_reqs", Kind: ServerMetricGauge, Value: 7},
		{Name: "vllm:prefix_cache_hits_total", Kind: ServerMetricCounter, Value: 120},
		{Name: "vllm:prefix_cache_queries_total", Kind: ServerMetricCounter, Value: 100}, // >100% raw ratio must cap at 100%
	}
	prev := map[NeutralServerMetricName]float64{
		NeutralPromptTokensTotal: 500,
	}

	snap, err := MapServerMetrics(samples, 10.0, prev)
	if err != nil {
		t.Fatalf("MapServerMetrics failed: %v", err)
	}
	if snap.MatchedNames[NeutralPromptTokensTotal] != "vllm:prompt_tokens" {
		t.Fatalf("expected vLLM-first match, got %q", snap.MatchedNames[NeutralPromptTokensTotal])
	}
	if snap.Values[NeutralPromptTokensTotal] != 1500 {
		t.Fatalf("want prompt_tokens=1500, got %v", snap.Values[NeutralPromptTokensTotal])
	}
	if math.Abs(snap.RatesPerSec[NeutralPromptTokensTotal]-100.0) > 1e-9 {
		t.Fatalf("want rate 100 tok/s, got %v", snap.RatesPerSec[NeutralPromptTokensTotal])
	}
	if snap.MatchedNames[NeutralRequestsRunning] != "sglang:num_running_reqs" || snap.Values[NeutralRequestsRunning] != 7 {
		t.Fatalf("expected SGLang fallback for requests_running=7, got %q=%v",
			snap.MatchedNames[NeutralRequestsRunning], snap.Values[NeutralRequestsRunning])
	}
	if snap.Values[NeutralPrefixCacheHitRatePct] != 100.0 {
		t.Fatalf("expected hit rate capped at 100.0%%, got %v", snap.Values[NeutralPrefixCacheHitRatePct])
	}
}

func TestServerMetricMap_TypeGuardsAndCounterReset(t *testing.T) {
	// Counter metric reported as gauge must fail type guard.
	_, err := MapServerMetrics([]RawServerMetric{
		{Name: "vllm:prompt_tokens_total", Kind: ServerMetricGauge, Value: 10},
	}, 1.0, nil)
	if !errors.Is(err, ErrServerMetricTypeMismatch) {
		t.Fatalf("want ErrServerMetricTypeMismatch for counter-as-gauge, got %v", err)
	}

	// Gauge metric reported as counter must fail type guard.
	_, err = MapServerMetrics([]RawServerMetric{
		{Name: "sglang:num_queue_reqs", Kind: ServerMetricCounter, Value: 3},
	}, 1.0, nil)
	if !errors.Is(err, ErrServerMetricTypeMismatch) {
		t.Fatalf("want ErrServerMetricTypeMismatch for gauge-as-counter, got %v", err)
	}

	// Counter reset (curr < prev) must fail.
	_, err = MapServerMetrics([]RawServerMetric{
		{Name: "vllm:prompt_tokens_total", Kind: ServerMetricCounter, Value: 50},
	}, 5.0, map[NeutralServerMetricName]float64{
		NeutralPromptTokensTotal: 100,
	})
	if !errors.Is(err, ErrInvalidCounterDelta) {
		t.Fatalf("want ErrInvalidCounterDelta on counter reset, got %v", err)
	}
}
