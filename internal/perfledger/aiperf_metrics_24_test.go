package perfledger

import (
	"errors"
	"math"
	"strings"
	"testing"
)

func TestAIPerfMetrics24ExpositionSummaryAndGauge(t *testing.T) {
	stats := []PromStat{
		{
			Name:   "ttft_ms",
			Help:   "Time to first token in ms",
			Kind:   PromSummary,
			Labels: map[string]string{"model": "qwen3.8", "route": "local"},
			Sum:    1250.5,
			Count:  10,
			Quantiles: []PromQuantile{
				{Quantile: 0.99, Value: 210.25},
				{Quantile: 0.5, Value: 110.5},
			},
		},
		{
			Name:   "throughput_tps",
			Help:   "Output tokens per second",
			Kind:   PromGauge,
			Labels: map[string]string{"model": "qwen3.8"},
			Value:  84.2,
		},
	}

	got, err := FormatPrometheusExposition("aiperf", stats)
	if err != nil {
		t.Fatalf("FormatPrometheusExposition failed: %v", err)
	}

	wantSubstrings := []string{
		"# HELP aiperf_ttft_ms Time to first token in ms",
		"# TYPE aiperf_ttft_ms summary",
		`aiperf_ttft_ms{model="qwen3.8",quantile="0.5",route="local"} 110.5`,
		`aiperf_ttft_ms{model="qwen3.8",quantile="0.99",route="local"} 210.25`,
		`aiperf_ttft_ms_sum{model="qwen3.8",route="local"} 1250.5`,
		`aiperf_ttft_ms_count{model="qwen3.8",route="local"} 10`,
		"# HELP aiperf_throughput_tps Output tokens per second",
		"# TYPE aiperf_throughput_tps gauge",
		`aiperf_throughput_tps{model="qwen3.8"} 84.2`,
	}
	for _, want := range wantSubstrings {
		if !strings.Contains(got, want) {
			t.Errorf("exposition missing %q\ngot:\n%s", want, got)
		}
	}
}

func TestAIPerfMetrics24EscapingSpecialFloatsAndInvalidName(t *testing.T) {
	stats := []PromStat{
		{
			Name:   "edge_gauge",
			Help:   "line1\nline2\\slash",
			Kind:   PromGauge,
			Labels: map[string]string{"note": "a\"b\\c\nd"},
			Value:  math.Inf(1),
		},
	}
	got, err := FormatPrometheusExposition("", stats)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !strings.Contains(got, `# HELP edge_gauge line1\nline2\\slash`) {
		t.Errorf("help escaping wrong: %s", got)
	}
	if !strings.Contains(got, `edge_gauge{note="a\"b\\c\nd"} +Inf`) {
		t.Errorf("label/float escaping wrong: %s", got)
	}

	_, err = FormatPrometheusExposition("", []PromStat{{Name: "123bad", Kind: PromGauge}})
	if !errors.Is(err, ErrInvalidPromMetricName) {
		t.Fatalf("expected ErrInvalidPromMetricName, got %v", err)
	}
}
