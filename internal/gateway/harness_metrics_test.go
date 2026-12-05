package gateway

import (
	"strings"
	"testing"
)

func TestWriteHarnessMetricsNoFabricatedToolCallSeries(t *testing.T) {
	var m gatewayMetrics
	var b strings.Builder
	m.writeHarnessMetrics(&b)
	if strings.Contains(b.String(), "fak_harness_tool_") {
		t.Fatalf("fabricated fak_harness_tool_* series present in /metrics render:\n%s", b.String())
	}
}

func TestWriteHarnessMetricsNoProviderRendersNothing(t *testing.T) {
	var m gatewayMetrics
	var b strings.Builder
	m.writeHarnessMetrics(&b)
	if got := b.String(); got != "" {
		t.Fatalf("writeHarnessMetrics with no provider must render nothing, got %q", got)
	}
}
