package gateway

import (
	"strings"
	"testing"
	"time"
)

func TestFakVerbCallsCounterRenders(t *testing.T) {
	m := newGatewayMetrics(time.Unix(0, 0))

	var b0 strings.Builder
	m.writeDenyAllMetrics(&b0)
	if !strings.Contains(b0.String(), "fak_mcp_verb_calls_total 0") {
		t.Fatalf("fresh metrics did not show fak_mcp_verb_calls_total 0:\n%s", b0.String())
	}

	m.observeFakVerbCall()
	m.observeFakVerbCall()
	m.observeFakVerbCall()

	var b3 strings.Builder
	m.writeDenyAllMetrics(&b3)
	if !strings.Contains(b3.String(), "fak_mcp_verb_calls_total 3") {
		t.Fatalf("after 3 calls, metrics did not show fak_mcp_verb_calls_total 3:\n%s", b3.String())
	}
}

func TestFakVerbCallsNilSafe(t *testing.T) {
	var m *gatewayMetrics
	m.observeFakVerbCall() // must not panic
	if got := m.fakVerbCallsSnapshot(); got != 0 {
		t.Fatalf("nil snapshot = %d, want 0", got)
	}
}
