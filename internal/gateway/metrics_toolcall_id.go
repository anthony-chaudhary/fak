package gateway

import (
	"fmt"
	"sort"
	"strings"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

// toolCallIDMetrics carries the two tool-call id invariant signals (see
// docs/notes/TOOL-CALL-ID-INVARIANT.md). Both stay zero on a healthy front door
// except reminted, which counts the ids the wire had to replace.
type toolCallIDMetrics struct {
	mu             sync.Mutex
	reminted       map[string]uint64
	dupTranscripts uint64
}

// recordToolCallRemints adds n re-minted tool-call ids, labeled by the wire that
// rendered them. A nil receiver or n <= 0 is a no-op.
func (m *gatewayMetrics) recordToolCallRemints(wire string, n int) {
	if m == nil || n <= 0 {
		return
	}
	m.toolCallIDs.mu.Lock()
	defer m.toolCallIDs.mu.Unlock()
	if m.toolCallIDs.reminted == nil {
		m.toolCallIDs.reminted = make(map[string]uint64)
	}
	m.toolCallIDs.reminted[wire] += uint64(n)
}

// recordInboundToolCallIDs counts an inbound request whose transcript already names
// one tool-call id on more than one assistant call.
func (m *gatewayMetrics) recordInboundToolCallIDs(messages []agent.Message) {
	if m == nil || len(agent.DuplicateToolCallIDs(messages)) == 0 {
		return
	}
	m.toolCallIDs.mu.Lock()
	defer m.toolCallIDs.mu.Unlock()
	m.toolCallIDs.dupTranscripts++
}

// writeToolCallIDMetrics writes fak_gateway_tool_call_id_reminted_total{wire} and
// fak_gateway_inbound_duplicate_tool_call_id_total.
func (m *gatewayMetrics) writeToolCallIDMetrics(b *strings.Builder) {
	m.toolCallIDs.mu.Lock()
	wires := make([]string, 0, len(m.toolCallIDs.reminted))
	counts := make(map[string]uint64, len(m.toolCallIDs.reminted))
	for w, n := range m.toolCallIDs.reminted {
		wires = append(wires, w)
		counts[w] = n
	}
	dup := m.toolCallIDs.dupTranscripts
	m.toolCallIDs.mu.Unlock()
	sort.Strings(wires)
	writeHelpType(b, "fak_gateway_tool_call_id_reminted_total", "Tool-call ids the wire replaced with a fresh id so every id is unique across the conversation, by wire. Non-zero is normal when an upstream reuses ids.", "counter")
	if len(wires) == 0 {
		fmt.Fprintf(b, "fak_gateway_tool_call_id_reminted_total{wire=\"none\"} 0\n")
	}
	for _, w := range wires {
		fmt.Fprintf(b, "fak_gateway_tool_call_id_reminted_total{wire=%q} %d\n", w, counts[w])
	}
	writeCounter(b, "fak_gateway_inbound_duplicate_tool_call_id_total", "Inbound requests whose transcript already names one tool-call id on more than one assistant call. Should be 0 on a healthy front door; non-zero means a stale front door or a wire that bypasses agent.UniqueToolCallIDs.", int64(dup))
}
