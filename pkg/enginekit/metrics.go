package enginekit

import (
	"sync"
	"time"
)

type MetricsSnapshot struct {
	DecodeTokPerSec   float64 `json:"decode_tok_per_sec"`
	TTFTMs            float64 `json:"ttft_ms"`
	TPOTMs            float64 `json:"tpot_ms"`
	KVHitRate         float64 `json:"kv_hit_rate"`
	VRAMBytes         int64   `json:"vram_bytes"`
	ActiveConcurrency int     `json:"active_concurrency"`
	TotalRequests     int64   `json:"total_requests"`
	TotalTokens       int64   `json:"total_tokens"`
}

type runnerMetrics struct {
	mu                sync.Mutex
	activeConcurrency int
	totalRequests     int64
	totalTokens       int64
	ttftSumMs         float64
	tpotSumMs         float64
	kvHitRateSum      float64
	decodeSecondsSum  float64
	vramBytes         int64
}

func (m *runnerMetrics) begin() {
	m.mu.Lock()
	m.activeConcurrency++
	m.mu.Unlock()
}

func (m *runnerMetrics) end() {
	m.mu.Lock()
	if m.activeConcurrency > 0 {
		m.activeConcurrency--
	}
	m.mu.Unlock()
}

func (m *runnerMetrics) record(dec DecodeResult, elapsed time.Duration) {
	m.mu.Lock()
	m.totalRequests++
	m.totalTokens += int64(dec.Tokens)
	m.ttftSumMs += dec.TTFTMs
	m.tpotSumMs += dec.TauMsPerTok
	m.kvHitRateSum += dec.KVHitRate
	if elapsed > 0 {
		m.decodeSecondsSum += elapsed.Seconds()
	}
	if dec.VRAMBytes > 0 {
		m.vramBytes = dec.VRAMBytes
	}
	m.mu.Unlock()
}

func (m *runnerMetrics) recordVRAMBytes(bytes int64) {
	m.mu.Lock()
	m.vramBytes = bytes
	m.mu.Unlock()
}

func (m *runnerMetrics) snapshot() MetricsSnapshot {
	m.mu.Lock()
	defer m.mu.Unlock()

	snap := MetricsSnapshot{
		VRAMBytes:         m.vramBytes,
		ActiveConcurrency: m.activeConcurrency,
		TotalRequests:     m.totalRequests,
		TotalTokens:       m.totalTokens,
	}
	if m.totalRequests > 0 {
		n := float64(m.totalRequests)
		snap.TTFTMs = m.ttftSumMs / n
		snap.TPOTMs = m.tpotSumMs / n
		snap.KVHitRate = m.kvHitRateSum / n
	}
	if snap.TPOTMs > 0 {
		snap.DecodeTokPerSec = 1000.0 / snap.TPOTMs
	} else if m.decodeSecondsSum > 0 && m.totalTokens > 0 {
		snap.DecodeTokPerSec = float64(m.totalTokens) / m.decodeSecondsSum
	}
	return snap
}

func (r *Runner) Metrics() MetricsSnapshot {
	return r.metrics.snapshot()
}

func (r *Runner) RecordVRAMBytes(bytes int64) {
	r.metrics.recordVRAMBytes(bytes)
}
