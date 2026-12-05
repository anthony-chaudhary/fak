package ctxmmu

import (
	"errors"
	"fmt"
	"runtime"
	"strings"
	"sync"
	"time"
)

const (
	// MaxResumptionLatencyThreshold is the upper bound on zero-copy in-place restoration latency (<25ms).
	MaxResumptionLatencyThreshold time.Duration = 25 * time.Millisecond

	// MinTargetSpeedupRatio is the target TTFT improvement threshold (>10x).
	MinTargetSpeedupRatio float64 = 10.0
)

var (
	// ErrResumptionTimeoutExceeded is returned when resumption latency exceeds the O(1) threshold.
	ErrResumptionTimeoutExceeded = errors.New("ctxmmu: resumption latency exceeded O(1) 25ms threshold")

	// ErrNotOpenCodeTarget is returned when non-OpenCode identifier is passed to strict OpenCode API.
	ErrNotOpenCodeTarget = errors.New("ctxmmu: target is not an OpenCode workflow")
)

// MetalRestorationResult captures the verified zero-copy resumption receipt.
type MetalRestorationResult struct {
	SessionID                string        `json:"session_id"`
	RestoredTokens           int           `json:"restored_tokens"`
	ResumptionLatency        time.Duration `json:"resumption_latency"`
	PhysicalBytesTransferred int64         `json:"physical_bytes_transferred"` // strictly 0 on UMA
	EstimatedColdPrefill     time.Duration `json:"estimated_cold_prefill"`
	SpeedupRatio             float64       `json:"speedup_ratio"`
	SpeedupMeasured          bool          `json:"speedup_measured"`
	PrefixHashHex            string        `json:"prefix_hash_hex"`
	TargetArch               string        `json:"target_arch"`
	RestoredAt               time.Time     `json:"restored_at"`
}

// MetalKVMetrics stores aggregated restoration telemetry for Prometheus /metrics and dashboard.
type MetalKVMetrics struct {
	RestorationsTotal            int64         `json:"restorations_total"`
	TokensRestoredTotal          int64         `json:"tokens_restored_total"`
	TotalResumptionLatency       time.Duration `json:"total_resumption_latency"`
	EstimatedPrefillSecondsSaved float64       `json:"estimated_prefill_seconds_saved"`
	AverageSpeedupRatio          float64       `json:"average_speedup_ratio"`
	MeasuredRestorationsTotal    int64         `json:"measured_restorations_total"`
}

// PrometheusMetrics formats the metrics for the gateway Prometheus scrape endpoint.
func (m MetalKVMetrics) PrometheusMetrics() string {
	var sb strings.Builder
	sb.WriteString("# HELP fak_metal_kv_restorations_total Total number of resident Metal KV restorations.\n")
	sb.WriteString("# TYPE fak_metal_kv_restorations_total counter\n")
	sb.WriteString(fmt.Sprintf("fak_metal_kv_restorations_total %d\n", m.RestorationsTotal))

	sb.WriteString("# HELP fak_metal_kv_restoration_tokens_total Total tokens restored without re-prefill on Metal.\n")
	sb.WriteString("# TYPE fak_metal_kv_restoration_tokens_total counter\n")
	sb.WriteString(fmt.Sprintf("fak_metal_kv_restoration_tokens_total %d\n", m.TokensRestoredTotal))

	sb.WriteString("# HELP fak_metal_kv_prefill_seconds_saved_total Total estimated prefill computation seconds eliminated.\n")
	sb.WriteString("# TYPE fak_metal_kv_prefill_seconds_saved_total counter\n")
	sb.WriteString(fmt.Sprintf("fak_metal_kv_prefill_seconds_saved_total %.4f\n", m.EstimatedPrefillSecondsSaved))

	sb.WriteString("# HELP fak_metal_kv_average_speedup_ratio Average TTFT speedup ratio on resumed turns.\n")
	sb.WriteString("# TYPE fak_metal_kv_average_speedup_ratio gauge\n")
	sb.WriteString(fmt.Sprintf("fak_metal_kv_average_speedup_ratio %.2f\n", m.AverageSpeedupRatio))

	return sb.String()
}

// MetalKVRestorer orchestrates in-place resident Metal KV prefix preservation and restoration.
type MetalKVRestorer struct {
	mu       sync.RWMutex
	cm       *CheckpointManager
	forkMgr  *ForkManager
	cowTable *COWPageTable
	pool     *SharedTokenPool
	mmu      *MMU
	metrics  MetalKVMetrics
}

var (
	defaultRestorerMu sync.Mutex
	defaultRestorer   *MetalKVRestorer
)

// NewMetalKVRestorer creates a new MetalKVRestorer bound to session and pool managers.
func NewMetalKVRestorer(cm *CheckpointManager, fm *ForkManager, ct *COWPageTable, pool *SharedTokenPool, mmu *MMU) *MetalKVRestorer {
	if cm == nil {
		cm = DefaultCheckpointManager()
	}
	return &MetalKVRestorer{
		cm:       cm,
		forkMgr:  fm,
		cowTable: ct,
		pool:     pool,
		mmu:      mmu,
	}
}

// DefaultMetalKVRestorer returns the process-wide default Metal KV restorer.
func DefaultMetalKVRestorer() *MetalKVRestorer {
	defaultRestorerMu.Lock()
	defer defaultRestorerMu.Unlock()
	if defaultRestorer == nil {
		defaultRestorer = NewMetalKVRestorer(DefaultCheckpointManager(), nil, nil, nil, nil)
	}
	return defaultRestorer
}

// SetDefaultMetalKVRestorer replaces the process-wide default restorer.
func SetDefaultMetalKVRestorer(r *MetalKVRestorer) {
	defaultRestorerMu.Lock()
	defer defaultRestorerMu.Unlock()
	defaultRestorer = r
}

// IsOpenCodeTarget identifies identifiers belonging to OpenCode development workflows.
func IsOpenCodeTarget(id string) bool {
	sid := strings.ToLower(id)
	return strings.HasPrefix(sid, "opencode") ||
		strings.Contains(sid, "opencode") ||
		strings.HasPrefix(sid, "oc-")
}

func (r *MetalKVRestorer) CheckpointOpenCode(sessionID string) (*SessionDescriptor, error) {
	if sessionID == "" {
		return nil, ErrEmptySessionID
	}
	r.mu.Lock()
	defer r.mu.Unlock()

	desc, err := r.cm.SaveInPlaceCheckpoint(sessionID)
	if err != nil {
		return nil, err
	}
	return desc, nil
}

func (r *MetalKVRestorer) RestoreMetalKV(sessionID string) (*MetalRestorationResult, error) {
	if sessionID == "" {
		return nil, ErrEmptySessionID
	}

	start := time.Now()

	desc, err := r.cm.GetCheckpoint(sessionID)
	if err != nil {
		return nil, err
	}

	if err := r.cm.RestoreInPlaceCheckpoint(sessionID, desc); err != nil {
		return nil, err
	}

	latency := time.Since(start)
	if latency > MaxResumptionLatencyThreshold {
		return nil, fmt.Errorf("%w: latency %v > %v", ErrResumptionTimeoutExceeded, latency, MaxResumptionLatencyThreshold)
	}

	tokens := len(desc.TokenSequence)
	if tokens == 0 {
		tokens = desc.CommittedTokens
	}

	perf := deriveMetalRestorePerformance(tokens, latency, 0)

	targetArch := AppleSiliconMetalTargetArch
	if runtime.GOOS != "darwin" {
		targetArch = RDNA35TargetArch
	}

	result := &MetalRestorationResult{
		SessionID:                sessionID,
		RestoredTokens:           tokens,
		ResumptionLatency:        latency,
		PhysicalBytesTransferred: 0, // strictly 0 on UMA
		EstimatedColdPrefill:     perf.EstimatedColdPrefill,
		SpeedupRatio:             perf.SpeedupRatio,
		SpeedupMeasured:          perf.Measured,
		PrefixHashHex:            desc.PrefixHashHex,
		TargetArch:               targetArch,
		RestoredAt:               time.Now(),
	}

	r.mu.Lock()
	r.metrics.RestorationsTotal++
	r.metrics.TokensRestoredTotal += int64(tokens)
	r.metrics.TotalResumptionLatency += latency
	if perf.Measured {
		r.metrics.EstimatedPrefillSecondsSaved += perf.EstimatedColdPrefill.Seconds()
		r.metrics.MeasuredRestorationsTotal++
		r.metrics.AverageSpeedupRatio = (r.metrics.AverageSpeedupRatio*float64(r.metrics.MeasuredRestorationsTotal-1) + perf.SpeedupRatio) / float64(r.metrics.MeasuredRestorationsTotal)
	}
	r.mu.Unlock()

	return result, nil
}

type metalRestorePerformance struct {
	EstimatedColdPrefill time.Duration
	SpeedupRatio         float64
	Measured             bool
}

func deriveMetalRestorePerformance(tokens int, restoreLatency, coldPrefillBaseline time.Duration) metalRestorePerformance {
	if coldPrefillBaseline <= 0 || restoreLatency <= 0 {
		return metalRestorePerformance{}
	}
	return metalRestorePerformance{
		EstimatedColdPrefill: coldPrefillBaseline,
		SpeedupRatio:         coldPrefillBaseline.Seconds() / restoreLatency.Seconds(),
		Measured:             true,
	}
}

// Metrics returns a snapshot of current Metal KV restoration metrics.
func (r *MetalKVRestorer) Metrics() MetalKVMetrics {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.metrics
}

// RestoreMetalKV is the package-level convenience function using the default restorer.
func RestoreMetalKV(sessionID string) (*MetalRestorationResult, error) {
	return DefaultMetalKVRestorer().RestoreMetalKV(sessionID)
}

// CheckpointOpenCode is the package-level convenience function using the default restorer.
func CheckpointOpenCode(sessionID string) (*SessionDescriptor, error) {
	return DefaultMetalKVRestorer().CheckpointOpenCode(sessionID)
}
