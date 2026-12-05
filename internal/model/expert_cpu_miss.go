package model

import (
	"fmt"
	"math"
	"os"
	"strings"
	"sync"
)

type ExpertCPUMissMode int

const (
	ExpertCPUMissOff ExpertCPUMissMode = iota
	ExpertCPUMissExact
)

func (m ExpertCPUMissMode) String() string {
	switch m {
	case ExpertCPUMissExact:
		return "exact"
	default:
		return "off"
	}
}

func ParseExpertCPUMissMode(s string) (ExpertCPUMissMode, bool) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "", "off":
		return ExpertCPUMissOff, true
	case "exact":
		return ExpertCPUMissExact, true
	default:
		return ExpertCPUMissOff, false
	}
}

const ExpertCPUMissEnv = "FAK_EXPERT_CPU_MISS"

func ExpertCPUMissModeFromEnv() (ExpertCPUMissMode, bool) {
	return ParseExpertCPUMissMode(os.Getenv(ExpertCPUMissEnv))
}

func ExpertCPUMissPolicyFromEnv(profile MoEBandwidthProfile) (ExpertCPUMissPolicy, error) {
	raw := os.Getenv(ExpertCPUMissEnv)
	mode, ok := ParseExpertCPUMissMode(raw)
	if !ok {
		return ExpertCPUMissPolicy{}, fmt.Errorf(
			"model: invalid %s=%q: want unset, \"off\", or \"exact\"",
			ExpertCPUMissEnv, raw)
	}
	if mode == ExpertCPUMissOff {
		return ExpertCPUMissPolicy{}, nil
	}
	return ExpertCPUMissPolicy{Mode: mode, Profile: profile}, nil
}

const DefaultExpertCPUMissPerLayer = 3

type ExpertCPUMissPolicy struct {
	// Mode selects the miss route. ExpertCPUMissOff (zero) disables the path entirely.
	Mode                 ExpertCPUMissMode
	MaxCPUMissesPerLayer int
	Profile              MoEBandwidthProfile
	NonExact             bool
}

func (p ExpertCPUMissPolicy) Enabled() bool { return p.Mode != ExpertCPUMissOff }

func (p ExpertCPUMissPolicy) maxCPUMisses() int {
	if p.MaxCPUMissesPerLayer > 0 {
		return p.MaxCPUMissesPerLayer
	}
	return DefaultExpertCPUMissPerLayer
}

type ExpertMissQuality int

const (
	ExpertMissQualityExact ExpertMissQuality = iota
	ExpertMissQualityNonExact
)

// String names the quality rung: "exact" or "non-exact".
func (q ExpertMissQuality) String() string {
	switch q {
	case ExpertMissQualityNonExact:
		return "non-exact"
	case ExpertMissQualityExact:
		return "exact"
	}
	// Fail closed: an unknown rung must never render as the strongest claim.
	return "unknown"
}

type ExpertCPUMissPlan struct {
	Layer int               `json:"layer"`
	Mode  ExpertCPUMissMode `json:"mode"`
	// CPUExperts are the misses assigned to host CPU execution. Empty when the policy is off.
	CPUExperts    []MoEMissCandidate `json:"cpu_experts"`
	StreamExperts []MoEMissCandidate `json:"stream_experts"`
	// QStar is the solver's continuous optimal stream fraction, PCIe_BW/(PCIe_BW+CPU_BW).
	QStar                  float64 `json:"q_star"`
	EstimatedCPUTimeSec    float64 `json:"estimated_cpu_time_sec"`
	EstimatedStreamTimeSec float64 `json:"estimated_stream_time_sec"`
	EstimatedCompletionSec float64 `json:"estimated_completion_sec"`
	NonExact               bool    `json:"non_exact"`
}

func (p ExpertCPUMissPlan) QualityLabel() ExpertMissQuality {
	if p.NonExact {
		return ExpertMissQualityNonExact
	}
	return ExpertMissQualityExact
}

func (p ExpertCPUMissPolicy) PlanExpertCPUMiss(layer int, misses []MoEMissCandidate) (ExpertCPUMissPlan, error) {
	if !p.Enabled() {
		stream := make([]MoEMissCandidate, len(misses))
		copy(stream, misses)
		return ExpertCPUMissPlan{
			Layer:         layer,
			Mode:          ExpertCPUMissOff,
			CPUExperts:    []MoEMissCandidate{},
			StreamExperts: stream,
		}, nil
	}
	split, err := SolveBandwidthPartition(p.Profile, misses)
	if err != nil {
		return ExpertCPUMissPlan{}, err
	}

	cpu := split.CPUExperts
	stream := split.PCIeExperts
	if limit := p.maxCPUMisses(); len(cpu) > limit {
		keep := make([]MoEMissCandidate, limit)
		copy(keep, cpu[:limit])
		moved := make([]MoEMissCandidate, 0, len(stream)+len(cpu)-limit)
		moved = append(moved, stream...)
		moved = append(moved, cpu[limit:]...)
		cpu = keep
		stream = moved
	}

	streamTime, cpuTime := p.Profile.EstimateChannelTimes(len(stream), len(cpu))
	return ExpertCPUMissPlan{
		Layer:                  layer,
		Mode:                   ExpertCPUMissExact,
		CPUExperts:             cpu,
		StreamExperts:          stream,
		QStar:                  split.QStar,
		EstimatedCPUTimeSec:    cpuTime,
		EstimatedStreamTimeSec: streamTime,
		EstimatedCompletionSec: math.Max(cpuTime, streamTime),
		NonExact:               p.NonExact,
	}, nil
}

type ExpertCPUMissLedger struct {
	// Lookups is every Observe call. The other four counters partition it.
	Lookups     int   `json:"lookups"`
	Hits        int   `json:"hits"`
	CPUComputed int   `json:"cpu_computed"`
	Streamed    int   `json:"streamed"`
	Refused     int   `json:"refused"`
	CPUNanos    int64 `json:"cpu_nanos"`
	StreamNanos int64 `json:"stream_nanos"`
}

func (l *ExpertCPUMissLedger) Observe(mode ExpertCPUMissMode, cpuNanos, streamNanos int64) {
	if l == nil {
		return
	}
	l.Lookups++
	refusedBefore := l.Refused
	switch {
	case mode != ExpertCPUMissOff && mode != ExpertCPUMissExact:
		l.Refused++
	case cpuNanos < 0 || streamNanos < 0:
		l.Refused++
	case cpuNanos == 0 && streamNanos == 0:
		l.Hits++
	case mode == ExpertCPUMissExact && cpuNanos > 0 && streamNanos == 0:
		l.CPUComputed++
	case cpuNanos == 0 && streamNanos > 0:
		l.Streamed++
	default:
		l.Refused++
	}
	if l.Refused == refusedBefore {
		if cpuNanos > 0 {
			l.CPUNanos += cpuNanos
		}
		if streamNanos > 0 {
			l.StreamNanos += streamNanos
		}
	}
}

func (l ExpertCPUMissLedger) Reconciles() bool {
	return l.Hits+l.CPUComputed+l.Streamed+l.Refused == l.Lookups
}

func (l ExpertCPUMissLedger) MissPathMillisPerToken(tokens int64) (float64, bool) {
	if tokens <= 0 || l.CPUComputed+l.Streamed <= 0 {
		return 0, false
	}
	return float64(l.CPUNanos+l.StreamNanos) / 1e6 / float64(tokens), true
}

type ExpertCPUMissStats struct {
	Lookups             int     `json:"lookups"`
	Hits                int     `json:"hits"`
	CPUComputed         int     `json:"cpu_computed"`
	Streamed            int     `json:"streamed"`
	Refused             int     `json:"refused"`
	CPUNanos            int64   `json:"cpu_nanos"`
	StreamNanos         int64   `json:"stream_nanos"`
	QualityLabel        string  `json:"quality_label"`
	MillisPerToken      float64 `json:"millis_per_token"`
	MillisPerTokenKnown bool    `json:"millis_per_token_known"`
}

func (l ExpertCPUMissLedger) Stats() ExpertCPUMissStats {
	return ExpertCPUMissStats{
		Lookups:      l.Lookups,
		Hits:         l.Hits,
		CPUComputed:  l.CPUComputed,
		Streamed:     l.Streamed,
		Refused:      l.Refused,
		CPUNanos:     l.CPUNanos,
		StreamNanos:  l.StreamNanos,
		QualityLabel: "unknown",
	}
}

type ExpertCPUMissController struct {
	mu     sync.Mutex
	Policy ExpertCPUMissPolicy
	Ledger ExpertCPUMissLedger
}

// Enabled reports whether the controller's policy selects the CPU-miss path.
func (c *ExpertCPUMissController) Enabled() bool {
	if c == nil {
		return false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.Policy.Enabled()
}

func (c *ExpertCPUMissController) Plan(layer int, misses []MoEMissCandidate) (ExpertCPUMissPlan, error) {
	if c == nil {
		return ExpertCPUMissPolicy{}.PlanExpertCPUMiss(layer, misses)
	}
	c.mu.Lock()
	policy := c.Policy
	c.mu.Unlock()
	return policy.PlanExpertCPUMiss(layer, misses)
}

// Observe folds one lookup into the controller's ledger.
func (c *ExpertCPUMissController) Observe(mode ExpertCPUMissMode, cpuNanos, streamNanos int64) {
	if c == nil {
		return
	}
	c.mu.Lock()
	c.Ledger.Observe(mode, cpuNanos, streamNanos)
	c.mu.Unlock()
}

func (c *ExpertCPUMissController) Stats() ExpertCPUMissStats {
	if c == nil {
		return ExpertCPUMissStats{QualityLabel: "unknown"}
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	stats := c.Ledger.Stats()
	if c.Policy.NonExact {
		stats.QualityLabel = ExpertMissQualityNonExact.String()
	} else {
		stats.QualityLabel = ExpertMissQualityExact.String()
	}
	return stats
}

// UMABandwidthSharingSchema identifies the UMA contention measurement wire format.
const UMABandwidthSharingSchema = "fak.uma-bandwidth-sharing/v1"

type UMABandwidthSharingSample struct {
	Label    string `json:"label"`
	CPUBytes int64  `json:"cpu_bytes"`
	CPUNanos int64  `json:"cpu_nanos"`
	GPUBytes int64  `json:"gpu_bytes"`
	GPUNanos int64  `json:"gpu_nanos"`
	// Concurrent is true when both engines were active in the same interval.
	Concurrent bool `json:"concurrent"`
}

type UMABandwidthSharingReceipt struct {
	Schema              string  `json:"schema"`
	Samples             int     `json:"samples"`
	SoloCPUGbps         float64 `json:"solo_cpu_gbps"`
	SoloGPUGbps         float64 `json:"solo_gpu_gbps"`
	ConcurrentCPUGbps   float64 `json:"concurrent_cpu_gbps"`
	ConcurrentGPUGbps   float64 `json:"concurrent_gpu_gbps"`
	CPUContentionRatio  float64 `json:"cpu_contention_ratio"`
	GPUContentionRatio  float64 `json:"gpu_contention_ratio"`
	SharedBandwidthGbps float64 `json:"shared_bandwidth_gbps"`
	Measurement         string  `json:"measurement"`
	Notes               string  `json:"notes"`
}

func MeasureUMABandwidthSharing(samples []UMABandwidthSharingSample) (UMABandwidthSharingReceipt, error) {
	if len(samples) < 2 {
		return UMABandwidthSharingReceipt{}, fmt.Errorf(
			"model: UMA bandwidth sharing needs >= 2 samples, got %d", len(samples))
	}
	for i, s := range samples {
		if s.CPUBytes < 0 || s.GPUBytes < 0 || s.CPUNanos < 0 || s.GPUNanos < 0 {
			return UMABandwidthSharingReceipt{}, fmt.Errorf(
				"model: UMA sample %d (%q) has negative bytes or nanos", i, s.Label)
		}
		if s.CPUBytes > 0 && s.CPUNanos == 0 {
			return UMABandwidthSharingReceipt{}, fmt.Errorf(
				"model: UMA sample %d (%q) moved %d CPU bytes with zero CPU nanos", i, s.Label, s.CPUBytes)
		}
		if s.GPUBytes > 0 && s.GPUNanos == 0 {
			return UMABandwidthSharingReceipt{}, fmt.Errorf(
				"model: UMA sample %d (%q) moved %d GPU bytes with zero GPU nanos", i, s.Label, s.GPUBytes)
		}
		if s.CPUNanos == 0 && s.GPUNanos == 0 {
			return UMABandwidthSharingReceipt{}, fmt.Errorf(
				"model: UMA sample %d (%q) measured no duration", i, s.Label)
		}
	}

	var (
		soloCPU, soloGPU  float64
		concCPU, concGPU  float64
		concBytes         int64
		totalConcNanos    int64
		concurrentSamples int
	)
	for _, s := range samples {
		if !s.Concurrent {
			if s.CPUNanos > 0 {
				if r := float64(s.CPUBytes) / float64(s.CPUNanos); r > soloCPU {
					soloCPU = r
				}
			}
			if s.GPUNanos > 0 {
				if r := float64(s.GPUBytes) / float64(s.GPUNanos); r > soloGPU {
					soloGPU = r
				}
			}
			continue
		}
		concurrentSamples++
		concBytes += s.CPUBytes + s.GPUBytes
		if s.CPUNanos > 0 {
			if r := float64(s.CPUBytes) / float64(s.CPUNanos); r > concCPU {
				concCPU = r
			}
		}
		if s.GPUNanos > 0 {
			if r := float64(s.GPUBytes) / float64(s.GPUNanos); r > concGPU {
				concGPU = r
			}
		}
		if d := s.CPUNanos; s.GPUNanos > d {
			totalConcNanos += s.GPUNanos
		} else {
			totalConcNanos += d
		}
	}

	var cpuRatio, gpuRatio, shared float64
	if soloCPU > 0 {
		cpuRatio = concCPU / soloCPU
	}
	if soloGPU > 0 {
		gpuRatio = concGPU / soloGPU
	}
	if totalConcNanos > 0 {
		shared = float64(concBytes) / float64(totalConcNanos)
	}
	for _, v := range []float64{soloCPU, soloGPU, concCPU, concGPU, cpuRatio, gpuRatio, shared} {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return UMABandwidthSharingReceipt{}, fmt.Errorf(
				"model: UMA bandwidth sharing derived a non-finite rate")
		}
	}

	notes := fmt.Sprintf("%d samples; %d concurrent", len(samples), concurrentSamples)
	if concurrentSamples == 0 {
		notes = fmt.Sprintf("%d samples; no concurrent sample, contention unmeasured", len(samples))
	}
	return UMABandwidthSharingReceipt{
		Schema:              UMABandwidthSharingSchema,
		Samples:             len(samples),
		SoloCPUGbps:         soloCPU,
		SoloGPUGbps:         soloGPU,
		ConcurrentCPUGbps:   concCPU,
		ConcurrentGPUGbps:   concGPU,
		CPUContentionRatio:  cpuRatio,
		GPUContentionRatio:  gpuRatio,
		SharedBandwidthGbps: shared,
		Measurement:         ExpertCacheMeasurementSimulated,
		Notes:               notes,
	}, nil
}

type MissQualityPanel struct {
	BaselineNLL     float64 `json:"baseline_nll"`
	CandidateNLL    float64 `json:"candidate_nll"`
	BaselineTokens  int     `json:"baseline_tokens"`
	CandidateTokens int     `json:"candidate_tokens"`
}

func (p MissQualityPanel) NLLDeltaPerToken() (float64, bool) {
	if p.BaselineTokens <= 0 || p.CandidateTokens <= 0 {
		return 0, false
	}
	delta := p.CandidateNLL/float64(p.CandidateTokens) - p.BaselineNLL/float64(p.BaselineTokens)
	if math.IsNaN(delta) || math.IsInf(delta, 0) {
		return 0, false
	}
	return delta, true
}

func (p MissQualityPanel) PerplexityDelta() (float64, bool) {
	if p.BaselineTokens <= 0 || p.CandidateTokens <= 0 {
		return 0, false
	}
	baselineMean := p.BaselineNLL / float64(p.BaselineTokens)
	candidateMean := p.CandidateNLL / float64(p.CandidateTokens)
	if math.IsNaN(baselineMean) || math.IsInf(baselineMean, 0) ||
		math.IsNaN(candidateMean) || math.IsInf(candidateMean, 0) {
		return 0, false
	}
	delta := math.Exp(candidateMean) - math.Exp(baselineMean)
	if math.IsNaN(delta) || math.IsInf(delta, 0) {
		return 0, false
	}
	return delta, true
}

type QualityPanel struct {
	Label ExpertMissQuality `json:"label"`
	Panel MissQualityPanel  `json:"panel"`
}

func (q QualityPanel) Verdict() (ok bool) {
	if !q.Exact() {
		return false
	}
	delta, known := q.Panel.NLLDeltaPerToken()
	return known && !math.IsNaN(delta) && !math.IsInf(delta, 0)
}

func (q QualityPanel) Exact() bool {
	return q.Label == ExpertMissQualityExact
}

func NewMissQualityPanel(baselineSumLogprob float64, baselineTokens int, candidateSumLogprob float64, candidateTokens int, label ExpertMissQuality) QualityPanel {
	if baselineTokens < 0 {
		baselineTokens = 0
	}
	if candidateTokens < 0 {
		candidateTokens = 0
	}
	return QualityPanel{
		Label: label,
		Panel: MissQualityPanel{
			BaselineNLL:     -baselineSumLogprob,
			CandidateNLL:    -candidateSumLogprob,
			BaselineTokens:  baselineTokens,
			CandidateTokens: candidateTokens,
		},
	}
}
