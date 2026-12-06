package gateway

import (
	"math"
	"sort"
	"sync"
	"time"
)

type DemandSample struct {
	ActiveGPUs       int
	StandbyGPUs      int
	QueueDepth       int
	InFlightRequests int
	KVUtilization    float64
	TokensPerSec     float64
	WakeLatencyMs    float64
}

type DemandUsageConfig struct {
	RequestsPerGPU   int
	KVUtilTarget     float64
	MaxClusterGPUs   int
	StandbyCostRatio float64
}

type IdleGapBuckets struct {
	Under5s     int `json:"under_5s"`
	From5sTo60s int `json:"from_5s_to_60s"`
	From60sTo5m int `json:"from_60s_to_5m"`
	From5mTo30m int `json:"from_5m_to_30m"`
	Over30m     int `json:"over_30m"`
}

type DemandUsageReport struct {
	WindowSeconds           float64         `json:"window_seconds"`
	ActiveGPUSeconds        float64         `json:"active_gpu_seconds"`
	StandbyGPUSeconds       float64         `json:"standby_gpu_seconds"`
	IdleActiveGPUSeconds    float64         `json:"idle_active_gpu_seconds"`
	DemandGPUSeconds        float64         `json:"demand_gpu_seconds"`
	UtilizationEfficiency   float64         `json:"utilization_efficiency"`
	ResidencySeconds        map[int]float64 `json:"residency_seconds"`
	IdleGaps                IdleGapBuckets  `json:"idle_gaps"`
	WakeCount               int             `json:"wake_count"`
	WakeLatencyP50Ms        float64         `json:"wake_latency_p50_ms"`
	WakeLatencyP95Ms        float64         `json:"wake_latency_p95_ms"`
	RecommendedMinGPUs      int             `json:"recommended_min_gpus"`
	RecommendedStandbyGPUs  int             `json:"recommended_standby_gpus"`
	RecommendedMaxGPUs      int             `json:"recommended_max_gpus"`
	RecommendedDormancyRung string          `json:"recommended_dormancy_rung"`
	SavingsVsStaticMax      float64         `json:"savings_vs_static_max"`
	SavingsVs8GPUCluster    float64         `json:"savings_vs_8gpu_cluster"`
}

type DemandUsageMapper struct {
	mu  sync.Mutex
	cfg DemandUsageConfig

	hasLast              bool
	lastAt               time.Time
	lastSample           DemandSample
	windowSeconds        float64
	activeGPUSeconds     float64
	standbyGPUSeconds    float64
	idleActiveGPUSeconds float64
	demandGPUSeconds     float64
	residencySeconds     map[int]float64
	peakNeededGPUs       int

	inIdleGap     bool
	idleGapStart  time.Time
	idleGaps      IdleGapBuckets
	idleGapDurs   []time.Duration
	wakeLatencies []float64
}

const (
	defaultDemandRequestsPerGPU   = 4
	defaultDemandKVUtilTarget     = 0.75
	defaultDemandMaxClusterGPUs   = 8
	defaultDemandStandbyCostRatio = 0.05

	idleGapActiveThreshold = 5 * time.Second
	idleGapShortThreshold  = 60 * time.Second
	idleGapWarmThreshold   = 5 * time.Minute
	idleGapNVMeThreshold   = 30 * time.Minute
)

func DefaultDemandUsageConfig() DemandUsageConfig {
	return DemandUsageConfig{
		RequestsPerGPU:   defaultDemandRequestsPerGPU,
		KVUtilTarget:     defaultDemandKVUtilTarget,
		MaxClusterGPUs:   defaultDemandMaxClusterGPUs,
		StandbyCostRatio: defaultDemandStandbyCostRatio,
	}
}

func NewDemandUsageMapper(cfg DemandUsageConfig) *DemandUsageMapper {
	def := DefaultDemandUsageConfig()
	if cfg.RequestsPerGPU <= 0 {
		cfg.RequestsPerGPU = def.RequestsPerGPU
	}
	if cfg.KVUtilTarget <= 0 || cfg.KVUtilTarget > 1 {
		cfg.KVUtilTarget = def.KVUtilTarget
	}
	if cfg.MaxClusterGPUs <= 0 {
		cfg.MaxClusterGPUs = def.MaxClusterGPUs
	}
	if cfg.StandbyCostRatio < 0 || cfg.StandbyCostRatio > 1 {
		cfg.StandbyCostRatio = def.StandbyCostRatio
	}
	return &DemandUsageMapper{
		cfg:              cfg,
		residencySeconds: map[int]float64{},
	}
}

func (m *DemandUsageMapper) Observe(now time.Time, sample DemandSample) {
	if m == nil || now.IsZero() {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.hasLast && now.After(m.lastAt) {
		m.integrate(now.Sub(m.lastAt).Seconds(), m.lastSample)
	}
	if sample.WakeLatencyMs > 0 {
		m.wakeLatencies = append(m.wakeLatencies, sample.WakeLatencyMs)
	}

	isIdle := sample.InFlightRequests == 0 && sample.QueueDepth == 0
	if isIdle && !m.inIdleGap {
		m.inIdleGap = true
		m.idleGapStart = now
	} else if !isIdle && m.inIdleGap {
		m.recordIdleGap(now.Sub(m.idleGapStart))
		m.inIdleGap = false
	}

	m.hasLast = true
	m.lastAt = now
	m.lastSample = sample
}

func (m *DemandUsageMapper) Report(now time.Time) DemandUsageReport {
	if m == nil {
		return DemandUsageReport{}
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	window := m.windowSeconds
	activeSec := m.activeGPUSeconds
	standbySec := m.standbyGPUSeconds
	idleActiveSec := m.idleActiveGPUSeconds
	demandSec := m.demandGPUSeconds
	peakNeeded := m.peakNeededGPUs
	residency := make(map[int]float64, len(m.residencySeconds))
	for k, v := range m.residencySeconds {
		residency[k] = v
	}
	gaps := m.idleGaps
	gapDurs := make([]time.Duration, len(m.idleGapDurs))
	copy(gapDurs, m.idleGapDurs)

	if m.hasLast && !now.IsZero() && now.After(m.lastAt) {
		dt := now.Sub(m.lastAt).Seconds()
		s := m.lastSample
		needed := m.neededGPUs(s)
		window += dt
		if s.ActiveGPUs > 0 {
			activeSec += float64(s.ActiveGPUs) * dt
			if s.InFlightRequests == 0 && s.QueueDepth == 0 {
				idleActiveSec += float64(s.ActiveGPUs) * dt
			}
		}
		if s.StandbyGPUs > 0 {
			standbySec += float64(s.StandbyGPUs) * dt
		}
		demandSec += float64(needed) * dt
		residency[needed] += dt
		if needed > peakNeeded {
			peakNeeded = needed
		}
		if m.inIdleGap {
			d := now.Sub(m.idleGapStart)
			gapDurs = append(gapDurs, d)
			bucketIdleGap(&gaps, d)
		}
	}

	eff := 0.0
	if activeSec > 0 {
		eff = math.Min(1.0, demandSec/activeSec)
	}

	wakes := make([]float64, len(m.wakeLatencies))
	copy(wakes, m.wakeLatencies)
	sort.Float64s(wakes)

	zeroShare := 0.0
	if window > 0 {
		zeroShare = residency[0] / window
	}
	medianGap := medianDuration(gapDurs)

	recMin := 1
	if zeroShare >= 0.30 && medianGap >= idleGapShortThreshold {
		recMin = 0
	}
	recMax := roundUpGPULadder(peakNeeded)
	if recMax == 0 && window > 0 && demandSec > 0 {
		recMax = 1
	}
	recStandby := 0
	if recMin == 0 && recMax >= 1 {
		recStandby = 1
	}
	if recMax > recMin+recStandby && recMax >= 2 {
		recStandby++
	}
	rung := chooseDormancyRung(recMin, medianGap)

	effectiveElastic := activeSec + standbySec*m.cfg.StandbyCostRatio
	var savingsMax, savingsCluster float64
	if window > 0 {
		if recMax > 0 {
			staticMax := float64(recMax) * window
			savingsMax = math.Max(0, 1.0-(effectiveElastic/staticMax))
		}
		staticCluster := float64(m.cfg.MaxClusterGPUs) * window
		if staticCluster > 0 {
			savingsCluster = math.Max(0, 1.0-(effectiveElastic/staticCluster))
		}
	}

	return DemandUsageReport{
		WindowSeconds:           window,
		ActiveGPUSeconds:        activeSec,
		StandbyGPUSeconds:       standbySec,
		IdleActiveGPUSeconds:    idleActiveSec,
		DemandGPUSeconds:        demandSec,
		UtilizationEfficiency:   eff,
		ResidencySeconds:        residency,
		IdleGaps:                gaps,
		WakeCount:               len(wakes),
		WakeLatencyP50Ms:        percentileFloat64(wakes, 0.50),
		WakeLatencyP95Ms:        percentileFloat64(wakes, 0.95),
		RecommendedMinGPUs:      recMin,
		RecommendedStandbyGPUs:  recStandby,
		RecommendedMaxGPUs:      recMax,
		RecommendedDormancyRung: rung,
		SavingsVsStaticMax:      savingsMax,
		SavingsVs8GPUCluster:    savingsCluster,
	}
}

func (m *DemandUsageMapper) integrate(dt float64, s DemandSample) {
	m.windowSeconds += dt
	if s.ActiveGPUs > 0 {
		m.activeGPUSeconds += float64(s.ActiveGPUs) * dt
		if s.InFlightRequests == 0 && s.QueueDepth == 0 {
			m.idleActiveGPUSeconds += float64(s.ActiveGPUs) * dt
		}
	}
	if s.StandbyGPUs > 0 {
		m.standbyGPUSeconds += float64(s.StandbyGPUs) * dt
	}
	needed := m.neededGPUs(s)
	m.demandGPUSeconds += float64(needed) * dt
	m.residencySeconds[needed] += dt
	if needed > m.peakNeededGPUs {
		m.peakNeededGPUs = needed
	}
}

func (m *DemandUsageMapper) neededGPUs(s DemandSample) int {
	totalReqs := s.InFlightRequests + s.QueueDepth
	if totalReqs == 0 && s.KVUtilization <= 0 {
		return 0
	}
	byReqs := 0
	if totalReqs > 0 {
		byReqs = (totalReqs + m.cfg.RequestsPerGPU - 1) / m.cfg.RequestsPerGPU
	}
	byKV := 0
	if s.KVUtilization > 0 && s.ActiveGPUs > 0 {
		byKV = int(math.Ceil((s.KVUtilization * float64(s.ActiveGPUs)) / m.cfg.KVUtilTarget))
	}
	if byKV > byReqs {
		return byKV
	}
	if byReqs == 0 {
		return 1
	}
	return byReqs
}

func (m *DemandUsageMapper) recordIdleGap(d time.Duration) {
	if d <= 0 {
		return
	}
	m.idleGapDurs = append(m.idleGapDurs, d)
	bucketIdleGap(&m.idleGaps, d)
}

func bucketIdleGap(b *IdleGapBuckets, d time.Duration) {
	switch {
	case d < idleGapActiveThreshold:
		b.Under5s++
	case d < idleGapShortThreshold:
		b.From5sTo60s++
	case d < idleGapWarmThreshold:
		b.From60sTo5m++
	case d < idleGapNVMeThreshold:
		b.From5mTo30m++
	default:
		b.Over30m++
	}
}

func medianDuration(durs []time.Duration) time.Duration {
	if len(durs) == 0 {
		return 0
	}
	cp := make([]time.Duration, len(durs))
	copy(cp, durs)
	sort.Slice(cp, func(i, j int) bool { return cp[i] < cp[j] })
	return cp[len(cp)/2]
}

func percentileFloat64(sorted []float64, q float64) float64 {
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

func roundUpGPULadder(n int) int {
	switch {
	case n <= 0:
		return 0
	case n == 1:
		return 1
	case n == 2:
		return 2
	case n <= 4:
		return 4
	default:
		return 8
	}
}

func chooseDormancyRung(recMin int, medianGap time.Duration) string {
	if recMin >= 1 || medianGap < idleGapActiveThreshold {
		return "R0_ACTIVE"
	}
	if medianGap < idleGapWarmThreshold {
		return "R1_VMM_STANDBY"
	}
	if medianGap < idleGapNVMeThreshold {
		return "R2_NVME_SNAPSHOT"
	}
	return "R3_COLD_PARKED"
}
