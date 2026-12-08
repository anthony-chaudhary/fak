package gateway

import (
	"context"
	"math"
	"strconv"
	"sync"
	"sync/atomic"
	"time"
)

const (
	defaultLoadSamplerInterval = 500 * time.Millisecond
	defaultLoadSamplerAlpha    = 0.7
)

type WindowedServingSignals struct {
	Goodput        ServingGauge
	TTFT           time.Duration
	TTFTP95        time.Duration
	TPOT           time.Duration
	TPOTP95        time.Duration
	ArrivalRPS     float64
	KVUtilVelocity float64
}

type WorkerLoadWindow struct {
	WorkerID       string
	CompletionRPS  float64
	ArrivalRPS     float64
	TTFTMean       time.Duration
	TTFTP95        time.Duration
	TPOTMean       time.Duration
	TPOTP95        time.Duration
	KVUtilVelocity float64
	TTFTDeltaCount float64
	TPOTDeltaCount float64
	HasCompletion  bool
	HasTTFT        bool
	HasTPOT        bool
}

type LoadWindowSnapshot struct {
	At             time.Time
	WindowDuration time.Duration
	SampleCount    uint64
	workers        map[string]WorkerLoadWindow
}

func (s *LoadWindowSnapshot) Worker(id string) (WorkerLoadWindow, bool) {
	if s == nil || len(s.workers) == 0 {
		return WorkerLoadWindow{}, false
	}
	w, ok := s.workers[id]
	return w, ok
}

func (s *LoadWindowSnapshot) WorkerCount() int {
	if s == nil {
		return 0
	}
	return len(s.workers)
}

type LoadTelemetrySamplerConfig struct {
	Interval time.Duration
	Alpha    float64
	Clock    func() time.Time
}

type prevWorkerTelemetry struct {
	at          time.Time
	ttftSum     float64
	ttftCount   float64
	ttftBuckets map[string]float64
	tpotSum     float64
	tpotCount   float64
	tpotBuckets map[string]float64
	kvUtil      float64
	hasKVUtil   bool
	waiting     float64
}

type LoadTelemetrySampler struct {
	interval time.Duration
	alpha    float64
	now      func() time.Time

	snap atomic.Pointer[LoadWindowSnapshot]

	mu      sync.Mutex
	prev    map[string]prevWorkerTelemetry
	ewma    map[string]WorkerLoadWindow
	samples uint64
	lastAt  time.Time

	loopMu  sync.Mutex
	cancel  context.CancelFunc
	doneCh  chan struct{}
	running bool
}

func NewLoadTelemetrySampler(cfg LoadTelemetrySamplerConfig) *LoadTelemetrySampler {
	interval := cfg.Interval
	if interval <= 0 {
		interval = defaultLoadSamplerInterval
	}
	alpha := cfg.Alpha
	if alpha <= 0 || alpha > 1 || math.IsNaN(alpha) {
		alpha = defaultLoadSamplerAlpha
	}
	clock := cfg.Clock
	if clock == nil {
		clock = time.Now
	}
	return &LoadTelemetrySampler{
		interval: interval,
		alpha:    alpha,
		now:      clock,
		prev:     make(map[string]prevWorkerTelemetry),
		ewma:     make(map[string]WorkerLoadWindow),
	}
}

func (s *LoadTelemetrySampler) Snapshot() *LoadWindowSnapshot {
	if s == nil {
		return nil
	}
	return s.snap.Load()
}

func (s *LoadTelemetrySampler) Start(ctx context.Context, source func() []ServingMetricRow) {
	if s == nil || source == nil {
		return
	}
	s.loopMu.Lock()
	if s.running {
		s.loopMu.Unlock()
		return
	}
	loopCtx, cancel := context.WithCancel(ctx)
	doneCh := make(chan struct{})
	s.cancel = cancel
	s.doneCh = doneCh
	s.running = true
	s.loopMu.Unlock()

	go func() {
		defer close(doneCh)
		ticker := time.NewTicker(s.interval)
		defer ticker.Stop()
		for {
			select {
			case <-loopCtx.Done():
				return
			case <-ticker.C:
				s.Sample(source())
			}
		}
	}()
}

func (s *LoadTelemetrySampler) Stop() {
	if s == nil {
		return
	}
	s.loopMu.Lock()
	if !s.running {
		s.loopMu.Unlock()
		return
	}
	cancel := s.cancel
	doneCh := s.doneCh
	s.running = false
	s.cancel = nil
	s.doneCh = nil
	s.loopMu.Unlock()
	if cancel != nil {
		cancel()
	}
	if doneCh != nil {
		<-doneCh
	}
}

func (s *LoadTelemetrySampler) Sample(rows []ServingMetricRow) *LoadWindowSnapshot {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	now := s.now()
	var windowDur time.Duration
	if !s.lastAt.IsZero() && now.After(s.lastAt) {
		windowDur = now.Sub(s.lastAt)
	}
	s.lastAt = now
	s.samples++

	nextWorkers := make(map[string]WorkerLoadWindow, len(rows))
	for _, row := range rows {
		workerID := normalizeServingLabels(row.Labels).Worker
		prev, hasPrev := s.prev[workerID]
		ewma := s.ewma[workerID]
		ewma.WorkerID = workerID

		busy := gaugeOrZero(row.Waiting) > 0 || gaugeOrZero(row.Running) > 0

		var dtSec float64
		if hasPrev && now.After(prev.at) {
			dtSec = now.Sub(prev.at).Seconds()
		}

		ttftDeltaSum, ttftDeltaCount, ttftDeltaBuckets := histDelta(row.TTFT, prev.ttftSum, prev.ttftCount, prev.ttftBuckets, hasPrev)
		ewma.TTFTDeltaCount = ttftDeltaCount
		if ttftDeltaCount > 0 {
			meanSec := ttftDeltaSum / ttftDeltaCount
			meanDur := secondsToDuration(meanSec)
			if ewma.HasTTFT {
				ewma.TTFTMean = ewmaDuration(ewma.TTFTMean, meanDur, s.alpha)
			} else {
				ewma.TTFTMean = meanDur
			}
			if p95Sec, ok := deltaHistogramQuantile(ttftDeltaBuckets, 0.95); ok {
				p95Dur := secondsToDuration(p95Sec)
				if ewma.HasTTFT && ewma.TTFTP95 > 0 {
					ewma.TTFTP95 = ewmaDuration(ewma.TTFTP95, p95Dur, s.alpha)
				} else {
					ewma.TTFTP95 = p95Dur
				}
			} else {
				ewma.TTFTP95 = ewma.TTFTMean
			}
			ewma.HasTTFT = true
		} else if ewma.HasTTFT && !busy {
			ewma.TTFTMean = decayDuration(ewma.TTFTMean, s.alpha)
			ewma.TTFTP95 = decayDuration(ewma.TTFTP95, s.alpha)
		}

		tpotDeltaSum, tpotDeltaCount, tpotDeltaBuckets := histDelta(row.TPOT, prev.tpotSum, prev.tpotCount, prev.tpotBuckets, hasPrev)
		ewma.TPOTDeltaCount = tpotDeltaCount
		if tpotDeltaCount > 0 {
			meanSec := tpotDeltaSum / tpotDeltaCount
			meanDur := secondsToDuration(meanSec)
			if ewma.HasTPOT {
				ewma.TPOTMean = ewmaDuration(ewma.TPOTMean, meanDur, s.alpha)
			} else {
				ewma.TPOTMean = meanDur
			}
			if p95Sec, ok := deltaHistogramQuantile(tpotDeltaBuckets, 0.95); ok {
				p95Dur := secondsToDuration(p95Sec)
				if ewma.HasTPOT && ewma.TPOTP95 > 0 {
					ewma.TPOTP95 = ewmaDuration(ewma.TPOTP95, p95Dur, s.alpha)
				} else {
					ewma.TPOTP95 = p95Dur
				}
			} else {
				ewma.TPOTP95 = ewma.TPOTMean
			}
			ewma.HasTPOT = true
		} else if ewma.HasTPOT && !busy {
			ewma.TPOTMean = decayDuration(ewma.TPOTMean, s.alpha)
			ewma.TPOTP95 = decayDuration(ewma.TPOTP95, s.alpha)
		}

		if dtSec > 0 && hasPrev {
			completedDelta := ttftDeltaCount
			if completedDelta == 0 {
				completedDelta = tpotDeltaCount
			}
			if completedDelta > 0 || row.TTFT.Count.Set || row.TPOT.Count.Set {
				instCompletion := completedDelta / dtSec
				if ewma.HasCompletion {
					ewma.CompletionRPS = ewmaFloat(ewma.CompletionRPS, instCompletion, s.alpha)
				} else {
					ewma.CompletionRPS = instCompletion
					ewma.HasCompletion = true
				}
				waitDelta := gaugeOrZero(row.Waiting) - prev.waiting
				instArrival := math.Max(0, (completedDelta+waitDelta)/dtSec)
				ewma.ArrivalRPS = ewmaFloat(ewma.ArrivalRPS, instArrival, s.alpha)
			}

			if row.KVUtilization.Set && prev.hasKVUtil {
				vel := (row.KVUtilization.Value - prev.kvUtil) / dtSec
				ewma.KVUtilVelocity = ewmaFloat(ewma.KVUtilVelocity, vel, s.alpha)
			}
		}

		s.prev[workerID] = prevWorkerTelemetry{
			at:          now,
			ttftSum:     gaugeOrZero(row.TTFT.Sum),
			ttftCount:   gaugeOrZero(row.TTFT.Count),
			ttftBuckets: copyBucketMap(row.TTFT.Buckets),
			tpotSum:     gaugeOrZero(row.TPOT.Sum),
			tpotCount:   gaugeOrZero(row.TPOT.Count),
			tpotBuckets: copyBucketMap(row.TPOT.Buckets),
			kvUtil:      gaugeOrZero(row.KVUtilization),
			hasKVUtil:   row.KVUtilization.Set,
			waiting:     gaugeOrZero(row.Waiting),
		}
		s.ewma[workerID] = ewma
		nextWorkers[workerID] = ewma
	}
	for id := range s.prev {
		if _, ok := nextWorkers[id]; !ok {
			delete(s.prev, id)
			delete(s.ewma, id)
		}
	}

	snapshot := &LoadWindowSnapshot{
		At:             now,
		WindowDuration: windowDur,
		SampleCount:    s.samples,
		workers:        nextWorkers,
	}
	s.snap.Store(snapshot)
	return snapshot
}

func (s *LoadTelemetrySampler) EnrichMetricRows(rows []ServingMetricRow) []ServingMetricRow {
	if s == nil || len(rows) == 0 {
		return rows
	}
	snap := s.Snapshot()
	if snap == nil || len(snap.workers) == 0 {
		return rows
	}
	out := make([]ServingMetricRow, len(rows))
	copy(out, rows)
	for i := range out {
		workerID := normalizeServingLabels(out[i].Labels).Worker
		w, ok := snap.Worker(workerID)
		if !ok {
			continue
		}
		ws := &WindowedServingSignals{
			ArrivalRPS:     w.ArrivalRPS,
			KVUtilVelocity: w.KVUtilVelocity,
		}
		if w.HasCompletion && !out[i].Goodput.Set {
			ws.Goodput = ServingGaugeValue(w.CompletionRPS)
		}
		if w.HasTTFT {
			ws.TTFT = w.TTFTMean
			ws.TTFTP95 = w.TTFTP95
		}
		if w.HasTPOT {
			ws.TPOT = w.TPOTMean
			ws.TPOTP95 = w.TPOTP95
		}
		out[i].Windowed = ws
	}
	return out
}

func histDelta(h ServingHistogram, prevSum, prevCount float64, prevBuckets map[string]float64, hasPrev bool) (deltaSum, deltaCount float64, deltaBuckets []HistogramBucket) {
	if !h.Count.Set {
		return 0, 0, nil
	}
	curCount := h.Count.Value
	curSum := gaugeOrZero(h.Sum)
	reset := !hasPrev || curCount < prevCount || curSum < prevSum
	if reset {
		deltaCount = curCount
		deltaSum = curSum
	} else {
		deltaCount = curCount - prevCount
		deltaSum = curSum - prevSum
	}
	if deltaCount <= 0 || len(h.Buckets) == 0 {
		return deltaSum, deltaCount, nil
	}
	deltaBuckets = make([]HistogramBucket, 0, len(h.Buckets))
	for _, b := range h.Buckets {
		bound := math.Inf(1)
		if b.LE != "+Inf" && b.LE != "+inf" {
			v, err := strconv.ParseFloat(b.LE, 64)
			if err != nil {
				continue
			}
			bound = v
		}
		dv := b.Value
		if !reset && prevBuckets != nil {
			dv = b.Value - prevBuckets[b.LE]
			if dv < 0 {
				dv = 0
			}
		}
		deltaBuckets = append(deltaBuckets, HistogramBucket{Bound: bound, Count: dv})
	}
	return deltaSum, deltaCount, deltaBuckets
}

func deltaHistogramQuantile(buckets []HistogramBucket, q float64) (float64, bool) {
	if len(buckets) == 0 {
		return 0, false
	}
	return HistQuantile(buckets, q)
}

func copyBucketMap(buckets []ServingBucket) map[string]float64 {
	if len(buckets) == 0 {
		return nil
	}
	out := make(map[string]float64, len(buckets))
	for _, b := range buckets {
		out[b.LE] = b.Value
	}
	return out
}

func secondsToDuration(sec float64) time.Duration {
	if sec <= 0 || math.IsNaN(sec) || math.IsInf(sec, 0) {
		return 0
	}
	return time.Duration(sec * float64(time.Second))
}

func ewmaFloat(prev, cur, alpha float64) float64 {
	return alpha*cur + (1-alpha)*prev
}

func ewmaDuration(prev, cur time.Duration, alpha float64) time.Duration {
	return time.Duration(alpha*float64(cur) + (1-alpha)*float64(prev))
}

func decayDuration(prev time.Duration, alpha float64) time.Duration {
	d := time.Duration((1 - alpha) * float64(prev))
	if d < time.Microsecond {
		return 0
	}
	return d
}
