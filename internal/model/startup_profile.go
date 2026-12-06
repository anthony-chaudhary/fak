package model

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"sync"
	"time"
)

const (
	StartupPhaseCUDACtxInit          = "cuda_ctx_init"
	StartupPhaseModuleLoad           = "module_load"
	StartupPhaseManifestParse        = "manifest_parse"
	StartupPhaseIORead               = "io_read"
	StartupPhaseH2DDMA               = "h2d_dma"
	StartupPhaseGPURepack            = "gpu_repack"
	StartupPhaseKVAlloc              = "kv_alloc"
	StartupPhaseGraphCapture         = "graph_capture"
	StartupPhaseManifestPreScan      = "manifest_prescan"
	StartupPhaseGraphCaptureDeferred = "graph_capture_deferred"
	StartupPhaseRepackDeferred       = "repack_deferred"
	StartupProfileSchema             = "fak.startup_profile.v1"
)

var canonicalStartupPhases = []string{
	StartupPhaseCUDACtxInit,
	StartupPhaseModuleLoad,
	StartupPhaseManifestParse,
	StartupPhaseIORead,
	StartupPhaseH2DDMA,
	StartupPhaseGPURepack,
	StartupPhaseKVAlloc,
	StartupPhaseGraphCapture,
}

type StartupPhase struct {
	Name            string  `json:"name"`
	DurationMS      float64 `json:"duration_ms"`
	Bytes           int64   `json:"bytes,omitempty"`
	ThroughputGBSec float64 `json:"throughput_gb_s,omitempty"`
	Calls           int     `json:"calls"`
	Deferred        bool    `json:"deferred,omitempty"`
}

type StartupSummary struct {
	SchemaVersion  string         `json:"schema_version"`
	TotalStartupMS float64        `json:"total_startup_ms"`
	AccountedMS    float64        `json:"accounted_ms"`
	CriticalPathMS float64        `json:"critical_path_ms,omitempty"`
	OverlapSavedMS float64        `json:"overlap_saved_ms,omitempty"`
	DeferredMS     float64        `json:"deferred_ms,omitempty"`
	UnaccountedMS  float64        `json:"unaccounted_ms"`
	TotalBytes     int64          `json:"total_bytes,omitempty"`
	Phases         []StartupPhase `json:"phases"`
}

type phaseAccum struct {
	dur      time.Duration
	bytes    int64
	calls    int
	deferred bool
}

type phaseInterval struct {
	start time.Time
	end   time.Time
}

type StartupProfile struct {
	mu           sync.Mutex
	started      time.Time
	ended        time.Time
	phases       map[string]*phaseAccum
	overlapSaved time.Duration
	intervals    []phaseInterval
}

type StartupPhaseSpan struct {
	p        *StartupProfile
	name     string
	start    time.Time
	deferred bool
}

func NewStartupProfile() *StartupProfile {
	return &StartupProfile{
		started: time.Now(),
		phases:  make(map[string]*phaseAccum, len(canonicalStartupPhases)),
	}
}

func (p *StartupProfile) StartPhase(name string) StartupPhaseSpan {
	if p == nil || name == "" {
		return StartupPhaseSpan{}
	}
	return StartupPhaseSpan{p: p, name: name, start: time.Now()}
}

func (p *StartupProfile) StartDeferredPhase(name string) StartupPhaseSpan {
	if p == nil || name == "" {
		return StartupPhaseSpan{}
	}
	return StartupPhaseSpan{p: p, name: name, start: time.Now(), deferred: true}
}

func (s StartupPhaseSpan) End(bytes int64) {
	if s.p == nil {
		return
	}
	end := time.Now()
	dur := end.Sub(s.start)
	if s.deferred {
		s.p.RecordDeferredPhase(s.name, dur, bytes)
		return
	}
	s.p.recordPhaseInterval(s.name, s.start, end, dur, bytes)
}

func (p *StartupProfile) recordPhaseInterval(name string, start, end time.Time, dur time.Duration, bytes int64) {
	if p == nil || name == "" {
		return
	}
	if dur < 0 {
		dur = 0
	}
	if bytes < 0 {
		bytes = 0
	}
	p.mu.Lock()
	acc, ok := p.phases[name]
	if !ok {
		acc = &phaseAccum{}
		p.phases[name] = acc
	}
	acc.dur += dur
	acc.bytes += bytes
	acc.calls++
	if end.After(start) {
		p.intervals = append(p.intervals, phaseInterval{start: start, end: end})
	}
	p.mu.Unlock()
}

func (p *StartupProfile) RecordPhase(name string, dur time.Duration, bytes int64) {
	p.recordPhase(name, dur, bytes, false)
}

func (p *StartupProfile) RecordDeferredPhase(name string, dur time.Duration, bytes int64) {
	p.recordPhase(name, dur, bytes, true)
}

func (p *StartupProfile) recordPhase(name string, dur time.Duration, bytes int64, deferred bool) {
	if p == nil || name == "" {
		return
	}
	if dur < 0 {
		dur = 0
	}
	if bytes < 0 {
		bytes = 0
	}
	p.mu.Lock()
	acc, ok := p.phases[name]
	if !ok {
		acc = &phaseAccum{deferred: deferred}
		p.phases[name] = acc
	} else if !deferred {
		acc.deferred = false
	}
	acc.dur += dur
	acc.bytes += bytes
	acc.calls++
	p.mu.Unlock()
}

func (p *StartupProfile) RecordOverlap(wall, phaseSum time.Duration) {
	if p == nil || wall < 0 || phaseSum <= wall {
		return
	}
	p.mu.Lock()
	p.overlapSaved += phaseSum - wall
	p.mu.Unlock()
}

func computeIntervalOverlap(intervals []phaseInterval) time.Duration {
	if len(intervals) < 2 {
		return 0
	}
	cp := make([]phaseInterval, len(intervals))
	copy(cp, intervals)
	sort.Slice(cp, func(i, j int) bool {
		if cp[i].start.Equal(cp[j].start) {
			return cp[i].end.Before(cp[j].end)
		}
		return cp[i].start.Before(cp[j].start)
	})
	var sumDur time.Duration
	for _, iv := range cp {
		sumDur += iv.end.Sub(iv.start)
	}
	var unionDur time.Duration
	curStart, curEnd := cp[0].start, cp[0].end
	for _, iv := range cp[1:] {
		if iv.start.After(curEnd) {
			unionDur += curEnd.Sub(curStart)
			curStart, curEnd = iv.start, iv.end
		} else if iv.end.After(curEnd) {
			curEnd = iv.end
		}
	}
	unionDur += curEnd.Sub(curStart)
	if sumDur <= unionDur {
		return 0
	}
	return sumDur - unionDur
}

func (p *StartupProfile) Finish() {
	if p == nil {
		return
	}
	p.mu.Lock()
	if p.ended.IsZero() {
		p.ended = time.Now()
	}
	p.mu.Unlock()
}

func (p *StartupProfile) Snapshot() StartupSummary {
	if p == nil {
		return StartupSummary{SchemaVersion: StartupProfileSchema}
	}
	p.mu.Lock()
	defer p.mu.Unlock()

	end := p.ended
	if end.IsZero() {
		end = time.Now()
	}
	totalMS := float64(end.Sub(p.started).Nanoseconds()) / 1e6
	if totalMS < 0 {
		totalMS = 0
	}

	seen := make(map[string]bool, len(canonicalStartupPhases))
	phases := make([]StartupPhase, 0, len(canonicalStartupPhases)+len(p.phases))
	var accountedMS float64
	var deferredMS float64
	var totalBytes int64

	appendPhase := func(name string, acc *phaseAccum) {
		var durMS float64
		var bytes int64
		var calls int
		var gbps float64
		var deferred bool
		if acc != nil {
			durMS = float64(acc.dur.Nanoseconds()) / 1e6
			bytes = acc.bytes
			calls = acc.calls
			deferred = acc.deferred
			if bytes > 0 && acc.dur > 0 {
				gbps = float64(bytes) / 1e9 / acc.dur.Seconds()
			}
			if deferred {
				deferredMS += durMS
			} else {
				accountedMS += durMS
			}
			totalBytes += bytes
		}
		phases = append(phases, StartupPhase{
			Name:            name,
			DurationMS:      durMS,
			Bytes:           bytes,
			ThroughputGBSec: gbps,
			Calls:           calls,
			Deferred:        deferred,
		})
	}

	for _, name := range canonicalStartupPhases {
		seen[name] = true
		appendPhase(name, p.phases[name])
	}

	var extra []string
	for name := range p.phases {
		if !seen[name] {
			extra = append(extra, name)
		}
	}
	sort.Strings(extra)
	for _, name := range extra {
		appendPhase(name, p.phases[name])
	}

	overlapSaved := p.overlapSaved
	if ivOverlap := computeIntervalOverlap(p.intervals); ivOverlap > overlapSaved {
		overlapSaved = ivOverlap
	}
	overlapSavedMS := float64(overlapSaved.Nanoseconds()) / 1e6
	if overlapSavedMS > accountedMS {
		overlapSavedMS = accountedMS
	}
	criticalPathMS := accountedMS - overlapSavedMS
	if criticalPathMS < 0 {
		criticalPathMS = 0
	}

	unaccountedMS := totalMS - criticalPathMS
	if unaccountedMS < 0 {
		unaccountedMS = 0
	}

	return StartupSummary{
		SchemaVersion:  StartupProfileSchema,
		TotalStartupMS: totalMS,
		AccountedMS:    accountedMS,
		CriticalPathMS: criticalPathMS,
		OverlapSavedMS: overlapSavedMS,
		DeferredMS:     deferredMS,
		UnaccountedMS:  unaccountedMS,
		TotalBytes:     totalBytes,
		Phases:         phases,
	}
}

func (p *StartupProfile) WriteJSON(w io.Writer) error {
	if p == nil || w == nil {
		return nil
	}
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	return enc.Encode(p.Snapshot())
}

var modelStartupProfiles sync.Map

func attachModelStartupProfile(m *Model, prof *StartupProfile) {
	if m == nil || prof == nil {
		return
	}
	modelStartupProfiles.Store(m, prof)
}

func ModelStartupProfile(m *Model) *StartupProfile {
	if m == nil {
		return nil
	}
	v, ok := modelStartupProfiles.Load(m)
	if !ok {
		return nil
	}
	prof, _ := v.(*StartupProfile)
	return prof
}

func LoadWithStartupProfile(dir string, prof *StartupProfile) (*Model, error) {
	if prof == nil {
		return Load(dir)
	}
	manifestSpan := prof.StartPhase(StartupPhaseManifestParse)
	var cfg Config
	if err := readJSON(filepath.Join(dir, "config.json"), &cfg); err != nil {
		manifestSpan.End(0)
		return nil, fmt.Errorf("config: %w", err)
	}
	if err := refuseDeepSeekV41Native(cfg); err != nil {
		manifestSpan.End(0)
		return nil, err
	}
	var man map[string]tensorMeta
	if err := readJSON(filepath.Join(dir, "manifest.json"), &man); err != nil {
		manifestSpan.End(0)
		return nil, fmt.Errorf("manifest: %w", err)
	}
	manifestSpan.End(0)

	ioSpan := prof.StartPhase(StartupPhaseIORead)
	raw, err := os.ReadFile(filepath.Join(dir, "weights.f32"))
	ioSpan.End(int64(len(raw)))
	if err != nil {
		return nil, fmt.Errorf("weights: %w", err)
	}
	if err := validateNativeManifest(man, raw); err != nil {
		return nil, err
	}
	repackSpan := prof.StartPhase(StartupPhaseGPURepack)
	m, err := newHFCheckpointModel(cfg, man, raw)
	repackSpan.End(int64(len(raw)))
	if err == nil && m != nil {
		attachModelStartupProfile(m, prof)
	}
	return m, err
}
