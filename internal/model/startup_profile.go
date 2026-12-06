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
	StartupPhaseCUDACtxInit   = "cuda_ctx_init"
	StartupPhaseModuleLoad    = "module_load"
	StartupPhaseManifestParse = "manifest_parse"
	StartupPhaseIORead        = "io_read"
	StartupPhaseH2DDMA        = "h2d_dma"
	StartupPhaseGPURepack     = "gpu_repack"
	StartupPhaseKVAlloc       = "kv_alloc"
	StartupPhaseGraphCapture  = "graph_capture"
	StartupProfileSchema      = "fak.startup_profile.v1"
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
}

type StartupSummary struct {
	SchemaVersion  string         `json:"schema_version"`
	TotalStartupMS float64        `json:"total_startup_ms"`
	AccountedMS    float64        `json:"accounted_ms"`
	UnaccountedMS  float64        `json:"unaccounted_ms"`
	TotalBytes     int64          `json:"total_bytes,omitempty"`
	Phases         []StartupPhase `json:"phases"`
}

type phaseAccum struct {
	dur   time.Duration
	bytes int64
	calls int
}

type StartupProfile struct {
	mu      sync.Mutex
	started time.Time
	ended   time.Time
	phases  map[string]*phaseAccum
}

type StartupPhaseSpan struct {
	p     *StartupProfile
	name  string
	start time.Time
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

func (s StartupPhaseSpan) End(bytes int64) {
	if s.p == nil {
		return
	}
	s.p.RecordPhase(s.name, time.Since(s.start), bytes)
}

func (p *StartupProfile) RecordPhase(name string, dur time.Duration, bytes int64) {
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
	p.mu.Unlock()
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
	var totalBytes int64

	appendPhase := func(name string, acc *phaseAccum) {
		var durMS float64
		var bytes int64
		var calls int
		var gbps float64
		if acc != nil {
			durMS = float64(acc.dur.Nanoseconds()) / 1e6
			bytes = acc.bytes
			calls = acc.calls
			if bytes > 0 && acc.dur > 0 {
				gbps = float64(bytes) / 1e9 / acc.dur.Seconds()
			}
			accountedMS += durMS
			totalBytes += bytes
		}
		phases = append(phases, StartupPhase{
			Name:            name,
			DurationMS:      durMS,
			Bytes:           bytes,
			ThroughputGBSec: gbps,
			Calls:           calls,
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

	unaccountedMS := totalMS - accountedMS
	if unaccountedMS < 0 {
		unaccountedMS = 0
	}

	return StartupSummary{
		SchemaVersion:  StartupProfileSchema,
		TotalStartupMS: totalMS,
		AccountedMS:    accountedMS,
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
