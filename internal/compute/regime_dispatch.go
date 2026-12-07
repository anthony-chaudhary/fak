package compute

import (
	"math/bits"
	"sort"
	"sync"
	"time"
)

type KernelRegimeKey struct {
	Op          string `json:"op"`
	Quant       string `json:"quant"`
	Arch        string `json:"arch"`
	BatchBucket int    `json:"batch_bucket"`
	SeqBucket   int    `json:"seq_bucket"`
}

func BucketPowerOfTwo(n int) int {
	if n <= 1 {
		return 1
	}
	shift := bits.Len(uint(n - 1))
	if shift >= bits.UintSize-1 {
		return 1 << (bits.UintSize - 2)
	}
	return 1 << shift
}

func NewKernelRegimeKey(op, quant, arch string, batch, seqLen int) KernelRegimeKey {
	return KernelRegimeKey{
		Op:          op,
		Quant:       quant,
		Arch:        arch,
		BatchBucket: BucketPowerOfTwo(batch),
		SeqBucket:   BucketPowerOfTwo(seqLen),
	}
}

func (k KernelRegimeKey) Normalize() KernelRegimeKey {
	k.BatchBucket = BucketPowerOfTwo(k.BatchBucket)
	k.SeqBucket = BucketPowerOfTwo(k.SeqBucket)
	return k
}

type KernelRegimeConfig struct {
	EWMAAlpha  float64
	MinSamples int
	MinSpeedup float64
	Cooldown   time.Duration
	Now        func() time.Time
}

func DefaultKernelRegimeConfig() KernelRegimeConfig {
	return KernelRegimeConfig{
		EWMAAlpha:  0.2,
		MinSamples: 8,
		MinSpeedup: 1.05,
		Cooldown:   30 * time.Second,
		Now:        time.Now,
	}
}

type KernelRegimeDecision struct {
	Key         KernelRegimeKey `json:"key"`
	Variant     string          `json:"variant"`
	Control     string          `json:"control"`
	IsCandidate bool            `json:"is_candidate"`
	Promoted    bool            `json:"promoted"`
	Reason      string          `json:"reason"`
	Speedup     float64         `json:"speedup,omitempty"`
}

type KernelRegimeVariantStats struct {
	Variant      string  `json:"variant"`
	IsControl    bool    `json:"is_control"`
	Samples      int     `json:"samples"`
	EWMAMs       float64 `json:"ewma_ms"`
	Quarantined  bool    `json:"quarantined,omitempty"`
	FailureCount int     `json:"failure_count,omitempty"`
	LastError    string  `json:"last_error,omitempty"`
}

type KernelRegimeEntrySnapshot struct {
	Key         KernelRegimeKey            `json:"key"`
	Control     string                     `json:"control"`
	Active      string                     `json:"active"`
	Promoted    bool                       `json:"promoted"`
	Promotions  int                        `json:"promotions"`
	Reverts     int                        `json:"reverts"`
	Quarantined int                        `json:"quarantined"`
	Variants    []KernelRegimeVariantStats `json:"variants"`
}

type KernelRegimeSnapshot struct {
	Regimes     int                         `json:"regimes"`
	Promoted    int                         `json:"promoted"`
	Quarantined int                         `json:"quarantined"`
	Reverts     int                         `json:"reverts"`
	Entries     []KernelRegimeEntrySnapshot `json:"entries,omitempty"`
}

type kernelRegimeVariantState struct {
	variant      string
	samples      int
	ewmaNs       float64
	quarantined  bool
	failureCount int
	lastError    string
}

type kernelRegimeEntry struct {
	key        KernelRegimeKey
	control    string
	active     string
	promoted   bool
	reason     string
	promotions int
	reverts    int
	lastSwitch time.Time
	variants   map[string]*kernelRegimeVariantState
}

type KernelRegimeTable struct {
	mu      sync.RWMutex
	cfg     KernelRegimeConfig
	entries map[KernelRegimeKey]*kernelRegimeEntry
}

var defaultKernelRegimeTable = NewKernelRegimeTable()

func DefaultKernelRegimeTable() *KernelRegimeTable {
	return defaultKernelRegimeTable
}

func NewKernelRegimeTable(cfgs ...KernelRegimeConfig) *KernelRegimeTable {
	cfg := DefaultKernelRegimeConfig()
	if len(cfgs) > 0 {
		in := cfgs[0]
		if in.EWMAAlpha > 0 && in.EWMAAlpha <= 1 {
			cfg.EWMAAlpha = in.EWMAAlpha
		}
		if in.MinSamples > 0 {
			cfg.MinSamples = in.MinSamples
		}
		if in.MinSpeedup > 1.0 {
			cfg.MinSpeedup = in.MinSpeedup
		}
		if in.Cooldown >= 0 {
			cfg.Cooldown = in.Cooldown
		}
		if in.Now != nil {
			cfg.Now = in.Now
		}
	}
	return &KernelRegimeTable{
		cfg:     cfg,
		entries: make(map[KernelRegimeKey]*kernelRegimeEntry),
	}
}

func (t *KernelRegimeTable) now() time.Time {
	if t.cfg.Now != nil {
		return t.cfg.Now()
	}
	return time.Now()
}

func (t *KernelRegimeTable) ensureEntryLocked(key KernelRegimeKey) *kernelRegimeEntry {
	nk := key.Normalize()
	e, ok := t.entries[nk]
	if !ok {
		e = &kernelRegimeEntry{
			key:      nk,
			reason:   "unregistered",
			variants: make(map[string]*kernelRegimeVariantState),
		}
		t.entries[nk] = e
	}
	return e
}

func (e *kernelRegimeEntry) ensureVariantLocked(variant string) *kernelRegimeVariantState {
	v, ok := e.variants[variant]
	if !ok {
		v = &kernelRegimeVariantState{variant: variant}
		e.variants[variant] = v
	}
	return v
}

func (t *KernelRegimeTable) RegisterControl(key KernelRegimeKey, variant string) {
	if variant == "" {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	e := t.ensureEntryLocked(key)
	prevControl := e.control
	e.control = variant
	e.ensureVariantLocked(variant)
	if e.active == "" || e.active == prevControl {
		e.active = variant
		e.promoted = false
		e.reason = "control"
	}
}

func (t *KernelRegimeTable) RegisterCandidate(key KernelRegimeKey, variant string) {
	if variant == "" {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	e := t.ensureEntryLocked(key)
	e.ensureVariantLocked(variant)
}

func (t *KernelRegimeTable) Select(key KernelRegimeKey) KernelRegimeDecision {
	nk := key.Normalize()
	t.mu.RLock()
	defer t.mu.RUnlock()
	e, ok := t.entries[nk]
	if !ok {
		return KernelRegimeDecision{
			Key:    nk,
			Reason: "unregistered",
		}
	}
	var speedup float64
	if e.active != "" && e.control != "" && e.active != e.control {
		ctrl := e.variants[e.control]
		act := e.variants[e.active]
		if ctrl != nil && act != nil && ctrl.ewmaNs > 0 && act.ewmaNs > 0 {
			speedup = ctrl.ewmaNs / act.ewmaNs
		}
	}
	return KernelRegimeDecision{
		Key:         nk,
		Variant:     e.active,
		Control:     e.control,
		IsCandidate: e.active != "" && e.active != e.control,
		Promoted:    e.promoted,
		Reason:      e.reason,
		Speedup:     speedup,
	}
}

func (t *KernelRegimeTable) ObserveLatency(key KernelRegimeKey, variant string, dur time.Duration) {
	if variant == "" || dur <= 0 {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	e := t.ensureEntryLocked(key)
	v := e.ensureVariantLocked(variant)
	sample := float64(dur.Nanoseconds())
	if v.samples == 0 {
		v.ewmaNs = sample
	} else {
		v.ewmaNs = t.cfg.EWMAAlpha*sample + (1.0-t.cfg.EWMAAlpha)*v.ewmaNs
	}
	v.samples++
	t.evaluateLocked(e, t.now())
}

func (t *KernelRegimeTable) evaluateLocked(e *kernelRegimeEntry, now time.Time) {
	if e.control == "" {
		return
	}
	ctrl := e.variants[e.control]
	if ctrl == nil || ctrl.samples < t.cfg.MinSamples || ctrl.ewmaNs <= 0 {
		return
	}
	if !e.lastSwitch.IsZero() && t.cfg.Cooldown > 0 && now.Sub(e.lastSwitch) < t.cfg.Cooldown {
		return
	}

	var best *kernelRegimeVariantState
	for _, v := range e.variants {
		if v.variant == e.control || v.quarantined || v.samples < t.cfg.MinSamples || v.ewmaNs <= 0 {
			continue
		}
		if best == nil || v.ewmaNs < best.ewmaNs || (v.ewmaNs == best.ewmaNs && v.variant < best.variant) {
			best = v
		}
	}

	if e.active == "" || e.active == e.control {
		if best != nil && ctrl.ewmaNs >= best.ewmaNs*t.cfg.MinSpeedup {
			e.active = best.variant
			e.promoted = true
			e.promotions++
			e.lastSwitch = now
			e.reason = "promoted"
		}
		return
	}

	cur := e.variants[e.active]
	if cur == nil || cur.quarantined {
		e.active = e.control
		e.promoted = false
		e.reverts++
		e.lastSwitch = now
		e.reason = "reverted_fail_closed"
		return
	}
	if best != nil && best.variant != cur.variant && cur.ewmaNs >= best.ewmaNs*t.cfg.MinSpeedup {
		e.active = best.variant
		e.promoted = true
		e.promotions++
		e.lastSwitch = now
		e.reason = "promoted"
		return
	}
	if cur.ewmaNs >= ctrl.ewmaNs*t.cfg.MinSpeedup {
		e.active = e.control
		e.promoted = false
		e.lastSwitch = now
		e.reason = "control"
	}
}

func (t *KernelRegimeTable) RecordFailure(key KernelRegimeKey, variant string, err error) {
	if variant == "" {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	e := t.ensureEntryLocked(key)
	v := e.ensureVariantLocked(variant)
	v.failureCount++
	if err != nil {
		v.lastError = err.Error()
	} else {
		v.lastError = "execution failure"
	}
	if variant == e.control {
		return
	}
	v.quarantined = true
	if e.active == variant {
		e.active = e.control
		e.promoted = false
		e.reverts++
		e.lastSwitch = t.now()
		e.reason = "reverted_fail_closed"
	}
}

func (t *KernelRegimeTable) Snapshot() KernelRegimeSnapshot {
	t.mu.RLock()
	defer t.mu.RUnlock()

	snap := KernelRegimeSnapshot{
		Regimes: len(t.entries),
		Entries: make([]KernelRegimeEntrySnapshot, 0, len(t.entries)),
	}
	for _, e := range t.entries {
		entrySnap := KernelRegimeEntrySnapshot{
			Key:        e.key,
			Control:    e.control,
			Active:     e.active,
			Promoted:   e.promoted,
			Promotions: e.promotions,
			Reverts:    e.reverts,
			Variants:   make([]KernelRegimeVariantStats, 0, len(e.variants)),
		}
		for _, v := range e.variants {
			if v.quarantined {
				entrySnap.Quarantined++
			}
			entrySnap.Variants = append(entrySnap.Variants, KernelRegimeVariantStats{
				Variant:      v.variant,
				IsControl:    v.variant == e.control,
				Samples:      v.samples,
				EWMAMs:       v.ewmaNs / 1e6,
				Quarantined:  v.quarantined,
				FailureCount: v.failureCount,
				LastError:    v.lastError,
			})
		}
		sort.Slice(entrySnap.Variants, func(i, j int) bool {
			return entrySnap.Variants[i].Variant < entrySnap.Variants[j].Variant
		})
		if e.promoted {
			snap.Promoted++
		}
		snap.Quarantined += entrySnap.Quarantined
		snap.Reverts += e.reverts
		snap.Entries = append(snap.Entries, entrySnap)
	}
	sort.Slice(snap.Entries, func(i, j int) bool {
		a, b := snap.Entries[i].Key, snap.Entries[j].Key
		if a.Op != b.Op {
			return a.Op < b.Op
		}
		if a.Quant != b.Quant {
			return a.Quant < b.Quant
		}
		if a.Arch != b.Arch {
			return a.Arch < b.Arch
		}
		if a.BatchBucket != b.BatchBucket {
			return a.BatchBucket < b.BatchBucket
		}
		return a.SeqBucket < b.SeqBucket
	})
	return snap
}
