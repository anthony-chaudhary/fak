package model

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
)

// ExpertUsageHistogramSchema is the host-free schema tag for the persisted cross-session histogram.
const ExpertUsageHistogramSchema = "fak.expert-usage-histogram/v1"

type expertUsageKey struct {
	layer  int
	expert int
}

type ExpertUsageCount struct {
	Layer  int     `json:"layer"`
	Expert int     `json:"expert"`
	Count  float64 `json:"count"`
}

type expertUsageHistogramFile struct {
	Schema string             `json:"schema"`
	Counts []ExpertUsageCount `json:"counts"`
}

type ExpertUsageHistogram struct {
	counts map[expertUsageKey]float64
}

// NewExpertUsageHistogram returns an empty histogram.
func NewExpertUsageHistogram() *ExpertUsageHistogram {
	return &ExpertUsageHistogram{counts: map[expertUsageKey]float64{}}
}

func (h *ExpertUsageHistogram) Observe(layer, expert int, weight float64) {
	if h == nil || layer < 0 || expert < 0 || weight <= 0 {
		return
	}
	h.counts[expertUsageKey{layer, expert}] += weight
}

func (h *ExpertUsageHistogram) ObserveTrace(trace ExpertAccessTrace) {
	if h == nil {
		return
	}
	for _, e := range trace.Events {
		h.Observe(e.Layer, e.Expert, 1)
	}
}

// Count returns the accumulated weight for (layer,expert), or 0 if never observed.
func (h *ExpertUsageHistogram) Count(layer, expert int) float64 {
	if h == nil {
		return 0
	}
	return h.counts[expertUsageKey{layer, expert}]
}

// Len is the number of distinct (layer,expert) pairs carrying a counter.
func (h *ExpertUsageHistogram) Len() int {
	if h == nil {
		return 0
	}
	return len(h.counts)
}

func (h *ExpertUsageHistogram) Add(other *ExpertUsageHistogram) {
	if h == nil || other == nil {
		return
	}
	for k, v := range other.counts {
		h.counts[k] += v
	}
}

func (h *ExpertUsageHistogram) Decay(factor float64) {
	if h == nil || factor <= 0 || factor > 1 {
		return
	}
	for k := range h.counts {
		h.counts[k] *= factor
	}
}

func (h *ExpertUsageHistogram) sortedCounts() []ExpertUsageCount {
	out := make([]ExpertUsageCount, 0, len(h.counts))
	for k, v := range h.counts {
		out = append(out, ExpertUsageCount{Layer: k.layer, Expert: k.expert, Count: v})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Count != out[j].Count {
			return out[i].Count > out[j].Count
		}
		if out[i].Layer != out[j].Layer {
			return out[i].Layer < out[j].Layer
		}
		return out[i].Expert < out[j].Expert
	})
	return out
}

func (h *ExpertUsageHistogram) HotSet(budget int) []ExpertUsageCount {
	if h == nil || budget <= 0 {
		return nil
	}
	sorted := h.sortedCounts()
	if budget > len(sorted) {
		budget = len(sorted)
	}
	return append([]ExpertUsageCount(nil), sorted[:budget]...)
}

func (h *ExpertUsageHistogram) Persist(path string) error {
	if h == nil {
		return fmt.Errorf("model: persist nil histogram")
	}
	file := expertUsageHistogramFile{Schema: ExpertUsageHistogramSchema, Counts: h.sortedCounts()}
	data, err := json.MarshalIndent(file, "", "  ")
	if err != nil {
		return fmt.Errorf("model: marshal histogram: %w", err)
	}
	data = append(data, '\n')
	dir := filepath.Dir(path)
	tmp, err := os.CreateTemp(dir, ".expert-usage-*.tmp")
	if err != nil {
		return fmt.Errorf("model: histogram temp in %s: %w", dir, err)
	}
	tmpName := tmp.Name()
	renamed := false
	defer func() {
		if !renamed {
			_ = os.Remove(tmpName) // best-effort cleanup if we failed before the rename landed
		}
	}()
	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		return fmt.Errorf("model: write histogram: %w", err)
	}
	if err := tmp.Sync(); err != nil {
		tmp.Close()
		return fmt.Errorf("model: sync histogram: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("model: close histogram: %w", err)
	}
	if err := os.Rename(tmpName, path); err != nil {
		return fmt.Errorf("model: rename histogram over %s: %w", path, err)
	}
	renamed = true
	return nil
}

func LoadExpertUsageHistogram(path string) (*ExpertUsageHistogram, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return NewExpertUsageHistogram(), nil
		}
		return nil, fmt.Errorf("model: read histogram %s: %w", path, err)
	}
	var file expertUsageHistogramFile
	if err := json.Unmarshal(data, &file); err != nil {
		return nil, fmt.Errorf("model: parse histogram %s: %w", path, err)
	}
	if file.Schema != ExpertUsageHistogramSchema {
		return nil, fmt.Errorf("model: histogram %s schema %q, want %q", path, file.Schema, ExpertUsageHistogramSchema)
	}
	h := NewExpertUsageHistogram()
	for _, c := range file.Counts {
		h.Observe(c.Layer, c.Expert, c.Count)
	}
	return h, nil
}

func SumExpertUsageHistograms(paths ...string) (*ExpertUsageHistogram, error) {
	sum := NewExpertUsageHistogram()
	for _, p := range paths {
		h, err := LoadExpertUsageHistogram(p)
		if err != nil {
			return nil, err
		}
		sum.Add(h)
	}
	return sum, nil
}

type ExpertPinSet struct {
	budget int
	pinned map[expertUsageKey]bool
	heat   *ExpertUsageHistogram // the live, decaying heat the actuator repins against
}

func WarmStartExpertPins(hist *ExpertUsageHistogram, budget int) *ExpertPinSet {
	p := &ExpertPinSet{budget: budget, pinned: map[expertUsageKey]bool{}, heat: NewExpertUsageHistogram()}
	p.heat.Add(hist)
	for _, c := range hist.HotSet(budget) {
		p.pinned[expertUsageKey{c.Layer, c.Expert}] = true
	}
	return p
}

// IsPinned reports whether (layer,expert) is currently pinned.
func (p *ExpertPinSet) IsPinned(layer, expert int) bool {
	return p != nil && p.pinned[expertUsageKey{layer, expert}]
}

// Len is the number of currently pinned experts.
func (p *ExpertPinSet) Len() int {
	if p == nil {
		return 0
	}
	return len(p.pinned)
}

func (p *ExpertPinSet) Pins() []ExpertUsageCount {
	if p == nil {
		return nil
	}
	out := make([]ExpertUsageCount, 0, len(p.pinned))
	for k := range p.pinned {
		out = append(out, ExpertUsageCount{Layer: k.layer, Expert: k.expert, Count: p.heat.Count(k.layer, k.expert)})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Layer != out[j].Layer {
			return out[i].Layer < out[j].Layer
		}
		return out[i].Expert < out[j].Expert
	})
	return out
}

type ExpertPinSwap struct {
	OutLayer, OutExpert int     // the coldest-pinned expert unpinned
	InLayer, InExpert   int     // the hottest-recent unpinned expert pinned in its place
	OutHeat, InHeat     float64 // their heats at the swap (InHeat strictly exceeds OutHeat)
}

func (p *ExpertPinSet) RepinPass(recent *ExpertUsageHistogram, decay float64, maxSwaps int) []ExpertPinSwap {
	if p == nil {
		return nil
	}
	p.heat.Decay(decay)
	p.heat.Add(recent)
	if maxSwaps <= 0 {
		return nil
	}
	pinned := p.pinsByHeatAsc()
	candidates := p.unpinnedByHeatDesc()
	swaps := make([]ExpertPinSwap, 0, maxSwaps)
	ci := 0
	for _, cold := range pinned {
		if len(swaps) >= maxSwaps || ci >= len(candidates) {
			break
		}
		hot := candidates[ci]
		coldHeat := p.heat.Count(cold.layer, cold.expert)
		hotHeat := p.heat.Count(hot.layer, hot.expert)
		if hotHeat <= coldHeat {
			break // the hottest remaining candidate no longer beats the coldest pin — stable, stop early
		}
		delete(p.pinned, cold)
		p.pinned[hot] = true
		swaps = append(swaps, ExpertPinSwap{
			OutLayer: cold.layer, OutExpert: cold.expert, OutHeat: coldHeat,
			InLayer: hot.layer, InExpert: hot.expert, InHeat: hotHeat,
		})
		ci++
	}
	return swaps
}

func (p *ExpertPinSet) pinsByHeatAsc() []expertUsageKey {
	keys := make([]expertUsageKey, 0, len(p.pinned))
	for k := range p.pinned {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		hi, hj := p.heat.Count(keys[i].layer, keys[i].expert), p.heat.Count(keys[j].layer, keys[j].expert)
		if hi != hj {
			return hi < hj
		}
		if keys[i].layer != keys[j].layer {
			return keys[i].layer < keys[j].layer
		}
		return keys[i].expert < keys[j].expert
	})
	return keys
}

func (p *ExpertPinSet) unpinnedByHeatDesc() []expertUsageKey {
	keys := make([]expertUsageKey, 0, len(p.heat.counts))
	for k := range p.heat.counts {
		if p.pinned[k] {
			continue
		}
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		hi, hj := p.heat.Count(keys[i].layer, keys[i].expert), p.heat.Count(keys[j].layer, keys[j].expert)
		if hi != hj {
			return hi > hj
		}
		if keys[i].layer != keys[j].layer {
			return keys[i].layer < keys[j].layer
		}
		return keys[i].expert < keys[j].expert
	})
	return keys
}

func (r *pagedRing) WarmStartPins(hist *ExpertUsageHistogram, budget int) {
	r.pins = WarmStartExpertPins(hist, budget)
}

func (r *pagedRing) RepinPass(recent *ExpertUsageHistogram, decay float64, maxSwaps int) []ExpertPinSwap {
	if r.pins == nil {
		return nil
	}
	return r.pins.RepinPass(recent, decay, maxSwaps)
}

func (r *pagedRing) isExpertPinned(layer, expert int) bool {
	return r.pins != nil && r.pins.IsPinned(layer, expert)
}
