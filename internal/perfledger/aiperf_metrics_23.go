package perfledger

import (
	"container/list"
	"sort"
	"strings"
	"sync"
)

// PromUnit represents an inferred Prometheus metric unit.
type PromUnit string

const (
	PromUnitUnknown      PromUnit = ""
	PromUnitRatio        PromUnit = "ratio"
	PromUnitPercent      PromUnit = "percent"
	PromUnitSeconds      PromUnit = "seconds"
	PromUnitMilliseconds PromUnit = "milliseconds"
	PromUnitMicroseconds PromUnit = "microseconds"
	PromUnitNanoseconds  PromUnit = "nanoseconds"
	PromUnitBytes        PromUnit = "bytes"
	PromUnitTokens       PromUnit = "tokens"
	PromUnitRequests     PromUnit = "requests"
	PromUnitCount        PromUnit = "count"
)

type promSuffixRule struct {
	suffix string
	unit   PromUnit
}

var promSuffixRules = func() []promSuffixRule {
	rules := []promSuffixRule{
		{suffix: "_microseconds_total", unit: PromUnitMicroseconds},
		{suffix: "_milliseconds_total", unit: PromUnitMilliseconds},
		{suffix: "_nanoseconds_total", unit: PromUnitNanoseconds},
		{suffix: "_seconds_total", unit: PromUnitSeconds},
		{suffix: "_microseconds", unit: PromUnitMicroseconds},
		{suffix: "_milliseconds", unit: PromUnitMilliseconds},
		{suffix: "_nanoseconds", unit: PromUnitNanoseconds},
		{suffix: "_seconds", unit: PromUnitSeconds},
		{suffix: "_bytes_total", unit: PromUnitBytes},
		{suffix: "_bytes", unit: PromUnitBytes},
		{suffix: "_tokens_total", unit: PromUnitTokens},
		{suffix: "_tokens", unit: PromUnitTokens},
		{suffix: "_requests_total", unit: PromUnitRequests},
		{suffix: "_requests", unit: PromUnitRequests},
		{suffix: "_percent", unit: PromUnitPercent},
		{suffix: "_ratio", unit: PromUnitRatio},
		{suffix: "_total", unit: PromUnitCount},
		{suffix: "_count", unit: PromUnitCount},
	}
	sort.SliceStable(rules, func(i, j int) bool {
		return len(rules[i].suffix) > len(rules[j].suffix)
	})
	return rules
}()

type promUnitCacheKey struct {
	name string
	desc string
}

type promUnitCacheEntry struct {
	key  promUnitCacheKey
	unit PromUnit
}

// PromUnitInferer infers Prometheus metric units with an LRU cache.
type PromUnitInferer struct {
	mu      sync.Mutex
	cap     int
	ll      *list.List
	entries map[promUnitCacheKey]*list.Element
	hits    uint64
	misses  uint64
}

// NewPromUnitInferer constructs an LRU-cached Prometheus unit inferer.
func NewPromUnitInferer(capacity int) *PromUnitInferer {
	if capacity <= 0 {
		capacity = 256
	}
	return &PromUnitInferer{
		cap:     capacity,
		ll:      list.New(),
		entries: make(map[promUnitCacheKey]*list.Element, capacity),
	}
}

// Infer resolves a metric unit using the priority chain:
// description scale ("(0-1)"/"(0-100)") > description text ("in seconds", etc.) > longest-first name suffix.
func (p *PromUnitInferer) Infer(metricName, description string) PromUnit {
	key := promUnitCacheKey{name: metricName, desc: description}
	p.mu.Lock()
	if elem, ok := p.entries[key]; ok {
		p.ll.MoveToFront(elem)
		p.hits++
		unit := elem.Value.(promUnitCacheEntry).unit
		p.mu.Unlock()
		return unit
	}
	p.misses++
	p.mu.Unlock()

	unit := inferPromUnitUncached(metricName, description)

	p.mu.Lock()
	if elem, ok := p.entries[key]; ok {
		p.ll.MoveToFront(elem)
	} else {
		elem := p.ll.PushFront(promUnitCacheEntry{key: key, unit: unit})
		p.entries[key] = elem
		if p.ll.Len() > p.cap {
			oldest := p.ll.Back()
			if oldest != nil {
				p.ll.Remove(oldest)
				delete(p.entries, oldest.Value.(promUnitCacheEntry).key)
			}
		}
	}
	p.mu.Unlock()
	return unit
}

// CacheLen returns the number of entries currently in the LRU cache.
func (p *PromUnitInferer) CacheLen() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.ll.Len()
}

// CacheStats returns (hits, misses) for the LRU cache.
func (p *PromUnitInferer) CacheStats() (hits, misses uint64) {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.hits, p.misses
}

func inferPromUnitUncached(metricName, description string) PromUnit {
	desc := strings.ToLower(description)
	// 1. Description scale markers take highest priority.
	if strings.Contains(desc, "(0-1)") || strings.Contains(desc, "[0-1]") {
		return PromUnitRatio
	}
	if strings.Contains(desc, "(0-100)") || strings.Contains(desc, "[0-100]") {
		return PromUnitPercent
	}

	// 2. Description text units.
	descPhrases := []struct {
		phrase string
		unit   PromUnit
	}{
		{"in microseconds", PromUnitMicroseconds},
		{"in milliseconds", PromUnitMilliseconds},
		{"in nanoseconds", PromUnitNanoseconds},
		{"in seconds", PromUnitSeconds},
		{"in bytes", PromUnitBytes},
		{"in percent", PromUnitPercent},
		{"in tokens", PromUnitTokens},
		{"in requests", PromUnitRequests},
	}
	for _, dp := range descPhrases {
		if strings.Contains(desc, dp.phrase) {
			return dp.unit
		}
	}

	// 3. Longest-first metric name suffix table.
	name := strings.ToLower(strings.TrimSpace(metricName))
	for _, r := range promSuffixRules {
		if strings.HasSuffix(name, r.suffix) {
			return r.unit
		}
	}
	return PromUnitUnknown
}
