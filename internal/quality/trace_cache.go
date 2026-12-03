package quality

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sync"
)

const traceCacheSchema = "fak-quality-trace-cache/1"

type traceCacheKeyInput struct {
	ID         string         `json:"id"`
	Version    int            `json:"version"`
	Prompt     string         `json:"prompt"`
	Params     SamplingParams `json:"params"`
	Model      Revision       `json:"model"`
	Tokenizer  Revision       `json:"tokenizer"`
	RunnerName string         `json:"runner_name"`
}

// TraceCacheKey returns a deterministic SHA-256 hex digest over the case's
// content-addressable identity: (ID, Version, Prompt, Params, Model, Tokenizer,
// runnerName). Any change to prompt, sampling parameters, model/tokenizer
// revision, or runner name produces a distinct key.
func TraceCacheKey(c QualityCase, runnerName string) string {
	in := traceCacheKeyInput{
		ID:         c.ID,
		Version:    c.Version,
		Prompt:     c.Prompt,
		Params:     c.Params,
		Model:      c.Metadata.Model,
		Tokenizer:  c.Metadata.Tokenizer,
		RunnerName: runnerName,
	}
	blob, _ := json.Marshal(in)
	sum := sha256.Sum256(blob)
	return hex.EncodeToString(sum[:])
}

// TraceCacheStats is a point-in-time snapshot of TraceCache counters.
type TraceCacheStats struct {
	Entries      int     `json:"entries"`
	Hits         int     `json:"hits"`
	Misses       int     `json:"misses"`
	SavedCostSec float64 `json:"saved_cost_sec"`
}

type traceCacheFile struct {
	Schema  string           `json:"schema"`
	Entries map[string]Trace `json:"entries"`
}

// TraceCache is a thread-safe in-memory cache of pinned reference traces keyed
// by TraceCacheKey, with optional JSON file persistence.
type TraceCache struct {
	mu           sync.RWMutex
	entries      map[string]Trace
	hits         int
	misses       int
	savedCostSec float64
}

// NewTraceCache constructs an empty TraceCache.
func NewTraceCache() *TraceCache {
	return &TraceCache{
		entries: make(map[string]Trace),
	}
}

// Get looks up a trace by content-addressed key.
func (c *TraceCache) Get(key string) (Trace, bool) {
	if c == nil {
		return Trace{}, false
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	tr, ok := c.entries[key]
	if !ok {
		return Trace{}, false
	}
	return cloneTrace(tr), true
}

// Put stores a trace under key.
func (c *TraceCache) Put(key string, tr Trace) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.entries == nil {
		c.entries = make(map[string]Trace)
	}
	c.entries[key] = cloneTrace(tr)
}

// RecordHit increments the hit counter and adds costSec to SavedCostSec.
func (c *TraceCache) RecordHit(costSec float64) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.hits++
	if costSec > 0 {
		c.savedCostSec += costSec
	}
}

// RecordMiss increments the miss counter.
func (c *TraceCache) RecordMiss() {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.misses++
}

// Stats returns a consistent snapshot of cache entries, hits, misses, and saved cost.
func (c *TraceCache) Stats() TraceCacheStats {
	if c == nil {
		return TraceCacheStats{}
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	return TraceCacheStats{
		Entries:      len(c.entries),
		Hits:         c.hits,
		Misses:       c.misses,
		SavedCostSec: c.savedCostSec,
	}
}

// Save writes the cached traces to path as indented JSON.
func (c *TraceCache) Save(path string) error {
	if c == nil {
		return fmt.Errorf("trace cache: cannot save nil cache")
	}
	c.mu.RLock()
	snapshot := make(map[string]Trace, len(c.entries))
	for k, v := range c.entries {
		snapshot[k] = cloneTrace(v)
	}
	c.mu.RUnlock()

	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return fmt.Errorf("trace cache: mkdir %s: %w", dir, err)
		}
	}
	blob, err := json.MarshalIndent(traceCacheFile{
		Schema:  traceCacheSchema,
		Entries: snapshot,
	}, "", "  ")
	if err != nil {
		return fmt.Errorf("trace cache: marshal: %w", err)
	}
	if err := os.WriteFile(path, blob, 0o644); err != nil {
		return fmt.Errorf("trace cache: write %s: %w", path, err)
	}
	return nil
}

// Load reads cached traces from path into the TraceCache, replacing existing entries.
func (c *TraceCache) Load(path string) error {
	if c == nil {
		return fmt.Errorf("trace cache: cannot load into nil cache")
	}
	blob, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("trace cache: read %s: %w", path, err)
	}
	var f traceCacheFile
	if err := json.Unmarshal(blob, &f); err != nil {
		return fmt.Errorf("trace cache: parse %s: %w", path, err)
	}
	if f.Schema != traceCacheSchema {
		return fmt.Errorf("trace cache: unsupported schema %q (want %q)", f.Schema, traceCacheSchema)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.entries = make(map[string]Trace, len(f.Entries))
	for k, v := range f.Entries {
		c.entries[k] = cloneTrace(v)
	}
	return nil
}

func cloneTrace(t Trace) Trace {
	out := Trace{
		Runner: t.Runner,
		Text:   t.Text,
	}
	if len(t.Tokens) > 0 {
		out.Tokens = append([]string(nil), t.Tokens...)
	}
	if len(t.Logits) > 0 {
		out.Logits = make([][]float64, len(t.Logits))
		for i, row := range t.Logits {
			if len(row) > 0 {
				out.Logits[i] = append([]float64(nil), row...)
			}
		}
	}
	return out
}

// CachedRunner wraps an inner Runner with a TraceCache so pinned reference
// traces are served at zero recompute cost on cache hits.
type CachedRunner struct {
	Inner            Runner
	Cache            *TraceCache
	EstimatedCostSec float64
}

// Name returns the wrapped runner's name.
func (r *CachedRunner) Name() string {
	if r == nil || r.Inner == nil {
		return "cached"
	}
	return r.Inner.Name()
}

// EffectiveRequest forwards request fidelity declarations to the inner runner
// when it implements RequestAdapter.
func (r *CachedRunner) EffectiveRequest(c QualityCase) EffectiveRequest {
	if r != nil && r.Inner != nil {
		if ra, ok := r.Inner.(RequestAdapter); ok {
			return ra.EffectiveRequest(c)
		}
	}
	return EffectiveRequest{Prompt: c.Prompt, Params: c.Params}
}

// Run returns the cached trace if present, or invokes Inner.Run and caches the
// result on a miss.
func (r *CachedRunner) Run(c QualityCase) (Trace, error) {
	if r == nil || r.Inner == nil {
		return Trace{}, fmt.Errorf("cached runner: inner runner is nil")
	}
	runnerName := r.Inner.Name()
	key := TraceCacheKey(c, runnerName)
	if r.Cache != nil {
		if tr, ok := r.Cache.Get(key); ok {
			r.Cache.RecordHit(r.EstimatedCostSec)
			if tr.Runner == "" {
				tr.Runner = runnerName
			}
			return tr, nil
		}
	}
	tr, err := r.Inner.Run(c)
	if err != nil {
		return Trace{}, err
	}
	if r.Cache != nil {
		r.Cache.RecordMiss()
		r.Cache.Put(key, tr)
	}
	return tr, nil
}
