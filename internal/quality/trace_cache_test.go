package quality

import (
	"errors"
	"path/filepath"
	"sync"
	"testing"
)

type countingRunner struct {
	name  string
	calls int
	err   error
	trace Trace
}

func (r *countingRunner) Name() string { return r.name }

func (r *countingRunner) Run(c QualityCase) (Trace, error) {
	r.calls++
	if r.err != nil {
		return Trace{}, r.err
	}
	tr := r.trace
	if tr.Runner == "" {
		tr.Runner = r.name
	}
	return tr, nil
}

func TestTraceCacheKeyDeterminismAndSensitivity(t *testing.T) {
	base := DemoCase()
	base.Metadata.Model = Revision{Name: "qwen3.8", Revision: "rev-1"}
	base.Metadata.Tokenizer = Revision{Name: "qwen3.8-tok", Revision: "tok-1"}

	k1 := TraceCacheKey(base, "reference")
	k2 := TraceCacheKey(base, "reference")
	if k1 != k2 || len(k1) != 64 { //boundarylint:ignore CHANGE_DETECTOR_TEST sha256 hex key width is an algorithm invariant
		t.Fatalf("expected deterministic 64-char sha256 key, got %q vs %q", k1, k2)
	}

	variants := []struct {
		name   string
		mutate func(*QualityCase)
		runner string
	}{
		{"id", func(c *QualityCase) { c.ID = "other" }, "reference"},
		{"version", func(c *QualityCase) { c.Version = 2 }, "reference"},
		{"prompt", func(c *QualityCase) { c.Prompt = "different prompt" }, "reference"},
		{"temperature", func(c *QualityCase) { c.Params.Temperature = 0.7 }, "reference"},
		{"seed", func(c *QualityCase) { c.Params.Seed = 42 }, "reference"},
		{"model", func(c *QualityCase) { c.Metadata.Model.Revision = "rev-2" }, "reference"},
		{"tokenizer", func(c *QualityCase) { c.Metadata.Tokenizer.Revision = "tok-2" }, "reference"},
		{"runner", func(c *QualityCase) {}, "other-runner"},
	}

	for _, v := range variants {
		c := base
		v.mutate(&c)
		kv := TraceCacheKey(c, v.runner)
		if kv == k1 {
			t.Fatalf("key did not change when mutating %s", v.name)
		}
	}
}

func TestTraceCacheHitMissAndSaveLoad(t *testing.T) {
	c := DemoCase()
	cache := NewTraceCache()
	inner := &countingRunner{
		name:  "ref-model",
		trace: c.Reference,
	}
	cr := &CachedRunner{
		Inner:            inner,
		Cache:            cache,
		EstimatedCostSec: 12.5,
	}

	// First run: miss -> calls inner once.
	tr1, err := cr.Run(c)
	if err != nil {
		t.Fatalf("first run failed: %v", err)
	}
	if inner.calls != 1 {
		t.Fatalf("expected 1 inner call on miss, got %d", inner.calls)
	}
	if tr1.Text != c.Reference.Text {
		t.Fatalf("unexpected trace text: %q", tr1.Text)
	}

	// Second run: hit -> 0 inner calls, SavedCostSec increases.
	tr2, err := cr.Run(c)
	if err != nil {
		t.Fatalf("second run failed: %v", err)
	}
	if inner.calls != 1 {
		t.Fatalf("expected 1 inner call after hit, got %d", inner.calls)
	}
	if tr2.Text != c.Reference.Text {
		t.Fatalf("unexpected cached trace text: %q", tr2.Text)
	}

	stats := cache.Stats()
	if stats.Hits != 1 || stats.Misses != 1 || stats.SavedCostSec != 12.5 || stats.Entries != 1 {
		t.Fatalf("unexpected stats: %+v", stats)
	}

	// Save & Load into a fresh cache.
	path := filepath.Join(t.TempDir(), "trace_cache.json")
	if err := cache.Save(path); err != nil {
		t.Fatalf("save failed: %v", err)
	}

	reloaded := NewTraceCache()
	if err := reloaded.Load(path); err != nil {
		t.Fatalf("load failed: %v", err)
	}
	crReloaded := &CachedRunner{
		Inner:            inner,
		Cache:            reloaded,
		EstimatedCostSec: 12.5,
	}
	if _, err := crReloaded.Run(c); err != nil {
		t.Fatalf("reloaded run failed: %v", err)
	}
	if inner.calls != 1 {
		t.Fatalf("expected reloaded cache hit with 0 inner calls, got %d", inner.calls)
	}
	if rs := reloaded.Stats(); rs.Hits != 1 || rs.SavedCostSec != 12.5 {
		t.Fatalf("unexpected reloaded stats: %+v", rs)
	}
}

func TestTraceCacheDoesNotCacheErrors(t *testing.T) {
	c := DemoCase()
	cache := NewTraceCache()
	inner := &countingRunner{
		name: "flaky-ref",
		err:  errors.New("backend timeout"),
	}
	cr := &CachedRunner{Inner: inner, Cache: cache, EstimatedCostSec: 5}
	if _, err := cr.Run(c); err == nil {
		t.Fatal("expected error from inner runner")
	}
	if st := cache.Stats(); st.Entries != 0 || st.Hits != 0 || st.Misses != 0 {
		t.Fatalf("error run should not populate cache or stats: %+v", st)
	}
}

func TestTraceCacheConcurrentAccess(t *testing.T) {
	c := DemoCase()
	cache := NewTraceCache()
	inner := &countingRunner{name: "ref", trace: c.Reference}
	cr := &CachedRunner{Inner: inner, Cache: cache, EstimatedCostSec: 1.0}
	// Pre-warm so concurrent readers exercise RLock + RecordHit safely.
	if _, err := cr.Run(c); err != nil {
		t.Fatal(err)
	}

	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 20; j++ {
				if _, err := cr.Run(c); err != nil {
					t.Errorf("concurrent run failed: %v", err)
				}
			}
		}()
	}
	wg.Wait()
	if st := cache.Stats(); st.Hits != 320 {
		t.Fatalf("expected 320 hits, got %d", st.Hits)
	}
}
