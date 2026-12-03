package modelengine

import (
	"errors"
	"testing"
)

func TestEngineClosePrefixCacheRelease(t *testing.T) {
	cache := NewPrefixCache(
		func() (any, error) { return "kv-cache", nil },
		func() (any, error) { return "kv-ctx", nil },
	)
	guard := NewMemoryGuard(cache)

	if err := cache.Put("p0", 42); err != nil {
		t.Fatalf("unexpected put error: %v", err)
	}
	if v, ok := cache.Get("p0"); !ok || v != 42 {
		t.Fatalf("expected cached entry 42, got %v (ok=%v)", v, ok)
	}
	if _, err := cache.MakeCache(); err != nil {
		t.Fatalf("unexpected MakeCache error before release: %v", err)
	}
	if _, err := cache.MakeCtx(); err != nil {
		t.Fatalf("unexpected MakeCtx error before release: %v", err)
	}
	if !guard.Running() || !guard.HasCache() {
		t.Fatalf("expected active guard holding cache before close")
	}

	EngineCloseRelease(cache, guard)
	// Idempotent second call must not panic.
	EngineCloseRelease(cache, guard)

	if guard.Running() || guard.HasCache() {
		t.Fatalf("expected guard stopped and cache reference dropped")
	}
	if !cache.Released() {
		t.Fatalf("expected cache marked released")
	}
	if _, ok := cache.Get("p0"); ok {
		t.Fatalf("expected entries cleared after release")
	}
	if _, err := cache.MakeCache(); !errors.Is(err, ErrPrefixCacheReleased) {
		t.Fatalf("expected ErrPrefixCacheReleased from MakeCache, got %v", err)
	}
	if _, err := cache.MakeCtx(); !errors.Is(err, ErrPrefixCacheReleased) {
		t.Fatalf("expected ErrPrefixCacheReleased from MakeCtx, got %v", err)
	}
	if err := cache.Put("p1", 99); !errors.Is(err, ErrPrefixCacheReleased) {
		t.Fatalf("expected ErrPrefixCacheReleased from Put, got %v", err)
	}
}
