package modelengine

import (
	"errors"
	"sync"
)

// ErrPrefixCacheReleased is returned when a bound factory on a released
// PrefixCache is invoked after engine close.
var ErrPrefixCacheReleased = errors.New("modelengine: prefix cache factories released")

// PrefixCache holds cached prefix entries and bound target factories
// (makeCache, makeCtx). On engine close, Release resets entries and drops
// factory references so external holders cannot keep model weights alive.
type PrefixCache struct {
	mu        sync.Mutex
	released  bool
	makeCache func() (any, error)
	makeCtx   func() (any, error)
	entries   map[string]any
}

// NewPrefixCache constructs a PrefixCache with the given target factory funcs.
func NewPrefixCache(makeCache, makeCtx func() (any, error)) *PrefixCache {
	return &PrefixCache{
		makeCache: makeCache,
		makeCtx:   makeCtx,
		entries:   make(map[string]any),
	}
}

// Put stores a prefix cache entry unless the cache has already been released.
func (c *PrefixCache) Put(key string, val any) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.released {
		return ErrPrefixCacheReleased
	}
	c.entries[key] = val
	return nil
}

// Get returns a cached prefix entry if present and not released.
func (c *PrefixCache) Get(key string) (any, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.released {
		return nil, false
	}
	v, ok := c.entries[key]
	return v, ok
}

// MakeCache invokes the bound makeCache factory or fails closed with
// ErrPrefixCacheReleased after Release has been called.
func (c *PrefixCache) MakeCache() (any, error) {
	c.mu.Lock()
	if c.released || c.makeCache == nil {
		c.mu.Unlock()
		return nil, ErrPrefixCacheReleased
	}
	fn := c.makeCache
	c.mu.Unlock()
	return fn()
}

// MakeCtx invokes the bound makeCtx factory or fails closed with
// ErrPrefixCacheReleased after Release has been called.
func (c *PrefixCache) MakeCtx() (any, error) {
	c.mu.Lock()
	if c.released || c.makeCtx == nil {
		c.mu.Unlock()
		return nil, ErrPrefixCacheReleased
	}
	fn := c.makeCtx
	c.mu.Unlock()
	return fn()
}

// Release resets cached entries, clears bound factory references, and marks the
// cache released. Safe to call multiple times.
func (c *PrefixCache) Release() {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.released = true
	c.makeCache = nil
	c.makeCtx = nil
	clear(c.entries)
	c.entries = nil
}

// Released reports whether Release has been called on the cache.
func (c *PrefixCache) Released() bool {
	if c == nil {
		return true
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.released
}

// MemoryGuard monitors a PrefixCache and releases its reference on Stop so the
// guard never retains a closed engine's cache or weights.
type MemoryGuard struct {
	mu      sync.Mutex
	prefix  *PrefixCache
	running bool
	stopped bool
}

// NewMemoryGuard constructs a MemoryGuard bound to cache.
func NewMemoryGuard(cache *PrefixCache) *MemoryGuard {
	return &MemoryGuard{
		prefix:  cache,
		running: cache != nil,
	}
}

// Stop halts guard monitoring and drops the reference to PrefixCache.
// Idempotent.
func (g *MemoryGuard) Stop() {
	if g == nil {
		return
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	g.running = false
	g.stopped = true
	g.prefix = nil
}

// HasCache reports whether the guard still holds a non-nil PrefixCache ref.
func (g *MemoryGuard) HasCache() bool {
	if g == nil {
		return false
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.prefix != nil
}

// Running reports whether the guard is currently active.
func (g *MemoryGuard) Running() bool {
	if g == nil {
		return false
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.running
}

// EngineCloseRelease performs the engine-close factory release sequence: stops
// the MemoryGuard (dropping its cache reference) and releases the PrefixCache's
// bound factories.
func EngineCloseRelease(cache *PrefixCache, guard *MemoryGuard) {
	if guard != nil {
		guard.Stop()
	}
	if cache != nil {
		cache.Release()
	}
}
