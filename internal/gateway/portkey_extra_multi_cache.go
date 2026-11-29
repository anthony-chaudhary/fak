package gateway

import (
	"sync"
	"time"
)

// CachePurpose selects which cache backend handles an operation.
type CachePurpose string

const (
	CachePurposeResponse CachePurpose = "response"
	CachePurposeSession  CachePurpose = "session"
	CachePurposeConfig   CachePurpose = "config"
)

// PurposeCacheBackend is the storage contract for a purpose-specific cache.
type PurposeCacheBackend interface {
	Get(key string) ([]byte, bool)
	Set(key string, val []byte, ttl time.Duration)
}

// MemoryPurposeCache is an in-memory PurposeCacheBackend with TTL expiration.
type MemoryPurposeCache struct {
	mu    sync.RWMutex
	items map[string]memoryCacheEntry
	now   func() time.Time
}

type memoryCacheEntry struct {
	val       []byte
	expiresAt time.Time
}

// NewMemoryPurposeCache creates an in-memory cache backend.
func NewMemoryPurposeCache(nowFn func() time.Time) *MemoryPurposeCache {
	if nowFn == nil {
		nowFn = time.Now
	}
	return &MemoryPurposeCache{
		items: make(map[string]memoryCacheEntry),
		now:   nowFn,
	}
}

func (m *MemoryPurposeCache) Get(key string) ([]byte, bool) {
	m.mu.RLock()
	e, ok := m.items[key]
	m.mu.RUnlock()
	if !ok {
		return nil, false
	}
	if !e.expiresAt.IsZero() && m.now().After(e.expiresAt) {
		return nil, false
	}
	return append([]byte(nil), e.val...), true
}

func (m *MemoryPurposeCache) Set(key string, val []byte, ttl time.Duration) {
	var exp time.Time
	if ttl > 0 {
		exp = m.now().Add(ttl)
	}
	m.mu.Lock()
	m.items[key] = memoryCacheEntry{val: append([]byte(nil), val...), expiresAt: exp}
	m.mu.Unlock()
}

// MultiBackendCache routes cache reads/writes to purpose-specific backends.
type MultiBackendCache struct {
	backends map[CachePurpose]PurposeCacheBackend
	fallback PurposeCacheBackend
}

// NewMultiBackendCache creates a multi-backend cache router.
func NewMultiBackendCache(fallback PurposeCacheBackend, backends map[CachePurpose]PurposeCacheBackend) *MultiBackendCache {
	cp := make(map[CachePurpose]PurposeCacheBackend, len(backends))
	for k, v := range backends {
		cp[k] = v
	}
	return &MultiBackendCache{backends: cp, fallback: fallback}
}

func (c *MultiBackendCache) backendFor(p CachePurpose) PurposeCacheBackend {
	if b, ok := c.backends[p]; ok && b != nil {
		return b
	}
	return c.fallback
}

func (c *MultiBackendCache) Get(purpose CachePurpose, key string) ([]byte, bool) {
	b := c.backendFor(purpose)
	if b == nil {
		return nil, false
	}
	return b.Get(key)
}

func (c *MultiBackendCache) Set(purpose CachePurpose, key string, val []byte, ttl time.Duration) {
	if b := c.backendFor(purpose); b != nil {
		b.Set(key, val, ttl)
	}
}
