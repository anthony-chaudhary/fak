// SPDX-License-Identifier: Apache-2.0

package cudadrv

import (
	"container/list"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"sync"
)

const (
	DefaultCacheMaxEntries = 128
	DefaultCacheMaxBytes   = 64 << 20
)

var (
	ErrCacheClosed   = errors.New("cudadrv: module cache is closed")
	ErrCacheOversize = errors.New("cudadrv: module image exceeds cache max bytes")
)

type CacheKey struct {
	SourceHash       string
	CompilerFlags    []string
	ToolchainVersion string
	SMArch           string
	ConstParams      string
}

func HashBytes(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func (k CacheKey) Digest() string {
	h := sha256.New()
	writeLenPrefixed(h, k.SourceHash)
	writeLenPrefixed(h, k.ToolchainVersion)
	writeLenPrefixed(h, k.SMArch)
	writeLenPrefixed(h, k.ConstParams)
	var count [4]byte
	binary.LittleEndian.PutUint32(count[:], uint32(len(k.CompilerFlags)))
	_, _ = h.Write(count[:])
	for _, flag := range k.CompilerFlags {
		writeLenPrefixed(h, flag)
	}
	return hex.EncodeToString(h.Sum(nil))
}

func writeLenPrefixed(w interface{ Write([]byte) (int, error) }, s string) {
	var n [4]byte
	binary.LittleEndian.PutUint32(n[:], uint32(len(s)))
	_, _ = w.Write(n[:])
	_, _ = w.Write([]byte(s))
}

type CacheConfig struct {
	MaxEntries int
	MaxBytes   int64
}

type CacheStats struct {
	Hits       uint64
	Misses     uint64
	Evictions  uint64
	Unloads    uint64
	Entries    int
	Bytes      int64
	MaxEntries int
	MaxBytes   int64
	Closed     bool
}

type cacheEntry struct {
	digest string
	key    CacheKey
	handle ModuleHandle
	size   int64
	funcs  map[string]FunctionHandle
}

type ModuleCache struct {
	mu         sync.Mutex
	backend    DriverBackend
	maxEntries int
	maxBytes   int64
	curBytes   int64
	lru        *list.List
	entries    map[string]*list.Element
	stats      CacheStats
	closed     bool
}

func NewModuleCache(backend DriverBackend, cfg CacheConfig) *ModuleCache {
	maxEntries := cfg.MaxEntries
	if maxEntries <= 0 {
		maxEntries = DefaultCacheMaxEntries
	}
	maxBytes := cfg.MaxBytes
	if maxBytes <= 0 {
		maxBytes = DefaultCacheMaxBytes
	}
	return &ModuleCache{
		backend:    backend,
		maxEntries: maxEntries,
		maxBytes:   maxBytes,
		lru:        list.New(),
		entries:    make(map[string]*list.Element),
		stats: CacheStats{
			MaxEntries: maxEntries,
			MaxBytes:   maxBytes,
		},
	}
}

func (c *ModuleCache) Get(key CacheKey) (ModuleHandle, bool) {
	digest := key.Digest()
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return 0, false
	}
	el, ok := c.entries[digest]
	if !ok {
		c.stats.Misses++
		return 0, false
	}
	c.lru.MoveToFront(el)
	c.stats.Hits++
	return el.Value.(*cacheEntry).handle, true
}

func (c *ModuleCache) GetOrLoad(key CacheKey, image []byte) (ModuleHandle, bool, error) {
	if len(image) == 0 {
		return 0, false, fmt.Errorf("%w: empty image", ErrInvalidImage)
	}
	digest := key.Digest()
	size := int64(len(image))

	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return 0, false, ErrCacheClosed
	}
	if el, ok := c.entries[digest]; ok {
		c.lru.MoveToFront(el)
		c.stats.Hits++
		return el.Value.(*cacheEntry).handle, true, nil
	}
	c.stats.Misses++
	if size > c.maxBytes {
		return 0, false, fmt.Errorf("%w: size=%d max=%d", ErrCacheOversize, size, c.maxBytes)
	}
	if c.backend == nil {
		return 0, false, ErrNoCUDADriver
	}
	handle, err := c.backend.ModuleLoadData(image)
	if err != nil {
		return 0, false, err
	}
	if err := c.evictForLocked(size); err != nil {
		_ = c.backend.ModuleUnload(handle)
		return 0, false, err
	}
	entry := &cacheEntry{
		digest: digest,
		key:    key,
		handle: handle,
		size:   size,
		funcs:  make(map[string]FunctionHandle),
	}
	el := c.lru.PushFront(entry)
	c.entries[digest] = el
	c.curBytes += size
	c.stats.Entries = len(c.entries)
	c.stats.Bytes = c.curBytes
	return handle, false, nil
}

func (c *ModuleCache) GetFunction(key CacheKey, kernelName string) (FunctionHandle, error) {
	digest := key.Digest()
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return 0, ErrCacheClosed
	}
	el, ok := c.entries[digest]
	if !ok {
		return 0, &CUDAError{Op: "cuModuleGetFunction", Code: CUDAErrorNotFound}
	}
	c.lru.MoveToFront(el)
	entry := el.Value.(*cacheEntry)
	if fn, ok := entry.funcs[kernelName]; ok {
		return fn, nil
	}
	if c.backend == nil {
		return 0, ErrNoCUDADriver
	}
	fn, err := c.backend.ModuleGetFunction(entry.handle, kernelName)
	if err != nil {
		return 0, err
	}
	entry.funcs[kernelName] = fn
	return fn, nil
}

func (c *ModuleCache) evictForLocked(incomingBytes int64) error {
	var firstErr error
	for c.lru.Len() > 0 && (c.lru.Len() >= c.maxEntries || c.curBytes+incomingBytes > c.maxBytes) {
		back := c.lru.Back()
		if back == nil {
			break
		}
		if err := c.removeElementLocked(back, true); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

func (c *ModuleCache) removeElementLocked(el *list.Element, countEviction bool) error {
	entry := el.Value.(*cacheEntry)
	c.lru.Remove(el)
	delete(c.entries, entry.digest)
	c.curBytes -= entry.size
	if c.curBytes < 0 {
		c.curBytes = 0
	}
	if countEviction {
		c.stats.Evictions++
	}
	c.stats.Entries = len(c.entries)
	c.stats.Bytes = c.curBytes
	if c.backend != nil && entry.handle != 0 {
		c.stats.Unloads++
		return c.backend.ModuleUnload(entry.handle)
	}
	return nil
}

func (c *ModuleCache) Delete(key CacheKey) error {
	digest := key.Digest()
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return ErrCacheClosed
	}
	el, ok := c.entries[digest]
	if !ok {
		return nil
	}
	return c.removeElementLocked(el, false)
}

func (c *ModuleCache) Clear() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	var firstErr error
	for c.lru.Len() > 0 {
		back := c.lru.Back()
		if err := c.removeElementLocked(back, false); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

func (c *ModuleCache) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return nil
	}
	var firstErr error
	for c.lru.Len() > 0 {
		back := c.lru.Back()
		if err := c.removeElementLocked(back, false); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	c.closed = true
	c.stats.Closed = true
	return firstErr
}

func (c *ModuleCache) Stats() CacheStats {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.stats
}
