package tokenizer

import (
	"container/list"
	"hash/maphash"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
)

const (
	defaultSegmentCacheBytes   = 64 << 20
	defaultSegmentCacheEntries = 65536
	segmentCacheShards         = 32
)

type SegmentCache struct {
	initOnce   sync.Once
	tokenizer  atomic.Pointer[Tokenizer]
	seed       maphash.Seed
	shardMask  uint64
	maxBytes   int
	maxEntries int
	shards     [segmentCacheShards]segmentShard
}

type segmentShard struct {
	mu         sync.Mutex
	entries    map[uint64]*list.Element
	lru        list.List
	bytes      int
	maxBytes   int
	maxEntries int
	hits       int
	misses     int
	evictions  int
}

type segmentEntry struct {
	key  uint64
	text string
	ids  []int
}

type SegmentCacheStats struct {
	Hits, Misses, Evictions int
	Entries, PayloadBytes   int
}

func NewSegmentCache(maxBytes, maxEntries int) *SegmentCache {
	c := &SegmentCache{
		maxBytes:   maxBytes,
		maxEntries: maxEntries,
	}
	c.ensureInit()
	return c
}

func (c *SegmentCache) ensureInit() {
	c.initOnce.Do(func() {
		if c.maxBytes <= 0 {
			c.maxBytes = defaultSegmentCacheBytes
		}
		if c.maxEntries <= 0 {
			c.maxEntries = defaultSegmentCacheEntries
		}
		c.seed = maphash.MakeSeed()
		numShards := 1
		if c.maxEntries >= segmentCacheShards {
			numShards = segmentCacheShards
		}
		c.shardMask = uint64(numShards - 1)
		perBytes := c.maxBytes / numShards
		if perBytes <= 0 {
			perBytes = 1
		}
		perEntries := c.maxEntries / numShards
		if perEntries <= 0 {
			perEntries = 1
		}
		for i := 0; i < numShards; i++ {
			c.shards[i].maxBytes = perBytes
			c.shards[i].maxEntries = perEntries
		}
	})
}

func (c *SegmentCache) Stats() SegmentCacheStats {
	if c == nil {
		return SegmentCacheStats{}
	}
	c.ensureInit()
	var st SegmentCacheStats
	n := int(c.shardMask) + 1
	for i := 0; i < n; i++ {
		s := &c.shards[i]
		s.mu.Lock()
		st.Hits += s.hits
		st.Misses += s.misses
		st.Evictions += s.evictions
		st.Entries += len(s.entries)
		st.PayloadBytes += s.bytes
		s.mu.Unlock()
	}
	return st
}

func (c *SegmentCache) bind(t *Tokenizer) bool {
	cur := c.tokenizer.Load()
	if cur == t {
		return true
	}
	if cur != nil {
		return false
	}
	if c.tokenizer.CompareAndSwap(nil, t) {
		return true
	}
	return c.tokenizer.Load() == t
}

func (c *SegmentCache) get(t *Tokenizer, text string) ([]int, bool) {
	_, ids, ok := c.getEntry(t, text)
	return ids, ok
}

func (c *SegmentCache) getEntry(t *Tokenizer, text string) (string, []int, bool) {
	if c == nil {
		return "", nil, false
	}
	c.ensureInit()
	if !c.bind(t) {
		return "", nil, false
	}
	key := maphash.String(c.seed, text)
	s := &c.shards[key&c.shardMask]
	s.mu.Lock()
	if s.entries != nil {
		if el, ok := s.entries[key]; ok {
			if e := el.Value.(*segmentEntry); e.text == text {
				s.lru.MoveToFront(el)
				s.hits++
				s.mu.Unlock()
				return e.text, e.ids, true
			}
		}
	}
	s.misses++
	s.mu.Unlock()
	return "", nil, false
}

func (c *SegmentCache) put(t *Tokenizer, text string, ids []int) {
	if c == nil {
		return
	}
	c.ensureInit()
	if !c.bind(t) {
		return
	}
	size := len(text) + len(ids)*(strconv.IntSize/8)
	key := maphash.String(c.seed, text)
	s := &c.shards[key&c.shardMask]
	s.mu.Lock()
	defer s.mu.Unlock()
	if size > s.maxBytes {
		return
	}
	if s.entries == nil {
		s.entries = make(map[uint64]*list.Element)
	}
	if el, ok := s.entries[key]; ok {
		e := el.Value.(*segmentEntry)
		if e.text == text {
			return
		}
		s.lru.Remove(el)
		s.bytes -= len(e.text) + len(e.ids)*(strconv.IntSize/8)
		s.evictions++
	}
	s.entries[key] = s.lru.PushFront(&segmentEntry{key: key, text: strings.Clone(text), ids: append([]int(nil), ids...)})
	s.bytes += size
	for s.bytes > s.maxBytes || len(s.entries) > s.maxEntries {
		oldest := s.lru.Back()
		if oldest == nil {
			break
		}
		e := oldest.Value.(*segmentEntry)
		s.lru.Remove(oldest)
		delete(s.entries, e.key)
		s.bytes -= len(e.text) + len(e.ids)*(strconv.IntSize/8)
		s.evictions++
	}
}
