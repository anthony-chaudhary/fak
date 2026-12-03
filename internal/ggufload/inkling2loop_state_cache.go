package ggufload

import (
	"fmt"
	"slices"
	"sync"
)

// inkling2ReplyStatePage holds a captured multi-turn resident state snapshot
// for a committed token prefix: KV cache pages, short-conv ring histories,
// committed position, and the predicted next token.
type inkling2ReplyStatePage struct {
	Tokens    []int
	Pos       int
	NextToken int
	KVPages   [][]float32
	ConvHist  [][]float32
	ByteSize  int64
	LastUsed  int64
}

// inkling2ReplyStateCache stores bounded LRU-evicted reply state pages keyed by
// exact token prefix for multi-turn reuse in inkling2Resident.
type inkling2ReplyStateCache struct {
	mu        sync.Mutex
	maxPages  int
	maxBytes  int64
	usedBytes int64
	seq       int64
	pages     []*inkling2ReplyStatePage
}

// newInkling2ReplyStateCache creates a reply state page cache bounded by
// maxPages and maxBytes (<= 0 disables the respective bound).
func newInkling2ReplyStateCache(maxPages int, maxBytes int64) *inkling2ReplyStateCache {
	return &inkling2ReplyStateCache{
		maxPages: maxPages,
		maxBytes: maxBytes,
	}
}

func cloneFloatSlices(src [][]float32) ([][]float32, int64) {
	if len(src) == 0 {
		return nil, 0
	}
	dst := make([][]float32, len(src))
	var bytes int64
	for i, s := range src {
		if len(s) > 0 {
			c := make([]float32, len(s))
			copy(c, s)
			dst[i] = c
			bytes += int64(len(s)) * 4
		}
	}
	return dst, bytes
}

// Capture stores a deep copy of kvPages and convHist for tokens, replacing any
// existing entry with the identical token prefix and evicting LRU pages when
// capacity bounds are exceeded.
func (c *inkling2ReplyStateCache) Capture(tokens []int, nextToken int, kvPages, convHist [][]float32) error {
	if c == nil {
		return nil
	}
	if len(tokens) == 0 {
		return fmt.Errorf("inkling2 state cache: empty token prefix")
	}
	kvCopy, kvBytes := cloneFloatSlices(kvPages)
	convCopy, convBytes := cloneFloatSlices(convHist)
	totalBytes := kvBytes + convBytes + int64(len(tokens)*8)
	if c.maxBytes > 0 && totalBytes > c.maxBytes {
		return fmt.Errorf("inkling2 state cache: page size %d exceeds maxBytes %d", totalBytes, c.maxBytes)
	}

	c.mu.Lock()
	defer c.mu.Unlock()
	c.seq++
	page := &inkling2ReplyStatePage{
		Tokens:    append([]int(nil), tokens...),
		Pos:       len(tokens),
		NextToken: nextToken,
		KVPages:   kvCopy,
		ConvHist:  convCopy,
		ByteSize:  totalBytes,
		LastUsed:  c.seq,
	}

	for i, existing := range c.pages {
		if slices.Equal(existing.Tokens, tokens) {
			c.usedBytes -= existing.ByteSize
			c.pages[i] = page
			c.usedBytes += page.ByteSize
			c.evictLocked()
			return nil
		}
	}

	c.pages = append(c.pages, page)
	c.usedBytes += page.ByteSize
	c.evictLocked()
	return nil
}

func (c *inkling2ReplyStateCache) evictLocked() {
	for (c.maxPages > 0 && len(c.pages) > c.maxPages) || (c.maxBytes > 0 && c.usedBytes > c.maxBytes) {
		if len(c.pages) == 0 {
			break
		}
		lruIdx := 0
		for i := 1; i < len(c.pages); i++ {
			if c.pages[i].LastUsed < c.pages[lruIdx].LastUsed {
				lruIdx = i
			}
		}
		c.usedBytes -= c.pages[lruIdx].ByteSize
		c.pages = append(c.pages[:lruIdx], c.pages[lruIdx+1:]...)
	}
}

// MatchLongestPrefix returns the longest cached state page matching a prefix of
// prompt and its matched token count, or (nil, 0) on a miss.
func (c *inkling2ReplyStateCache) MatchLongestPrefix(prompt []int) (*inkling2ReplyStatePage, int) {
	if c == nil || len(prompt) == 0 {
		return nil, 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	var best *inkling2ReplyStatePage
	bestLen := 0
	for _, p := range c.pages {
		n := len(p.Tokens)
		if n > len(prompt) || n <= bestLen {
			continue
		}
		if slices.Equal(p.Tokens, prompt[:n]) {
			best = p
			bestLen = n
		}
	}
	if best != nil {
		c.seq++
		best.LastUsed = c.seq
	}
	return best, bestLen
}

// Len returns the number of cached state pages.
func (c *inkling2ReplyStateCache) Len() int {
	if c == nil {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.pages)
}

// CaptureFromResident reads KV slots (kc/vc) and conv history slots from s
// into the state cache under the given committed token prefix.
func (c *inkling2ReplyStateCache) CaptureFromResident(s *inkling2Resident, tokens []int, nextToken int, kvFloats []int, convFloats int) error {
	if s == nil || s.dev == nil {
		return fmt.Errorf("inkling2 state cache: resident device unavailable")
	}
	kvPages := make([][]float32, 0, len(s.kc)+len(s.vc))
	for i, ref := range s.kc {
		n := 0
		if i < len(kvFloats) {
			n = kvFloats[i]
		}
		if n <= 0 {
			kvPages = append(kvPages, nil)
			continue
		}
		buf, err := s.dev.Ink2Read(ref, n)
		if err != nil {
			return err
		}
		kvPages = append(kvPages, buf)
	}
	for i, ref := range s.vc {
		n := 0
		if i < len(kvFloats) {
			n = kvFloats[i]
		}
		if n <= 0 {
			kvPages = append(kvPages, nil)
			continue
		}
		buf, err := s.dev.Ink2Read(ref, n)
		if err != nil {
			return err
		}
		kvPages = append(kvPages, buf)
	}
	convHist := make([][]float32, len(s.hist))
	for i, ref := range s.hist {
		if convFloats <= 0 {
			continue
		}
		buf, err := s.dev.Ink2Read(ref, convFloats)
		if err != nil {
			return err
		}
		convHist[i] = buf
	}
	return c.Capture(tokens, nextToken, kvPages, convHist)
}

// RestoreToResident writes a cached state page back to s's device buffers and
// restores s.pos to page.Pos.
func (c *inkling2ReplyStateCache) RestoreToResident(s *inkling2Resident, page *inkling2ReplyStatePage) error {
	if s == nil || s.dev == nil || page == nil {
		return fmt.Errorf("inkling2 state cache: invalid resident or page")
	}
	nKC := len(s.kc)
	for i, ref := range s.kc {
		if i < len(page.KVPages) && len(page.KVPages[i]) > 0 {
			if err := s.dev.Ink2Write(ref, page.KVPages[i]); err != nil {
				return err
			}
		}
	}
	for i, ref := range s.vc {
		idx := nKC + i
		if idx < len(page.KVPages) && len(page.KVPages[idx]) > 0 {
			if err := s.dev.Ink2Write(ref, page.KVPages[idx]); err != nil {
				return err
			}
		}
	}
	for i, ref := range s.hist {
		if i < len(page.ConvHist) && len(page.ConvHist[i]) > 0 {
			if err := s.dev.Ink2Write(ref, page.ConvHist[i]); err != nil {
				return err
			}
		}
	}
	s.pos = page.Pos
	return nil
}
