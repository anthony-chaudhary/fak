package model

import (
	"fmt"
	"os"
	"sync"
)

type PageCacheMode uint8

const (
	PageCacheOff PageCacheMode = iota
	PageCacheMapped
)

// String names the mode for a report or a diagnostic.
func (m PageCacheMode) String() string {
	switch m {
	case PageCacheMapped:
		return "mapped"
	default:
		return "off"
	}
}

type PageAdvice uint8

const (
	// PageAdviceNormal is the neutral, no-preference hint (maps to MADV_NORMAL).
	PageAdviceNormal PageAdvice = iota
	PageAdviceRandom
	PageAdviceSequential
)

// String formats the hint as a stable lowercase token mirroring ggufload.MmapAdvice.String.
func (a PageAdvice) String() string {
	switch a {
	case PageAdviceRandom:
		return "random"
	case PageAdviceSequential:
		return "sequential"
	default:
		return "normal"
	}
}

func pageAlignDown(off int64, page int) int64 {
	if page <= 0 {
		return off
	}
	rem := off % int64(page)
	if rem < 0 {
		rem += int64(page)
	}
	return off - rem
}

func pageAlignUp(off int64, page int) int64 {
	if page <= 0 {
		return off
	}
	down := pageAlignDown(off, page)
	if down == off {
		return off
	}
	return down + int64(page)
}

func cachedPageSize() int {
	if ps := os.Getpagesize(); ps > 0 {
		return ps
	}
	return 4096
}

type expertPageCacheStats struct {
	Enabled          bool  `json:"enabled"`
	ExpertsRead      int   `json:"experts_read"`
	BytesFromDevice  int64 `json:"bytes_from_device"`
	BytesFromMapping int64 `json:"bytes_from_mapping"`
	WarmHits         int   `json:"warm_hits"`
	FillPins         int   `json:"fill_pins"`
	AdvantageBytes   int64 `json:"advantage_bytes"`
}

type ExpertPageCacheStats = expertPageCacheStats

type expertPageCacheState struct {
	mu       sync.Mutex
	data     []byte
	mode     PageCacheMode
	resident map[int64]struct{}
	stats    expertPageCacheStats
}

func (s *ggufExpertSource) state() *expertPageCacheState { return s.page }

func (s *ggufExpertSource) enablePageCache(data []byte) bool {
	if s == nil || len(data) == 0 || s.size != int64(len(data)) {
		return false
	}
	if s.page == nil {
		s.page = &expertPageCacheState{resident: map[int64]struct{}{}}
	}
	st := s.page
	st.mu.Lock()
	defer st.mu.Unlock()
	st.data = data
	st.mode = PageCacheMapped
	st.stats.Enabled = true
	if st.resident == nil {
		st.resident = map[int64]struct{}{}
	}
	return true
}

func (s *ggufExpertSource) readExpertPageCache(name string, e int) ([]byte, bool, error) {
	raw, warm, _, err := s.readExpertPageCacheOwned(name, e)
	return raw, warm, err
}

func (s *ggufExpertSource) readExpertPageCacheOwned(name string, e int) ([]byte, bool, int64, error) {
	entry, ok := s.tensors[name]
	if !ok {
		return nil, false, 0, fmt.Errorf("%w: %s", ErrGGUFExpertNotFound, name)
	}
	if e < 0 || e >= entry.desc.Experts {
		return nil, false, 0, fmt.Errorf("%w: expert %d of %s outside [0,%d)", ErrGGUFExpertOutOfRange, e, name, entry.desc.Experts)
	}
	maxInt := int64(^uint(0) >> 1)
	if entry.stride > maxInt {
		return nil, false, 0, fmt.Errorf("%w: %s expert stride %d exceeds addressable buffer size", ErrGGUFExpertMetadata, name, entry.stride)
	}
	st := s.state()
	if st == nil {
		buf, err := s.readExpert(name, e)
		return buf, false, int64(len(buf)), err
	}
	st.mu.Lock()
	mode, data := st.mode, st.data
	st.mu.Unlock()
	if mode != PageCacheMapped || data == nil {
		buf, err := s.readExpert(name, e)
		return buf, false, int64(len(buf)), err
	}
	stride := entry.stride
	start := entry.desc.Offset + int64(e)*stride
	if start < 0 || stride > int64(len(data)) || start > int64(len(data))-stride {
		return nil, false, 0, fmt.Errorf("%w: %s expert %d range [%d,%d) outside mapping [0,%d)",
			ErrGGUFExpertMetadata, name, e, start, start+stride, len(data))
	}

	page := cachedPageSize()
	alignedStart := pageAlignDown(start, page)
	alignedEnd := pageAlignUp(start+stride, page)
	if alignedStart < 0 {
		alignedStart = 0
	}
	if alignedEnd > int64(len(data)) {
		alignedEnd = int64(len(data))
	}
	firstPage := alignedStart / int64(page)
	lastPage := (alignedEnd - 1) / int64(page)

	st.mu.Lock()
	warm := true
	for p := firstPage; p <= lastPage; p++ {
		if _, ok := st.resident[p]; !ok {
			warm = false
			break
		}
	}
	if warm {
		st.stats.WarmHits++
		st.stats.BytesFromMapping += stride
		st.mu.Unlock()
		rel := start - alignedStart
		return data[alignedStart+rel : alignedStart+rel+stride : alignedStart+rel+stride], true, 0, nil
	}
	st.mu.Unlock()

	alignedLen := alignedEnd - alignedStart
	if alignedLen > maxInt {
		return nil, false, 0, fmt.Errorf("%w: %s aligned length %d exceeds addressable buffer size", ErrGGUFExpertMetadata, name, alignedLen)
	}
	buf := make([]byte, alignedLen)
	if _, err := s.r.ReadAt(buf, alignedStart); err != nil {
		return nil, false, 0, fmt.Errorf("model: gguf expert page-cache read %s[%d]: %w", name, e, err)
	}
	rel := start - alignedStart
	out := buf[rel : rel+stride : rel+stride]
	st.mu.Lock()
	for p := firstPage; p <= lastPage; p++ {
		st.resident[p] = struct{}{}
	}
	st.stats.ExpertsRead++
	st.stats.BytesFromDevice += alignedLen
	if alignedLen > stride {
		st.stats.AdvantageBytes += alignedLen - stride
	}
	st.stats.FillPins++
	st.mu.Unlock()
	return out, false, alignedLen, nil
}

func (s *ggufExpertSource) pageCacheSession() (ExpertPageCacheStats, bool) {
	if s == nil || s.page == nil {
		return ExpertPageCacheStats{}, false
	}
	st := s.page
	st.mu.Lock()
	defer st.mu.Unlock()
	return st.stats, st.mode == PageCacheMapped && st.data != nil
}

// PageCacheEnabled reports whether this source's page-cache read path is enabled.
func (s *ggufExpertSource) PageCacheEnabled() bool {
	if s == nil {
		return false
	}
	_, on := s.pageCacheSession()
	return on
}
