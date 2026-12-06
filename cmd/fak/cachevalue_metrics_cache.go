package main

import (
	"bytes"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"sort"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/ablate"
	"github.com/anthony-chaudhary/fak/internal/cachevalueledger"
	"github.com/anthony-chaudhary/fak/internal/cachevaluereport"
	"github.com/anthony-chaudhary/fak/internal/gatewayusageledger"
	"github.com/anthony-chaudhary/fak/internal/jsonlledger"
)

const cachevaluePrefixBytes = 64

type cachevalueFileStat struct {
	path    string
	exists  bool
	size    int64
	modUnix int64
}

func statCachevalueFile(path string) (cachevalueFileStat, error) {
	st := cachevalueFileStat{path: path}
	if path == "" {
		return st, nil
	}
	info, err := os.Stat(path)
	if err != nil {
		if os.IsNotExist(err) {
			return st, nil
		}
		return st, err
	}
	st.exists = true
	st.size = info.Size()
	st.modUnix = info.ModTime().UnixNano()
	return st, nil
}

type cachevalueSourceStats struct {
	FullReads  int
	DeltaReads int
	CacheHits  int
	BytesRead  int64
}

type cachevalueMetricsCacheStats struct {
	Track1   cachevalueSourceStats
	Track2   cachevalueSourceStats
	Usage    cachevalueSourceStats
	Ablation cachevalueSourceStats
}

func (s cachevalueMetricsCacheStats) totalBytesRead() int64 {
	return s.Track1.BytesRead + s.Track2.BytesRead + s.Usage.BytesRead + s.Ablation.BytesRead
}

type incrementalLedgerCache[T any] struct {
	path     string
	maxBytes int64
	parse    func(string) []T

	hasState bool
	exists   bool
	size     int64
	modUnix  int64
	offset   int64
	prefix   []byte
	rows     []T
	stats    cachevalueSourceStats
}

func newIncrementalLedgerCache[T any](maxBytes int64, parse func(string) []T) *incrementalLedgerCache[T] {
	if maxBytes <= 0 {
		maxBytes = jsonlledger.DefaultActiveBytes
	}
	return &incrementalLedgerCache[T]{
		maxBytes: maxBytes,
		parse:    parse,
	}
}

func (c *incrementalLedgerCache[T]) reset() {
	c.exists = false
	c.size = 0
	c.modUnix = 0
	c.offset = 0
	c.prefix = nil
	c.rows = nil
}

func (c *incrementalLedgerCache[T]) load(path string) []T {
	if path != c.path {
		c.reset()
		c.hasState = false
		c.path = path
	}
	if path == "" {
		return nil
	}
	st, err := statCachevalueFile(path)
	if err != nil {
		c.reset()
		c.hasState = false
		return nil
	}
	if !st.exists {
		if c.hasState && !c.exists {
			c.stats.CacheHits++
			return nil
		}
		c.reset()
		c.hasState = true
		c.exists = false
		return nil
	}
	if c.hasState && c.exists && st.size == c.size && st.modUnix == c.modUnix {
		c.stats.CacheHits++
		return c.rows
	}
	if c.hasState && c.exists && c.offset > 0 && st.size >= c.offset && st.size <= c.maxBytes {
		if c.loadDelta(st) {
			return c.rows
		}
	}
	c.loadFull()
	return c.rows
}

func (c *incrementalLedgerCache[T]) loadDelta(st cachevalueFileStat) bool {
	f, err := os.Open(c.path)
	if err != nil {
		return false
	}
	defer f.Close()

	if len(c.prefix) > 0 {
		head := make([]byte, len(c.prefix))
		n, err := io.ReadFull(f, head)
		c.stats.BytesRead += int64(n)
		if err != nil || n != len(c.prefix) || !bytes.Equal(head, c.prefix) {
			return false
		}
	}

	if st.size == c.offset {
		c.size = st.size
		c.modUnix = st.modUnix
		c.stats.CacheHits++
		return true
	}

	if _, err := f.Seek(c.offset, io.SeekStart); err != nil {
		return false
	}
	delta, err := io.ReadAll(f)
	if err != nil {
		return false
	}
	c.stats.BytesRead += int64(len(delta))
	if len(delta) == 0 {
		c.size = st.size
		c.modUnix = st.modUnix
		return true
	}
	if delta[len(delta)-1] != '\n' {
		return false
	}
	deltaRows := c.parse(string(delta))
	if len(deltaRows) > 0 {
		next := make([]T, len(c.rows)+len(deltaRows))
		copy(next, c.rows)
		copy(next[len(c.rows):], deltaRows)
		c.rows = next
	}
	c.offset += int64(len(delta))
	c.size = st.size
	c.modUnix = st.modUnix
	c.stats.DeltaReads++
	return true
}

func (c *incrementalLedgerCache[T]) loadFull() {
	f, err := os.Open(c.path)
	if err != nil {
		c.reset()
		c.hasState = false
		return
	}
	defer f.Close()

	info, err := f.Stat()
	if err != nil {
		c.reset()
		c.hasState = false
		return
	}
	size := info.Size()
	start := size - c.maxBytes
	if start < 0 {
		start = 0
	}
	if _, err := f.Seek(start, io.SeekStart); err != nil {
		c.reset()
		c.hasState = false
		return
	}
	b, err := io.ReadAll(io.LimitReader(f, c.maxBytes))
	if err != nil {
		c.reset()
		c.hasState = false
		return
	}
	c.stats.BytesRead += int64(len(b))
	c.stats.FullReads++

	raw := b
	if start > 0 {
		var previous [1]byte
		if _, err := f.ReadAt(previous[:], start-1); err != nil {
			c.reset()
			c.hasState = false
			return
		}
		c.stats.BytesRead++
		if previous[0] != '\n' {
			if i := bytes.IndexByte(raw, '\n'); i >= 0 {
				raw = raw[i+1:]
			} else {
				raw = nil
			}
		}
	}

	rows := c.parse(string(raw))
	c.reset()
	c.hasState = true
	c.exists = true
	c.size = size
	c.modUnix = info.ModTime().UnixNano()
	c.rows = rows

	if start == 0 && len(b) > 0 && b[len(b)-1] == '\n' {
		c.offset = int64(len(b))
		plen := min(cachevaluePrefixBytes, len(b))
		c.prefix = append([]byte(nil), b[:plen]...)
	}
}

type cachedAblationEntry struct {
	stat   cachevalueFileStat
	report ablate.Report
	valid  bool
}

type cachevalueMetricsCache struct {
	mu            sync.Mutex
	track1        *incrementalLedgerCache[cachevalueledger.Row]
	track2        *incrementalLedgerCache[cachevaluereport.SavingsRow]
	usage         *incrementalLedgerCache[gatewayusageledger.Row]
	ablation      map[string]cachedAblationEntry
	ablationStats cachevalueSourceStats
}

func newCachevalueMetricsCache() *cachevalueMetricsCache {
	return &cachevalueMetricsCache{
		track1:   newIncrementalLedgerCache(jsonlledger.DefaultActiveBytes, cachevalueledger.ParseLedger),
		track2:   newIncrementalLedgerCache(jsonlledger.DefaultActiveBytes, cachevaluereport.ParseSavingsLedger),
		usage:    newIncrementalLedgerCache(jsonlledger.DefaultActiveBytes, gatewayusageledger.ParseLedger),
		ablation: map[string]cachedAblationEntry{},
	}
}

func (c *cachevalueMetricsCache) track1Rows(path string) []cachevalueledger.Row {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.track1.load(path)
}

func (c *cachevalueMetricsCache) track2Rows(path string) []cachevaluereport.SavingsRow {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.track2.load(path)
}

func (c *cachevalueMetricsCache) usageRows(path string) []gatewayusageledger.Row {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.usage.load(path)
}

func (c *cachevalueMetricsCache) ablationReports(s cachevalueMetricsSources) []ablate.Report {
	var paths []string
	if s.ablationDir != "" {
		globbed, _ := filepath.Glob(filepath.Join(s.ablationDir, "*.json"))
		sort.Strings(globbed)
		paths = append(paths, globbed...)
	}
	paths = append(paths, s.ablationFiles...)

	c.mu.Lock()
	defer c.mu.Unlock()

	seen := make(map[string]bool, len(paths))
	var out []ablate.Report
	for _, p := range paths {
		if seen[p] {
			continue
		}
		seen[p] = true
		st, statErr := statCachevalueFile(p)
		if statErr == nil && st.exists {
			if entry, ok := c.ablation[p]; ok && entry.stat == st {
				c.ablationStats.CacheHits++
				if entry.valid {
					out = append(out, entry.report)
				}
				continue
			}
		}
		raw, err := os.ReadFile(p)
		if err != nil {
			delete(c.ablation, p)
			s.note("read ablate report %s: %v", p, err)
			continue
		}
		c.ablationStats.FullReads++
		c.ablationStats.BytesRead += int64(len(raw))
		var rep ablate.Report
		if err := json.Unmarshal(raw, &rep); err != nil {
			if statErr == nil && st.exists {
				c.ablation[p] = cachedAblationEntry{stat: st, valid: false}
			}
			s.note("parse ablate report %s: %v", p, err)
			continue
		}
		if err := rep.Validate(); err != nil {
			if statErr == nil && st.exists {
				c.ablation[p] = cachedAblationEntry{stat: st, valid: false}
			}
			s.note("skip invalid ablate report %s: %v", p, err)
			continue
		}
		if statErr == nil && st.exists {
			c.ablation[p] = cachedAblationEntry{stat: st, report: rep, valid: true}
		}
		out = append(out, rep)
	}
	for p := range c.ablation {
		if !seen[p] {
			delete(c.ablation, p)
		}
	}
	return out
}

func (c *cachevalueMetricsCache) stats() cachevalueMetricsCacheStats {
	c.mu.Lock()
	defer c.mu.Unlock()
	return cachevalueMetricsCacheStats{
		Track1:   c.track1.stats,
		Track2:   c.track2.stats,
		Usage:    c.usage.stats,
		Ablation: c.ablationStats,
	}
}
