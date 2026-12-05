package model

import (
	"fmt"
	"sync"
)

// V41ExpertCacheOptions configures a bounded, in-memory expert block cache.
type V41ExpertCacheOptions struct {
	BudgetBytes int64 // max resident payload bytes; <=0 means unlimited (still tracked)
	MaxEntries  int   // max entries; <=0 means unbounded entry count
}

type V41ExpertCache struct {
	budgetBytes int64
	maxEntries  int

	clockRowBytes int
	clockHand     int

	clock    uint64
	order    []v41ExpertKey
	entries  map[v41ExpertKey][]byte
	cached   map[v41ExpertKey]uint64
	resident int64
	stats    V41ExpertCacheStats
}

type v41ExpertKey struct {
	layer  int
	expert int
}

// V41ExpertCacheStats is a deterministic snapshot of cache traffic.
type V41ExpertCacheStats struct {
	Hits            int64 `json:"hits"`
	Misses          int64 `json:"misses"`
	Evictions       int64 `json:"evictions"`
	ResidentBytes   int64 `json:"resident_bytes"`
	ResidentEntries int   `json:"resident_entries"`
	BytesRead       int64 `json:"bytes_read"`
}

// NewV41ExpertCache returns an empty bounded expert cache.
func NewV41ExpertCache(opts V41ExpertCacheOptions) *V41ExpertCache {
	return &V41ExpertCache{
		budgetBytes: opts.BudgetBytes,
		maxEntries:  opts.MaxEntries,
		entries:     make(map[v41ExpertKey][]byte),
		cached:      make(map[v41ExpertKey]uint64),
	}
}

// Get returns the cached payload for (layer, expert) and whether it was resident.
func (c *V41ExpertCache) Get(layer, expert int) ([]byte, bool) {
	key := v41ExpertKey{layer: layer, expert: expert}
	payload, ok := c.entries[key]
	if !ok {
		c.stats.Misses++
		return nil, false
	}
	c.stats.Hits++
	if c.clockRowBytes > 0 {
		c.cached[key] = 1
	} else {
		c.clock++
		c.cached[key] = c.clock
	}
	return payload, true
}

func (c *V41ExpertCache) Put(layer, expert int, payload []byte) error {
	key := v41ExpertKey{layer: layer, expert: expert}
	if c.budgetBytes > 0 && int64(len(payload)) > c.budgetBytes {
		return fmt.Errorf("model: V41 expert payload %d bytes exceeds cache budget %d", len(payload), c.budgetBytes)
	}
	if c.maxEntries > 0 && c.maxEntries < 1 {
		return fmt.Errorf("model: V41 expert cache max entries %d cannot hold one payload", c.maxEntries)
	}

	if c.clockRowBytes > 0 {
		return c.putClockRow(key, payload)
	}

	if old, ok := c.entries[key]; ok {
		c.resident -= int64(len(old))
		c.removeFromOrder(key)
	}

	for c.overBudget(int64(len(payload)), 1) {
		if !c.evictOne() {
			break
		}
	}

	stored := make([]byte, len(payload))
	copy(stored, payload)
	c.entries[key] = stored
	c.clock++
	c.cached[key] = c.clock
	c.order = append(c.order, key)
	c.resident += int64(len(stored))
	c.stats.BytesRead += int64(len(stored))
	return nil
}

func (c *V41ExpertCache) putClockRow(key v41ExpertKey, payload []byte) error {
	if len(payload) != c.clockRowBytes || c.maxEntries <= 0 {
		return fmt.Errorf("model: V41 Engram CLOCK requires %d-byte rows and positive capacity", c.clockRowBytes)
	}
	if _, ok := c.entries[key]; ok {
		stored := append([]byte(nil), payload...)
		c.entries[key] = stored
		c.stats.BytesRead += int64(len(stored))
		return nil
	}
	if len(c.order) < c.maxEntries {
		c.order = append(c.order, key)
	} else {
		victim := c.clockHand
		for scanned := 0; scanned < len(c.order); scanned++ {
			old := c.order[victim]
			if c.cached[old] == 0 {
				break
			}
			c.cached[old] = 0
			victim = (victim + 1) % len(c.order)
		}
		old := c.order[victim]
		c.resident -= int64(len(c.entries[old]))
		delete(c.entries, old)
		delete(c.cached, old)
		c.order[victim] = key
		c.clockHand = (victim + 1) % len(c.order)
		c.stats.Evictions++
	}
	stored := append([]byte(nil), payload...)
	c.entries[key] = stored
	c.cached[key] = 0
	c.resident += int64(len(stored))
	c.stats.BytesRead += int64(len(stored))
	return nil
}

// Stats returns a deterministic snapshot of cache traffic.
func (c *V41ExpertCache) Stats() V41ExpertCacheStats {
	out := c.stats
	out.ResidentBytes = c.resident
	out.ResidentEntries = len(c.entries)
	return out
}

func (c *V41ExpertCache) overBudget(addBytes int64, addEntries int) bool {
	if c.budgetBytes > 0 && c.resident+addBytes > c.budgetBytes {
		return true
	}
	if c.maxEntries > 0 && len(c.entries)+addEntries > c.maxEntries {
		return true
	}
	return false
}

func (c *V41ExpertCache) evictOne() bool {
	if len(c.order) == 0 {
		return false
	}
	victimIdx := 0
	victimClock := c.cached[c.order[0]]
	for i := 1; i < len(c.order); i++ {
		key := c.order[i]
		if c.cached[key] < victimClock {
			victimIdx = i
			victimClock = c.cached[key]
		}
	}
	key := c.order[victimIdx]
	c.resident -= int64(len(c.entries[key]))
	delete(c.entries, key)
	delete(c.cached, key)
	c.order = append(c.order[:victimIdx], c.order[victimIdx+1:]...)
	c.stats.Evictions++
	return true
}

func (c *V41ExpertCache) removeFromOrder(key v41ExpertKey) {
	for i := range c.order {
		if c.order[i] == key {
			c.order = append(c.order[:i], c.order[i+1:]...)
			return
		}
	}
}

type V41EngramRowSource interface {
	// RowBytes returns the byte width of one row (constant per table).
	RowBytes() int
	ReadRows(start, count int, dst []byte) (int, error)
}

type V41EngramCachePolicy string

const (
	V41EngramCacheLRU   V41EngramCachePolicy = "lru"
	V41EngramCacheCLOCK V41EngramCachePolicy = "clock"
)

func (p V41EngramCachePolicy) validate() error {
	switch p {
	case "", V41EngramCacheLRU, V41EngramCacheCLOCK:
		return nil
	default:
		return fmt.Errorf("model: unsupported V41 Engram cache policy %q", p)
	}
}

const v41EngramMaxReadWorkers = 4

func v41EngramValidateReadWorkers(workers int) error {
	if workers < 0 || workers > v41EngramMaxReadWorkers {
		return fmt.Errorf("model: V41 Engram read workers %d outside [0,%d]", workers, v41EngramMaxReadWorkers)
	}
	return nil
}

// V41EngramRowCacheOptions configures the bounded Engram row cache + prefetch.
type V41EngramRowCacheOptions struct {
	TableRows      int                  // total rows in the table
	RowBytes       int                  // bytes per row
	BudgetBytes    int64                // resident cache budget
	PrefetchRows   int                  // rows to prefetch ahead on a miss; <=0 disables prefetch
	PrefetchWindow int                  // max readahead window in rows (clamped >= PrefetchRows)
	CachePolicy    V41EngramCachePolicy // empty/LRU by default; CLOCK is explicit opt-in
	ReadWorkers    int
}

type V41EngramRowCache struct {
	mu    sync.Mutex
	src   V41EngramRowSource
	opts  V41EngramRowCacheOptions
	inner *V41ExpertCache
	stats V41EngramRowStats
}

// V41EngramRowStats reports hit/miss, prefetch and streaming telemetry.
type V41EngramRowStats struct {
	Hits              int64   `json:"hits"`
	Misses            int64   `json:"misses"`
	Prefetches        int64   `json:"prefetches"`
	RowsServed        int64   `json:"rows_served"`
	BytesRead         int64   `json:"bytes_read"`
	BytesServed       int64   `json:"bytes_served"`
	UsefulBytes       int64   `json:"useful_bytes"`
	PageAmplification float64 `json:"page_amplification"`
}

// NewV41EngramRowCache validates geometry and budget and returns a bounded row cache.
func NewV41EngramRowCache(src V41EngramRowSource, opts V41EngramRowCacheOptions) (*V41EngramRowCache, error) {
	if src == nil {
		return nil, fmt.Errorf("model: V41 Engram row cache requires a source")
	}
	if opts.TableRows <= 0 {
		return nil, fmt.Errorf("model: V41 Engram table rows %d must be positive", opts.TableRows)
	}
	if opts.RowBytes <= 0 {
		return nil, fmt.Errorf("model: V41 Engram row bytes %d must be positive", opts.RowBytes)
	}
	if opts.BudgetBytes < int64(opts.RowBytes) {
		return nil, fmt.Errorf("model: V41 Engram budget %d smaller than one row %d", opts.BudgetBytes, opts.RowBytes)
	}
	if src.RowBytes() != opts.RowBytes {
		return nil, fmt.Errorf("model: V41 Engram row bytes %d does not match source row bytes %d", opts.RowBytes, src.RowBytes())
	}
	if err := opts.CachePolicy.validate(); err != nil {
		return nil, err
	}
	if err := v41EngramValidateReadWorkers(opts.ReadWorkers); err != nil {
		return nil, err
	}
	if opts.PrefetchWindow < opts.PrefetchRows {
		opts.PrefetchWindow = opts.PrefetchRows
	}
	c := &V41EngramRowCache{src: src, opts: opts}
	c.inner = NewV41ExpertCache(V41ExpertCacheOptions{BudgetBytes: opts.BudgetBytes})
	if opts.CachePolicy == V41EngramCacheCLOCK {
		// Cap before converting to int; no eager allocation of this capacity.
		rows := min(int64(opts.TableRows), opts.BudgetBytes/int64(opts.RowBytes))
		c.inner.maxEntries = int(rows)
		c.inner.clockRowBytes = opts.RowBytes
	}
	return c, nil
}

func (c *V41EngramRowCache) Row(idx int) ([]byte, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.rowLocked(idx)
}

func (c *V41EngramRowCache) rowLocked(idx int) ([]byte, error) {
	if idx < 0 || idx >= c.opts.TableRows {
		return nil, fmt.Errorf("model: V41 Engram row %d out of range [0,%d)", idx, c.opts.TableRows)
	}
	if payload, ok := c.inner.Get(0, idx); ok {
		c.stats.Hits++
		c.stats.RowsServed++
		c.stats.BytesServed += int64(len(payload))
		c.stats.UsefulBytes += int64(len(payload))
		return payload, nil
	}

	c.stats.Misses++
	row, n, err := c.read(idx, 1)
	if err != nil {
		return nil, err
	}
	c.stats.BytesRead += int64(n)
	c.stats.RowsServed++
	c.stats.BytesServed += int64(n)
	c.stats.UsefulBytes += int64(n)

	_ = c.inner.Put(0, idx, row)

	if c.opts.PrefetchRows > 0 {
		c.prefetch(idx)
	}
	return row, nil
}

func (c *V41EngramRowCache) warmRow(idx int) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	payload, err := c.rowLocked(idx)
	if err != nil {
		return err
	}
	return c.inner.Put(0, idx, payload)
}

func (c *V41EngramRowCache) invalidateRows() {
	c.mu.Lock()
	defer c.mu.Unlock()
	clear(c.inner.entries)
	clear(c.inner.cached)
	c.inner.order = nil
	c.inner.resident = 0
	c.inner.clockHand = 0
}

func (c *V41EngramRowCache) Stats() V41EngramRowStats {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := c.stats
	if out.UsefulBytes > 0 {
		out.PageAmplification = float64(out.BytesRead) / float64(out.UsefulBytes)
	}
	return out
}

func (c *V41EngramRowCache) read(start, count int) ([]byte, int, error) {
	buf := make([]byte, count*c.opts.RowBytes)
	n, err := c.src.ReadRows(start, count, buf)
	if err != nil {
		return nil, n, fmt.Errorf("model: V41 Engram row read: %w", err)
	}
	return buf[:n], n, nil
}

func (c *V41EngramRowCache) prefetch(idx int) {
	start := idx + 1
	remaining := c.opts.TableRows - start
	if remaining <= 0 {
		return
	}
	count := c.opts.PrefetchRows
	if count > remaining {
		count = remaining
	}
	buf := make([]byte, count*c.opts.RowBytes)
	n, err := c.src.ReadRows(start, count, buf)
	if err != nil {
		return
	}
	c.stats.BytesRead += int64(n)
	c.stats.Prefetches += int64(count)
	for r := 0; r < count; r++ {
		lo := r * c.opts.RowBytes
		hi := lo + c.opts.RowBytes
		if hi > n {
			break
		}
		_ = c.inner.Put(0, start+r, buf[lo:hi])
	}
}

func V41EngramGeometryFromConfig(c Config, engLayerIndex int) (rowBytes, totalRows int, err error) {
	m := c.DeepSeekV41
	if m == nil {
		return 0, 0, fmt.Errorf("model: Engram geometry requires DeepSeekV41 metadata")
	}
	if engLayerIndex < 0 || engLayerIndex >= len(m.EngramNumEmbeddings) || engLayerIndex >= len(m.EngramLayerIDs) {
		return 0, 0, fmt.Errorf("model: Engram layer index %d out of range", engLayerIndex)
	}
	if m.EngramHeadDim <= 0 {
		return 0, 0, fmt.Errorf("model: Engram head dim %d must be positive", m.EngramHeadDim)
	}
	if m.EngramNumEmbeddings[engLayerIndex] <= 0 {
		return 0, 0, fmt.Errorf("model: Engram rows %d must be positive", m.EngramNumEmbeddings[engLayerIndex])
	}
	return m.EngramHeadDim, m.EngramNumEmbeddings[engLayerIndex], nil
}
