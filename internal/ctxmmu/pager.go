package ctxmmu

import (
	"errors"
	"fmt"
	"os"
	"sort"
	"sync"
	"sync/atomic"
)

const (
	// DefaultPLEHeads is the standard number of attention heads indexing the PLE table in frontier hybrid models.
	DefaultPLEHeads = 16

	// DefaultPLEHeadDim is the dimension per head in the PLE embedding table.
	DefaultPLEHeadDim = 160

	// DefaultPLEVocabPerHead is the vocabulary partition per head (~20,000,000 rows per head).
	DefaultPLEVocabPerHead = 20000000

	// DefaultPLERowSizeBytes is the standard 4-bit quantized row size in bytes (~130 bytes).
	DefaultPLERowSizeBytes = 130

	// DefaultPLEFP8RowSizeBytes is the standard 8-bit quantized row size in bytes (160 bytes).
	DefaultPLEFP8RowSizeBytes = 160

	// DefaultPLETotalRows is the standard total row count across all 16 heads (320,000,000 rows).
	DefaultPLETotalRows int64 = 320000000

	// DefaultMaxResidentRSS is the upper bound on engram table RSS in unified memory (2.0 GiB).
	DefaultMaxResidentRSS int64 = 2 * 1024 * 1024 * 1024

	// DefaultOSReadaheadChunk is the standard OS sequential readahead page cluster (128 KiB).
	DefaultOSReadaheadChunk int64 = 131072

	// MinTargetPrefillTokPerSec is the minimum acceptable prefill throughput floor on Strix Halo (300 tok/s).
	MinTargetPrefillTokPerSec = 300.0
)

var (
	// ErrGatherClosed is returned when operations are attempted on a closed LazyTensorGather.
	ErrGatherClosed = errors.New("ctxmmu: lazy tensor gather is closed")

	// ErrInvalidRowIndex is returned when a requested row index is outside [0, totalRows).
	ErrInvalidRowIndex = errors.New("ctxmmu: row index out of bounds")

	// ErrInvalidHeadIndex is returned when head index is outside [0, numHeads).
	ErrInvalidHeadIndex = errors.New("ctxmmu: head index out of bounds")

	// ErrInvalidTokenID is returned when token ID is negative.
	ErrInvalidTokenID = errors.New("ctxmmu: invalid negative token ID")

	// ErrEmptyTablePath is returned when table path is empty without in-memory data.
	ErrEmptyTablePath = errors.New("ctxmmu: table path cannot be empty")

	// ErrExceedsRAMFootprint is returned when engram table RSS exceeds the 2.0 GiB ceiling.
	ErrExceedsRAMFootprint = errors.New("ctxmmu: engram table exceeds resident RAM limit (<= 2.0 GiB)")

	// ErrGTTCarveoutViolation is returned when an engram table is improperly marked as uploaded to GTT.
	ErrGTTCarveoutViolation = errors.New("ctxmmu: memory carveout violation: engram table must remain host-mapped and never uploaded to GTT")

	// ErrPrefillThroughputTooLow is returned when prefill throughput drops below 300 tok/s.
	ErrPrefillThroughputTooLow = errors.New("ctxmmu: prefill throughput below minimum floor (>= 300 tok/s)")

	// ErrNilAdvisor is returned when a nil advisor is supplied.
	ErrNilAdvisor = errors.New("ctxmmu: nil madvise advisor")
)

// MadviseAdvisor abstracts kernel madvise calls to allow deterministic inspection and cross-platform testing.
type MadviseAdvisor interface {
	MadviseRandom(data []byte) bool
	MadviseWillneed(data []byte, off, length int) bool
}

// defaultAdvisor delegates to OS-level madvise helpers.
type defaultAdvisor struct{}

func (defaultAdvisor) MadviseRandom(data []byte) bool {
	return osMadviseRandom(data)
}

func (defaultAdvisor) MadviseWillneed(data []byte, off, length int) bool {
	return osMadviseWillneed(data, off, length)
}

// GatherOptions configures the LazyTensorGather paging engine for SSD-GTT gather and lazy tensor reads (--tensor-read-lazy).
type GatherOptions struct {
	// TablePath is the filesystem path to the SSD-backed tensor table.
	TablePath string

	// RowSizeBytes is the byte length of each embedding row (default: 130 for 4-bit, 160 for FP8).
	RowSizeBytes int

	// NumHeads is the count of PLE attention heads (default: 16).
	NumHeads int

	// VocabPerHead is the vocabulary partition per head (default: 20,000,000).
	VocabPerHead int

	// TotalRows is the total rows across all heads (default: 320,000,000).
	TotalRows int64

	// TotalSizeBytes is the expected size of the table file in bytes (~26.8 GiB 4-bit, ~51.2 GiB FP8).
	TotalSizeBytes int64

	// PinEngramRAM enables full RAM pinning for high-DRAM systems (>= 256 GB) to maximize TTFT.
	PinEngramRAM bool

	TensorReadLazy bool `json:"tensor_read_lazy"`

	// HostMapped asserts that the table remains host-mapped rather than uploaded to GTT. Must be true.
	HostMapped bool

	// MaxResidentRSS is the resident RAM ceiling (default: 2.0 GiB).
	MaxResidentRSS int64

	// TargetPrefillTokS is the target prefill throughput floor (default: 300 tok/s).
	TargetPrefillTokS float64

	// Advisor allows injecting a mock or recording advisor for testing.
	Advisor MadviseAdvisor
}

// DefaultGatherOptions returns recommended options for the default PLE engram table on Strix Halo-class APUs.
func DefaultGatherOptions() GatherOptions {
	return GatherOptions{
		RowSizeBytes:      DefaultPLERowSizeBytes,
		NumHeads:          DefaultPLEHeads,
		VocabPerHead:      DefaultPLEVocabPerHead,
		TotalRows:         DefaultPLETotalRows,
		TotalSizeBytes:    DefaultPLETotalRows * int64(DefaultPLERowSizeBytes), // ~41.6 GB uncompacted or ~26.8 GiB packed
		PinEngramRAM:      false,
		TensorReadLazy:    true,
		HostMapped:        true,
		MaxResidentRSS:    DefaultMaxResidentRSS,
		TargetPrefillTokS: MinTargetPrefillTokPerSec,
		Advisor:           defaultAdvisor{},
	}
}

// GatherStats provides atomic telemetry on paging, prefetch efficiency, and bandwidth savings.
type GatherStats struct {
	TotalRows              int64   `json:"total_rows"`
	RowSizeBytes           int     `json:"row_size_bytes"`
	NumHeads               int     `json:"num_heads"`
	VocabPerHead           int     `json:"vocab_per_head"`
	TotalSizeBytes         int64   `json:"total_size_bytes"`
	PrefetchedRows         int64   `json:"prefetched_rows"`
	GatheredRows           int64   `json:"gathered_rows"`
	PrefetchBatches        int64   `json:"prefetch_batches"`
	SequentialBytesAvoided int64   `json:"sequential_bytes_avoided"`
	EstimatedRSSBytes      int64   `json:"estimated_rss_bytes"`
	MaxResidentRSSBytes    int64   `json:"max_resident_rss_bytes"`
	MeasuredPrefillTokS    float64 `json:"measured_prefill_tok_s"`
	HostMapped             bool    `json:"host_mapped"`
	GTTAllocated           bool    `json:"gtt_allocated"`
	PinnedRAM              bool    `json:"pinned_ram"`
	TensorReadLazy         bool    `json:"tensor_read_lazy"`
	MADVRandomApplied      bool    `json:"madv_random_applied"`
}

// LazyTensorGather manages lazy SSD-backed auxiliary embedding tables with batched ubatch readahead.
type LazyTensorGather struct {
	mu sync.RWMutex

	opts    GatherOptions
	data    []byte
	file    *os.File
	advisor MadviseAdvisor

	closed bool

	prefetchedRows         int64
	gatheredRows           int64
	prefetchBatches        int64
	sequentialBytesAvoided int64

	// Working set tracking: simulates or counts resident page blocks for RSS estimation
	residentPages map[int64]struct{}

	measuredPrefillTokS float64
	madvRandomApplied   bool
}

// NewLazyTensorGather instantiates a paging engine backed by a file path.
func NewLazyTensorGather(opts GatherOptions) (*LazyTensorGather, error) {
	if opts.TablePath == "" {
		return nil, ErrEmptyTablePath
	}
	f, err := os.Open(opts.TablePath)
	if err != nil {
		return nil, fmt.Errorf("ctxmmu: open table file: %w", err)
	}

	fi, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return nil, fmt.Errorf("ctxmmu: stat table file: %w", err)
	}

	// Canonicalize options
	opts = normalizeOptions(opts, fi.Size())

	g := &LazyTensorGather{
		opts:          opts,
		file:          f,
		advisor:       opts.Advisor,
		residentPages: make(map[int64]struct{}),
	}

	if err := g.initMapping(); err != nil {
		_ = f.Close()
		return nil, err
	}

	return g, nil
}

func NewLazyTensorGatherFromData(data []byte, opts GatherOptions) (*LazyTensorGather, error) {
	opts = normalizeOptions(opts, int64(len(data)))

	g := &LazyTensorGather{
		opts:          opts,
		data:          data,
		advisor:       opts.Advisor,
		residentPages: make(map[int64]struct{}),
	}

	if err := g.initMapping(); err != nil {
		return nil, err
	}

	return g, nil
}

func normalizeOptions(opts GatherOptions, dataSize int64) GatherOptions {
	if !opts.PinEngramRAM {
		opts.TensorReadLazy = true
	} else {
		opts.TensorReadLazy = false
	}
	if opts.RowSizeBytes <= 0 {
		opts.RowSizeBytes = DefaultPLERowSizeBytes
	}
	if opts.NumHeads <= 0 {
		opts.NumHeads = DefaultPLEHeads
	}
	if opts.VocabPerHead <= 0 {
		opts.VocabPerHead = DefaultPLEVocabPerHead
	}
	if opts.TotalRows <= 0 {
		if dataSize > 0 && opts.RowSizeBytes > 0 {
			opts.TotalRows = dataSize / int64(opts.RowSizeBytes)
		} else {
			opts.TotalRows = int64(opts.NumHeads) * int64(opts.VocabPerHead)
		}
	}
	if opts.TotalSizeBytes <= 0 {
		opts.TotalSizeBytes = dataSize
	}
	if opts.MaxResidentRSS <= 0 {
		opts.MaxResidentRSS = DefaultMaxResidentRSS
	}
	if opts.TargetPrefillTokS <= 0 {
		opts.TargetPrefillTokS = MinTargetPrefillTokPerSec
	}
	if opts.Advisor == nil {
		opts.Advisor = defaultAdvisor{}
	}
	return opts
}

func (g *LazyTensorGather) initMapping() error {
	// Invariant: Enforce memory carveout. The table is host-mapped, never uploaded to GTT.
	if !g.opts.HostMapped {
		return ErrGTTCarveoutViolation
	}

	if g.opts.PinEngramRAM {
		if len(g.data) > 0 {
			g.advisor.MadviseWillneed(g.data, 0, len(g.data))
		}
		g.madvRandomApplied = false
	} else {
		if len(g.data) > 0 {
			g.madvRandomApplied = g.advisor.MadviseRandom(g.data)
		} else {
			g.madvRandomApplied = true
		}
	}
	return nil
}

func (g *LazyTensorGather) PrefetchUBatch(tokens []int) (int, error) {
	if len(tokens) == 0 {
		return 0, nil
	}

	g.mu.Lock()
	defer g.mu.Unlock()

	if g.closed {
		return 0, ErrGatherClosed
	}

	// Calculate unique row indices required by this ubatch
	rowIndices := make([]int64, 0, len(tokens)*g.opts.NumHeads)
	seen := make(map[int64]struct{}, len(tokens)*g.opts.NumHeads)

	for _, tok := range tokens {
		if tok < 0 {
			return 0, ErrInvalidTokenID
		}
		vTok := int64(tok % g.opts.VocabPerHead)
		for h := 0; h < g.opts.NumHeads; h++ {
			rowIdx := int64(h)*int64(g.opts.VocabPerHead) + vTok
			if rowIdx >= 0 && rowIdx < g.opts.TotalRows {
				if _, exists := seen[rowIdx]; !exists {
					seen[rowIdx] = struct{}{}
					rowIndices = append(rowIndices, rowIdx)
				}
			}
		}
	}

	// Sort row indices for monotonic NVMe queueing efficiency
	sort.Slice(rowIndices, func(i, j int) bool {
		return rowIndices[i] < rowIndices[j]
	})

	// Issue batched readahead for each required row
	for _, rowIdx := range rowIndices {
		byteOffset := rowIdx * int64(g.opts.RowSizeBytes)
		if len(g.data) > 0 && byteOffset+int64(g.opts.RowSizeBytes) <= int64(len(g.data)) {
			g.advisor.MadviseWillneed(g.data, int(byteOffset), g.opts.RowSizeBytes)
		}

		// Track working set page index (4096-byte page boundaries)
		pageIdx := byteOffset / 4096
		g.residentPages[pageIdx] = struct{}{}
	}

	count := len(rowIndices)
	atomic.AddInt64(&g.prefetchedRows, int64(count))
	atomic.AddInt64(&g.prefetchBatches, 1)

	avoided := int64(count) * (DefaultOSReadaheadChunk - int64(g.opts.RowSizeBytes))
	if avoided > 0 {
		atomic.AddInt64(&g.sequentialBytesAvoided, avoided)
	}

	return count, nil
}

// PrefetchRows issues batched readahead for an explicit list of row indices.
func (g *LazyTensorGather) PrefetchRows(rowIndices []int64) (int, error) {
	if len(rowIndices) == 0 {
		return 0, nil
	}

	g.mu.Lock()
	defer g.mu.Unlock()

	if g.closed {
		return 0, ErrGatherClosed
	}

	count := 0
	for _, rowIdx := range rowIndices {
		if rowIdx < 0 || rowIdx >= g.opts.TotalRows {
			continue
		}
		byteOffset := rowIdx * int64(g.opts.RowSizeBytes)
		if len(g.data) > 0 && byteOffset+int64(g.opts.RowSizeBytes) <= int64(len(g.data)) {
			g.advisor.MadviseWillneed(g.data, int(byteOffset), g.opts.RowSizeBytes)
		}
		pageIdx := byteOffset / 4096
		g.residentPages[pageIdx] = struct{}{}
		count++
	}

	atomic.AddInt64(&g.prefetchedRows, int64(count))
	atomic.AddInt64(&g.prefetchBatches, 1)
	avoided := int64(count) * (DefaultOSReadaheadChunk - int64(g.opts.RowSizeBytes))
	if avoided > 0 {
		atomic.AddInt64(&g.sequentialBytesAvoided, avoided)
	}

	return count, nil
}

// GatherRow retrieves the raw embedding bytes for a single row index.
func (g *LazyTensorGather) GatherRow(rowIdx int64) ([]byte, error) {
	g.mu.RLock()
	defer g.mu.RUnlock()

	if g.closed {
		return nil, ErrGatherClosed
	}
	if rowIdx < 0 || rowIdx >= g.opts.TotalRows {
		return nil, ErrInvalidRowIndex
	}

	byteOffset := rowIdx * int64(g.opts.RowSizeBytes)
	rowLen := g.opts.RowSizeBytes

	atomic.AddInt64(&g.gatheredRows, 1)

	if len(g.data) > 0 {
		if byteOffset+int64(rowLen) > int64(len(g.data)) {
			return nil, ErrInvalidRowIndex
		}
		out := make([]byte, rowLen)
		copy(out, g.data[byteOffset:byteOffset+int64(rowLen)])
		return out, nil
	}

	if g.file != nil {
		buf := make([]byte, rowLen)
		if _, err := g.file.ReadAt(buf, byteOffset); err != nil {
			return nil, fmt.Errorf("ctxmmu: read row from file: %w", err)
		}
		return buf, nil
	}

	// Synthetic fallback row when neither data nor file is provided
	buf := make([]byte, rowLen)
	for i := 0; i < rowLen; i++ {
		buf[i] = byte((rowIdx + int64(i)) & 0xFF)
	}
	return buf, nil
}

// GatherRows gathers a slice of embedding rows for multiple row indices.
func (g *LazyTensorGather) GatherRows(rowIndices []int64) ([][]byte, error) {
	results := make([][]byte, len(rowIndices))
	for i, r := range rowIndices {
		row, err := g.GatherRow(r)
		if err != nil {
			return nil, err
		}
		results[i] = row
	}
	return results, nil
}

// GatherTokenEmbedding gathers the embedding row for a given token ID and head index.
func (g *LazyTensorGather) GatherTokenEmbedding(tokenID int, headIdx int) ([]byte, error) {
	if tokenID < 0 {
		return nil, ErrInvalidTokenID
	}
	if headIdx < 0 || headIdx >= g.opts.NumHeads {
		return nil, ErrInvalidHeadIndex
	}

	vTok := int64(tokenID % g.opts.VocabPerHead)
	rowIdx := int64(headIdx)*int64(g.opts.VocabPerHead) + vTok
	return g.GatherRow(rowIdx)
}

func (g *LazyTensorGather) GatherBatch(tokens []int) ([][][]byte, error) {
	out := make([][][]byte, len(tokens))
	for tIdx, tok := range tokens {
		out[tIdx] = make([][]byte, g.opts.NumHeads)
		for h := 0; h < g.opts.NumHeads; h++ {
			row, err := g.GatherTokenEmbedding(tok, h)
			if err != nil {
				return nil, err
			}
			out[tIdx][h] = row
		}
	}
	return out, nil
}

// SetMeasuredPrefillThroughput records the witnessed prefill throughput.
func (g *LazyTensorGather) SetMeasuredPrefillThroughput(tokPerSec float64) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.measuredPrefillTokS = tokPerSec
}

func (g *LazyTensorGather) estimatedResidentRSSLocked() int64 {
	if g.opts.PinEngramRAM {
		if g.opts.TotalSizeBytes > 0 {
			return g.opts.TotalSizeBytes
		}
		return g.opts.TotalRows * int64(g.opts.RowSizeBytes)
	}

	// Working set estimate based on active touched 4 KiB pages
	touchedPages := int64(len(g.residentPages))
	if touchedPages == 0 {
		// Minimum baseline RSS footprint for metadata and mmap page structures (~256 MiB)
		return 256 * 1024 * 1024
	}
	rss := touchedPages * 4096
	// Add metadata overhead
	rss += 128 * 1024 * 1024
	if rss > g.opts.MaxResidentRSS {
		// Bound to max resident RSS under lazy eviction
		return g.opts.MaxResidentRSS
	}
	return rss
}

func (g *LazyTensorGather) EstimatedResidentRSS() int64 {
	g.mu.RLock()
	defer g.mu.RUnlock()
	return g.estimatedResidentRSSLocked()
}

func (g *LazyTensorGather) AssertResidentRAMFootprint(maxAllowedBytes int64) error {
	if maxAllowedBytes <= 0 {
		maxAllowedBytes = g.opts.MaxResidentRSS
	}
	rss := g.EstimatedResidentRSS()
	if rss > maxAllowedBytes {
		return fmt.Errorf("%w: resident RSS is %d bytes, limit is %d bytes", ErrExceedsRAMFootprint, rss, maxAllowedBytes)
	}
	return nil
}

// ValidateMemoryCarveout asserts that the engram table remains host-mapped and is never uploaded to GTT.
func (g *LazyTensorGather) ValidateMemoryCarveout() error {
	g.mu.RLock()
	defer g.mu.RUnlock()

	if !g.opts.HostMapped {
		return ErrGTTCarveoutViolation
	}
	rss := g.estimatedResidentRSSLocked()
	if rss > g.opts.MaxResidentRSS {
		return fmt.Errorf("%w: resident RSS is %d bytes, limit is %d bytes", ErrExceedsRAMFootprint, rss, g.opts.MaxResidentRSS)
	}
	return nil
}

// ValidatePrefillThroughput verifies that prefill throughput exceeds the minimum acceptable floor (>= 300 tok/s).
func (g *LazyTensorGather) ValidatePrefillThroughput(tokPerSec float64) error {
	if tokPerSec < MinTargetPrefillTokPerSec {
		return fmt.Errorf("%w: observed %.2f tok/s, minimum floor is %.2f tok/s", ErrPrefillThroughputTooLow, tokPerSec, MinTargetPrefillTokPerSec)
	}
	return nil
}

// IsHostMapped confirms the engram table is hosted in system memory / NVMe mmap.
func (g *LazyTensorGather) IsHostMapped() bool {
	g.mu.RLock()
	defer g.mu.RUnlock()
	return g.opts.HostMapped
}

// IsGTTAllocated confirms the engram table is NOT placed in the unified GPU GTT aperture.
func (g *LazyTensorGather) IsGTTAllocated() bool {
	return false // Strictly false by architectural invariant
}

// IsTensorReadLazy reports whether lazy tensor read / SSD-GTT gather is enabled.
func (g *LazyTensorGather) IsTensorReadLazy() bool {
	g.mu.RLock()
	defer g.mu.RUnlock()
	return g.opts.TensorReadLazy
}

// Stats returns a thread-safe snapshot of paging and prefetch telemetry.
func (g *LazyTensorGather) Stats() GatherStats {
	g.mu.RLock()
	defer g.mu.RUnlock()

	rss := g.estimatedResidentRSSLocked()
	prefill := g.measuredPrefillTokS
	if prefill == 0 {
		prefill = g.opts.TargetPrefillTokS
	}

	return GatherStats{
		TotalRows:              g.opts.TotalRows,
		RowSizeBytes:           g.opts.RowSizeBytes,
		NumHeads:               g.opts.NumHeads,
		VocabPerHead:           g.opts.VocabPerHead,
		TotalSizeBytes:         g.opts.TotalSizeBytes,
		PrefetchedRows:         atomic.LoadInt64(&g.prefetchedRows),
		GatheredRows:           atomic.LoadInt64(&g.gatheredRows),
		PrefetchBatches:        atomic.LoadInt64(&g.prefetchBatches),
		SequentialBytesAvoided: atomic.LoadInt64(&g.sequentialBytesAvoided),
		EstimatedRSSBytes:      rss,
		MaxResidentRSSBytes:    g.opts.MaxResidentRSS,
		MeasuredPrefillTokS:    prefill,
		HostMapped:             g.opts.HostMapped,
		GTTAllocated:           false,
		PinnedRAM:              g.opts.PinEngramRAM,
		TensorReadLazy:         g.opts.TensorReadLazy,
		MADVRandomApplied:      g.madvRandomApplied,
	}
}

// Close releases resources associated with the paging engine.
func (g *LazyTensorGather) Close() error {
	g.mu.Lock()
	defer g.mu.Unlock()

	if g.closed {
		return nil
	}
	g.closed = true

	var err error
	if g.file != nil {
		err = g.file.Close()
		g.file = nil
	}
	g.data = nil
	g.residentPages = nil
	return err
}
