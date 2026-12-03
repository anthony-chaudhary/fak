package perfledger

import (
	"errors"
	"fmt"
	"os"
	"time"
)

// PrefaultMode controls how backing dataset pages are warmed when opening a
// slice-backed dataset reader.
type PrefaultMode int

const (
	// PrefaultPageWalk touches one byte per memory page (plus the final byte)
	// at open time so page faults happen during setup rather than inside
	// measured request execution.
	PrefaultPageWalk PrefaultMode = iota
	// PrefaultNone skips the open-time page walk.
	PrefaultNone
)

// SliceIndexEntry locates one immutable record inside a contiguous backing buffer.
type SliceIndexEntry struct {
	Offset int64
	Length int64
}

// SliceDatasetOptions configures open-time validation and page prefaulting.
type SliceDatasetOptions struct {
	PageSize     int
	PrefaultMode PrefaultMode
}

// PrefaultStats summarizes the open-time page walk over the backing buffer.
type PrefaultStats struct {
	BytesTotal     int64
	PageSize       int
	PagesTouched   int
	WalkDurationNS int64
	Checksum       uint64
}

// SliceDatasetReader provides lock-free, concurrent-safe record reads over an
// immutable backing byte slice using direct sub-slicing rather than a shared
// seek cursor.
type SliceDatasetReader struct {
	data  []byte
	index []SliceIndexEntry
	stats PrefaultStats
}

// OpenSliceDataset validates all index bounds against data and optionally
// prefaults every backing page before returning a concurrent-safe reader.
func OpenSliceDataset(data []byte, index []SliceIndexEntry, opts SliceDatasetOptions) (*SliceDatasetReader, error) {
	pageSize := opts.PageSize
	if pageSize <= 0 {
		pageSize = os.Getpagesize()
		if pageSize <= 0 {
			pageSize = 4096
		}
	}

	dataLen := int64(len(data))
	for i, entry := range index {
		if entry.Offset < 0 || entry.Length < 0 {
			return nil, fmt.Errorf("index[%d] has negative bounds: offset=%d length=%d", i, entry.Offset, entry.Length)
		}
		if entry.Offset > dataLen || entry.Length > dataLen-entry.Offset {
			return nil, fmt.Errorf("index[%d] out of bounds: offset=%d length=%d data_len=%d", i, entry.Offset, entry.Length, dataLen)
		}
	}

	idxCopy := make([]SliceIndexEntry, len(index))
	copy(idxCopy, index)

	stats := PrefaultStats{
		BytesTotal: dataLen,
		PageSize:   pageSize,
	}
	if opts.PrefaultMode == PrefaultPageWalk && len(data) > 0 {
		start := time.Now()
		pages, sum := walkBackingPages(data, pageSize)
		stats.PagesTouched = pages
		stats.Checksum = sum
		stats.WalkDurationNS = time.Since(start).Nanoseconds()
	}

	return &SliceDatasetReader{
		data:  data,
		index: idxCopy,
		stats: stats,
	}, nil
}

// OpenSliceDatasetFile reads a dataset file into a contiguous backing slice
// and opens it with open-time prefaulting and index validation.
func OpenSliceDatasetFile(path string, index []SliceIndexEntry, opts SliceDatasetOptions) (*SliceDatasetReader, error) {
	if path == "" {
		return nil, errors.New("dataset file path must not be empty")
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read dataset file: %w", err)
	}
	return OpenSliceDataset(raw, index, opts)
}

// Len returns the number of indexed records.
func (r *SliceDatasetReader) Len() int {
	if r == nil {
		return 0
	}
	return len(r.index)
}

// Stats returns the open-time prefault statistics.
func (r *SliceDatasetReader) Stats() PrefaultStats {
	if r == nil {
		return PrefaultStats{}
	}
	return r.stats
}

// ReadRecord returns a read-only sub-slice for record i without mutating any
// shared file offset or seek cursor. Safe for concurrent goroutines.
func (r *SliceDatasetReader) ReadRecord(i int) ([]byte, error) {
	if r == nil {
		return nil, errors.New("dataset reader is nil")
	}
	if i < 0 || i >= len(r.index) {
		return nil, fmt.Errorf("record index %d out of range [0, %d)", i, len(r.index))
	}
	e := r.index[i]
	end := e.Offset + e.Length
	return r.data[e.Offset:end:end], nil
}

// ReadRecordCopy returns an owned copy of record i.
func (r *SliceDatasetReader) ReadRecordCopy(i int) ([]byte, error) {
	rec, err := r.ReadRecord(i)
	if err != nil {
		return nil, err
	}
	out := make([]byte, len(rec))
	copy(out, rec)
	return out, nil
}

// Close releases references to the backing data and index.
func (r *SliceDatasetReader) Close() error {
	if r == nil {
		return nil
	}
	r.data = nil
	r.index = nil
	return nil
}

// walkBackingPages touches one byte per page plus the final byte, folding into
// an accumulator so the compiler cannot elide the page walk.
func walkBackingPages(data []byte, pageSize int) (int, uint64) {
	if len(data) == 0 {
		return 0, 0
	}
	var sum uint64
	pages := 0
	for off := 0; off < len(data); off += pageSize {
		sum = sum*131 + uint64(data[off])
		pages++
	}
	last := len(data) - 1
	if last%pageSize != 0 {
		sum = sum*131 + uint64(data[last])
	}
	return pages, sum
}
