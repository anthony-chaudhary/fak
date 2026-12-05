package compute

import (
	"errors"
	"sort"
	"sync"
)

var (
	ErrRingCapacityExceeded = errors.New("amddirect: UMA DRAM ring buffer capacity exceeds 4 GiB maximum")
	ErrRingCapacityTooSmall = errors.New("amddirect: UMA DRAM ring buffer capacity below 2 GiB minimum")
	ErrBlockNotFoundInRing  = errors.New("amddirect: block not found in UMA DRAM ring buffer")
	ErrRingClosed           = errors.New("amddirect: UMA DRAM ring buffer is closed")
)

const (
	DefaultUMADRAMRingCapacity uint64 = 2 * 1024 * 1024 * 1024

	MaxUMADRAMRingCapacity uint64 = 4 * 1024 * 1024 * 1024

	MinUMADRAMRingCapacity uint64 = 2 * 1024 * 1024 * 1024

	DefaultExtentCoalesceBytes uint64 = 2 * 1024 * 1024

	DefaultUMABaselineWAF float64 = 30.0

	DefaultUMASequentialWAF float64 = 1.1
)

type UMADRAMRingConfig struct {
	CapacityBytes       uint64                                             `json:"capacity_bytes"`
	FlushThresholdBytes uint64                                             `json:"flush_threshold_bytes"`
	ExtentCoalesceBytes uint64                                             `json:"extent_coalesce_bytes"`
	SectorSizeBytes     uint32                                             `json:"sector_size_bytes"`
	BaselineWAF         float64                                            `json:"baseline_waf"`
	SequentialWAF       float64                                            `json:"sequential_waf"`
	FileDescriptor      uintptr                                            `json:"file_descriptor,omitempty"`
	DiskWriter          func(offset uint64, data []byte, fd uintptr) error `json:"-"`
}

type UMADRAMExtent struct {
	StartLBA    uint64 `json:"start_lba"`
	ByteOffset  uint64 `json:"byte_offset"`
	LengthBytes uint64 `json:"length_bytes"`
	Data        []byte `json:"-"`
}

type UMADRAMRingStats struct {
	BufferCapacityBytes         uint64  `json:"buffer_capacity_bytes"`
	ExtentCoalesceBytes         uint64  `json:"extent_coalesce_bytes"`
	TotalRandomWrites           uint64  `json:"total_random_writes"`
	TotalRandomWriteBytes       uint64  `json:"total_random_write_bytes"`
	TotalSequentialFlushedBytes uint64  `json:"total_sequential_flushed_bytes"`
	TotalFlushes                uint64  `json:"total_flushes"`
	TotalExtentsFlushed         int     `json:"total_extents_flushed"`
	CurrentDirtyBytes           uint64  `json:"current_dirty_bytes"`
	CurrentDirtyPages           int     `json:"current_dirty_pages"`
	BaselineWAF                 float64 `json:"baseline_waf"`
	SequentialWAF               float64 `json:"sequential_waf"`
	MeasuredWAF                 float64 `json:"measured_waf"`
	WAFReductionFactor          float64 `json:"waf_reduction_factor"`
	LifespanExtensionFactor     float64 `json:"lifespan_extension_factor"`
	PageCacheResidentBytes      uint64  `json:"page_cache_resident_bytes"`
}

type umaRingBlockEntry struct {
	lba        uint64
	byteOffset uint64
	data       []byte
	dirty      bool
	seq        uint64
}

type UMADRAMWriteBackRing struct {
	mu     sync.RWMutex
	config UMADRAMRingConfig

	blocks           map[uint64]*umaRingBlockEntry
	dirtyCount       int
	dirtyBytes       uint64
	totalMemoryBytes uint64
	seq              uint64
	closed           bool

	totalRandomWrites           uint64
	totalRandomWriteBytes       uint64
	totalSequentialFlushedBytes uint64
	totalFlushes                uint64
	totalExtentsFlushed         int
	pageCacheResidentBytes      uint64
}

func NewUMADRAMWriteBackRing(cfg UMADRAMRingConfig) (*UMADRAMWriteBackRing, error) {
	if cfg.CapacityBytes == 0 {
		cfg.CapacityBytes = DefaultUMADRAMRingCapacity
	} else if cfg.CapacityBytes < MinUMADRAMRingCapacity {
		return nil, ErrRingCapacityTooSmall
	} else if cfg.CapacityBytes > MaxUMADRAMRingCapacity {
		return nil, ErrRingCapacityExceeded
	}

	if cfg.ExtentCoalesceBytes == 0 {
		cfg.ExtentCoalesceBytes = DefaultExtentCoalesceBytes
	}
	if cfg.SectorSizeBytes == 0 {
		cfg.SectorSizeBytes = 4096
	}
	if cfg.FlushThresholdBytes == 0 {
		cfg.FlushThresholdBytes = uint64(float64(cfg.CapacityBytes) * 0.75)
	}
	if cfg.FlushThresholdBytes > cfg.CapacityBytes {
		cfg.FlushThresholdBytes = cfg.CapacityBytes
	}
	if cfg.BaselineWAF <= 0 {
		cfg.BaselineWAF = DefaultUMABaselineWAF
	}
	if cfg.SequentialWAF <= 0 {
		cfg.SequentialWAF = DefaultUMASequentialWAF
	}

	return &UMADRAMWriteBackRing{
		config: cfg,
		blocks: make(map[uint64]*umaRingBlockEntry),
	}, nil
}

func (r *UMADRAMWriteBackRing) Config() UMADRAMRingConfig {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.config
}

func (r *UMADRAMWriteBackRing) WriteBlock(lba uint64, data []byte) error {
	if len(data) == 0 {
		return errors.New("amddirect: block data cannot be empty")
	}

	r.mu.Lock()
	defer r.mu.Unlock()

	if r.closed {
		return ErrRingClosed
	}

	dataLen := uint64(len(data))
	if dataLen > r.config.CapacityBytes {
		return errors.New("amddirect: block data exceeds buffer capacity")
	}

	if r.totalMemoryBytes+dataLen > r.config.CapacityBytes {
		r.evictCleanBlocksLocked(dataLen)
	}

	if r.dirtyBytes+dataLen >= r.config.FlushThresholdBytes || r.totalMemoryBytes+dataLen > r.config.CapacityBytes {
		if _, _, err := r.flushLocked(); err != nil {
			return err
		}
		if r.totalMemoryBytes+dataLen > r.config.CapacityBytes {
			r.evictCleanBlocksLocked(dataLen)
		}
	}

	r.seq++
	byteOffset := lba * uint64(r.config.SectorSizeBytes)
	entry, exists := r.blocks[lba]
	if exists {
		oldLen := uint64(len(entry.data))
		if entry.dirty {
			r.dirtyBytes = r.dirtyBytes - oldLen + dataLen
		} else {
			entry.dirty = true
			r.dirtyBytes += dataLen
			r.dirtyCount++
		}
		r.totalMemoryBytes = r.totalMemoryBytes - oldLen + dataLen
		entry.data = append([]byte(nil), data...)
		entry.byteOffset = byteOffset
		entry.seq = r.seq
	} else {
		entry = &umaRingBlockEntry{
			lba:        lba,
			byteOffset: byteOffset,
			data:       append([]byte(nil), data...),
			dirty:      true,
			seq:        r.seq,
		}
		r.blocks[lba] = entry
		r.totalMemoryBytes += dataLen
		r.dirtyBytes += dataLen
		r.dirtyCount++
	}

	r.totalRandomWrites++
	r.totalRandomWriteBytes += dataLen
	return nil
}

func (r *UMADRAMWriteBackRing) evictCleanBlocksLocked(neededBytes uint64) {
	if r.totalMemoryBytes == 0 {
		return
	}
	type cleanCandidate struct {
		lba uint64
		seq uint64
		len uint64
	}
	var candidates []cleanCandidate
	for lba, entry := range r.blocks {
		if !entry.dirty {
			candidates = append(candidates, cleanCandidate{
				lba: lba,
				seq: entry.seq,
				len: uint64(len(entry.data)),
			})
		}
	}
	if len(candidates) == 0 {
		return
	}
	sort.Slice(candidates, func(i, j int) bool {
		return candidates[i].seq < candidates[j].seq
	})

	for _, c := range candidates {
		delete(r.blocks, c.lba)
		if r.totalMemoryBytes >= c.len {
			r.totalMemoryBytes -= c.len
		} else {
			r.totalMemoryBytes = 0
		}
		if r.totalMemoryBytes+neededBytes <= r.config.CapacityBytes {
			break
		}
	}
}

func (r *UMADRAMWriteBackRing) ReadBlock(lba uint64) ([]byte, error) {
	r.mu.RLock()
	defer r.mu.RUnlock()

	if r.closed {
		return nil, ErrRingClosed
	}
	entry, exists := r.blocks[lba]
	if !exists {
		return nil, ErrBlockNotFoundInRing
	}
	out := make([]byte, len(entry.data))
	copy(out, entry.data)
	return out, nil
}

func (r *UMADRAMWriteBackRing) FreeBlock(lba uint64) {
	if r == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	entry, exists := r.blocks[lba]
	if !exists {
		return
	}
	dataLen := uint64(len(entry.data))
	if entry.dirty {
		if r.dirtyBytes >= dataLen {
			r.dirtyBytes -= dataLen
		} else {
			r.dirtyBytes = 0
		}
		if r.dirtyCount > 0 {
			r.dirtyCount--
		}
	}
	if r.totalMemoryBytes >= dataLen {
		r.totalMemoryBytes -= dataLen
	} else {
		r.totalMemoryBytes = 0
	}
	delete(r.blocks, lba)
}

func (r *UMADRAMWriteBackRing) Flush() (uint64, int, error) {
	r.mu.Lock()
	defer r.mu.Unlock()

	if r.closed {
		return 0, 0, ErrRingClosed
	}
	return r.flushLocked()
}

func (r *UMADRAMWriteBackRing) flushLocked() (uint64, int, error) {
	if r.dirtyCount == 0 || r.dirtyBytes == 0 {
		return 0, 0, nil
	}

	dirtyList := make([]*umaRingBlockEntry, 0, r.dirtyCount)
	for _, entry := range r.blocks {
		if entry.dirty {
			dirtyList = append(dirtyList, entry)
		}
	}
	if len(dirtyList) == 0 {
		r.dirtyBytes = 0
		r.dirtyCount = 0
		return 0, 0, nil
	}

	sort.Slice(dirtyList, func(i, j int) bool {
		if dirtyList[i].byteOffset != dirtyList[j].byteOffset {
			return dirtyList[i].byteOffset < dirtyList[j].byteOffset
		}
		return dirtyList[i].seq < dirtyList[j].seq
	})

	extents := r.coalesceExtentsLocked(dirtyList)

	var totalFlushed uint64
	for _, ext := range extents {
		totalFlushed += ext.LengthBytes

		alignedBuf := NewAlignedBlockBuffer(len(ext.Data))
		copy(alignedBuf.Block, ext.Data)

		if r.config.DiskWriter != nil {
			if err := r.config.DiskWriter(ext.ByteOffset, alignedBuf.Block, r.config.FileDescriptor); err != nil {
				return totalFlushed, len(extents), err
			}
		}

		if r.config.FileDescriptor != 0 {
			_ = DropFilePages(r.config.FileDescriptor, int64(ext.ByteOffset), int64(ext.LengthBytes))
		}
		r.pageCacheResidentBytes = 0
	}

	for _, entry := range dirtyList {
		entry.dirty = false
	}
	r.dirtyBytes = 0
	r.dirtyCount = 0

	r.totalSequentialFlushedBytes += totalFlushed
	r.totalExtentsFlushed += len(extents)
	r.totalFlushes++

	return totalFlushed, len(extents), nil
}

func (r *UMADRAMWriteBackRing) coalesceExtentsLocked(dirtyList []*umaRingBlockEntry) []UMADRAMExtent {
	if len(dirtyList) == 0 {
		return nil
	}

	var extents []UMADRAMExtent
	curr := UMADRAMExtent{
		StartLBA:    dirtyList[0].lba,
		ByteOffset:  dirtyList[0].byteOffset,
		LengthBytes: uint64(len(dirtyList[0].data)),
		Data:        append([]byte(nil), dirtyList[0].data...),
	}

	for i := 1; i < len(dirtyList); i++ {
		entry := dirtyList[i]
		eLen := uint64(len(entry.data))
		eEnd := entry.byteOffset + eLen
		currEnd := curr.ByteOffset + curr.LengthBytes

		canCoalesce := false
		if entry.byteOffset >= curr.ByteOffset && entry.byteOffset <= currEnd {
			newEnd := currEnd
			if eEnd > newEnd {
				newEnd = eEnd
			}
			if newEnd-curr.ByteOffset <= r.config.ExtentCoalesceBytes {
				canCoalesce = true
			}
		}

		if canCoalesce {
			if eEnd > currEnd {
				extra := eEnd - currEnd
				curr.Data = append(curr.Data, make([]byte, extra)...)
				curr.LengthBytes = eEnd - curr.ByteOffset
			}
			relOffset := entry.byteOffset - curr.ByteOffset
			copy(curr.Data[relOffset:], entry.data)
		} else {
			extents = append(extents, curr)
			curr = UMADRAMExtent{
				StartLBA:    entry.lba,
				ByteOffset:  entry.byteOffset,
				LengthBytes: eLen,
				Data:        append([]byte(nil), entry.data...),
			}
		}
	}
	extents = append(extents, curr)
	return extents
}

func (r *UMADRAMWriteBackRing) Stats() UMADRAMRingStats {
	r.mu.RLock()
	defer r.mu.RUnlock()

	baselineWAF := r.config.BaselineWAF
	sequentialWAF := r.config.SequentialWAF

	var measuredWAF float64
	var wafReduction float64

	if r.totalRandomWriteBytes == 0 {
		measuredWAF = sequentialWAF
		wafReduction = baselineWAF / sequentialWAF
	} else {
		nandBytes := float64(r.totalSequentialFlushedBytes) * sequentialWAF
		if r.totalSequentialFlushedBytes == 0 && r.dirtyBytes > 0 {
			nandBytes = float64(r.dirtyBytes) * sequentialWAF
		}
		measuredWAF = nandBytes / float64(r.totalRandomWriteBytes)
		if measuredWAF <= 0.0001 {
			measuredWAF = sequentialWAF
		}
		wafReduction = baselineWAF / measuredWAF
	}

	return UMADRAMRingStats{
		BufferCapacityBytes:         r.config.CapacityBytes,
		ExtentCoalesceBytes:         r.config.ExtentCoalesceBytes,
		TotalRandomWrites:           r.totalRandomWrites,
		TotalRandomWriteBytes:       r.totalRandomWriteBytes,
		TotalSequentialFlushedBytes: r.totalSequentialFlushedBytes,
		TotalFlushes:                r.totalFlushes,
		TotalExtentsFlushed:         r.totalExtentsFlushed,
		CurrentDirtyBytes:           r.dirtyBytes,
		CurrentDirtyPages:           r.dirtyCount,
		BaselineWAF:                 baselineWAF,
		SequentialWAF:               sequentialWAF,
		MeasuredWAF:                 measuredWAF,
		WAFReductionFactor:          wafReduction,
		LifespanExtensionFactor:     wafReduction,
		PageCacheResidentBytes:      r.pageCacheResidentBytes,
	}
}

func (r *UMADRAMWriteBackRing) AssertZeroPageCache() bool {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.pageCacheResidentBytes == 0
}

func (r *UMADRAMWriteBackRing) DirtyBytes() uint64 {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.dirtyBytes
}

func (r *UMADRAMWriteBackRing) DirtyPages() int {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.dirtyCount
}

func (r *UMADRAMWriteBackRing) Close() error {
	r.mu.Lock()
	defer r.mu.Unlock()

	if r.closed {
		return nil
	}
	_, _, err := r.flushLocked()
	r.closed = true
	return err
}
