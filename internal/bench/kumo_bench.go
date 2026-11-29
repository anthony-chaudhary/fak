package bench

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"sort"
	"sync"
	"time"
)

// KumoWorkerSample records one worker's interval and outcome in a benchmark run.
type KumoWorkerSample struct {
	WorkerID       string
	CompletedSeeds uint64
	Duration       time.Duration
	StatusOK       bool
	ReusedSnapshot bool
}

// KumoHonestyReport summarizes a benchmark run using the slowest-worker denominator
// and filtering out non-OK or reused-snapshot runs.
type KumoHonestyReport struct {
	Valid             bool
	TotalSeeds        uint64
	SlowestWorkerTime time.Duration
	RateSeedsPerSec   float64
	RejectedReason    string
}

// EvaluateKumoHonesty aggregates worker samples: only status:ok samples count,
// reused snapshots are flagged as not-a-measurement, and rate = total seeds /
// slowest worker's interval.
func EvaluateKumoHonesty(samples []KumoWorkerSample) KumoHonestyReport {
	if len(samples) == 0 {
		return KumoHonestyReport{RejectedReason: "no worker samples"}
	}
	var total uint64
	var slowest time.Duration
	for _, s := range samples {
		if s.ReusedSnapshot {
			return KumoHonestyReport{RejectedReason: fmt.Sprintf("worker %s reused snapshot (not a measurement)", s.WorkerID)}
		}
		if !s.StatusOK {
			return KumoHonestyReport{RejectedReason: fmt.Sprintf("worker %s status not ok", s.WorkerID)}
		}
		if s.Duration <= 0 {
			return KumoHonestyReport{RejectedReason: fmt.Sprintf("worker %s non-positive duration", s.WorkerID)}
		}
		total += s.CompletedSeeds
		if s.Duration > slowest {
			slowest = s.Duration
		}
	}
	return KumoHonestyReport{
		Valid:             true,
		TotalSeeds:        total,
		SlowestWorkerTime: slowest,
		RateSeedsPerSec:   float64(total) / slowest.Seconds(),
	}
}

// PackSortKey packs a 32-bit non-negative timestamp in the MSBs and a 32-bit
// weight/tie-breaker in the LSBs of one uint64 for ordered binary search.
func PackSortKey(timestampSec uint32, weight uint32) uint64 {
	return (uint64(timestampSec) << 32) | uint64(weight)
}

// UnpackSortKey extracts timestamp and weight from a packed sort key.
func UnpackSortKey(key uint64) (timestampSec uint32, weight uint32) {
	return uint32(key >> 32), uint32(key)
}

// FindMostRecentAtOrBefore returns up to fanout keys with timestamp <= anchorSec
// from a descending-or-ascending sorted slice (ascending by PackSortKey),
// stopping early once fanout items are collected.
func FindMostRecentAtOrBefore(sortedAsc []uint64, anchorSec uint32, fanout int) []uint64 {
	if fanout <= 0 || len(sortedAsc) == 0 {
		return nil
	}
	limit := PackSortKey(anchorSec, math.MaxUint32)
	idx := sort.Search(len(sortedAsc), func(i int) bool {
		return sortedAsc[i] > limit
	})
	var out []uint64
	for i := idx - 1; i >= 0 && len(out) < fanout; i-- {
		out = append(out, sortedAsc[i])
	}
	return out
}

const kumoOffsetChunkSize = 64

// KumoChunkedOffsets stores offsets in 64-entry chunks with an 8-byte base and
// adaptive 2- or 4-byte deltas for O(1) positional seek.
type KumoChunkedOffsets struct {
	Bases      []uint64
	DeltaWidth []uint8
	Deltas     [][]byte
	Count      int
}

// EncodeKumoOffsets encodes a non-decreasing slice of offsets into 64-entry chunks.
func EncodeKumoOffsets(offsets []uint64) (*KumoChunkedOffsets, error) {
	c := &KumoChunkedOffsets{Count: len(offsets)}
	for start := 0; start < len(offsets); start += kumoOffsetChunkSize {
		end := start + kumoOffsetChunkSize
		if end > len(offsets) {
			end = len(offsets)
		}
		base := offsets[start]
		maxDelta := uint64(0)
		for i := start; i < end; i++ {
			if offsets[i] < base {
				return nil, errors.New("bench: offsets must be non-decreasing")
			}
			if d := offsets[i] - base; d > maxDelta {
				maxDelta = d
			}
		}
		width := uint8(2)
		if maxDelta > math.MaxUint16 {
			width = 4
		}
		buf := make([]byte, (end-start)*int(width))
		for i := start; i < end; i++ {
			d := offsets[i] - base
			pos := (i - start) * int(width)
			if width == 2 {
				binary.LittleEndian.PutUint16(buf[pos:pos+2], uint16(d))
			} else {
				binary.LittleEndian.PutUint32(buf[pos:pos+4], uint32(d))
			}
		}
		c.Bases = append(c.Bases, base)
		c.DeltaWidth = append(c.DeltaWidth, width)
		c.Deltas = append(c.Deltas, buf)
	}
	return c, nil
}

// Lookup returns the offset at index i in O(1) time.
func (c *KumoChunkedOffsets) Lookup(i int) (uint64, error) {
	if c == nil || i < 0 || i >= c.Count {
		return 0, fmt.Errorf("bench: offset index %d out of range [0,%d)", i, c.Count)
	}
	chunk := i / kumoOffsetChunkSize
	within := i % kumoOffsetChunkSize
	width := int(c.DeltaWidth[chunk])
	pos := within * width
	var d uint64
	if width == 2 {
		d = uint64(binary.LittleEndian.Uint16(c.Deltas[chunk][pos : pos+2]))
	} else {
		d = uint64(binary.LittleEndian.Uint32(c.Deltas[chunk][pos : pos+4]))
	}
	return c.Bases[chunk] + d, nil
}

// ShardMarkerState classifies shard commit marker durability.
type ShardMarkerState string

const (
	ShardCommitted  ShardMarkerState = "committed"
	ShardRebuild    ShardMarkerState = "provisional_rebuildable"
	ShardCorruptErr ShardMarkerState = "integrity_error"
)

// KumoShardMarker is the JSON commit marker for one shard.
type KumoShardMarker struct {
	ShardID string `json:"shard_id"`
	Rows    uint64 `json:"rows"`
}

// InspectKumoShardMarker distinguishes missing markers (provisional-rebuildable)
// from malformed/mismatched markers (integrity-error).
func InspectKumoShardMarker(raw []byte, expectedShard string) (ShardMarkerState, error) {
	if len(raw) == 0 {
		return ShardRebuild, nil
	}
	var m KumoShardMarker
	if err := json.Unmarshal(raw, &m); err != nil || m.ShardID == "" || m.ShardID != expectedShard {
		return ShardCorruptErr, fmt.Errorf("bench: corrupt shard marker for %q", expectedShard)
	}
	return ShardCommitted, nil
}

// VerifyDualGateDerivedPredicate checks that the write-time derived predicate
// matches the value re-derived from committed metadata at load time.
func VerifyDualGateDerivedPredicate(writeTimeValue, loadTimeRederived bool, field string) error {
	if writeTimeValue != loadTimeRederived {
		return fmt.Errorf("bench: dual-gate predicate mismatch on %s: write=%v load=%v", field, writeTimeValue, loadTimeRederived)
	}
	return nil
}

// KumoIOBudget governs parallel IO worker pool sizing (4x oversubscribe capped at 32)
// and tracks memory reservations.
type KumoIOBudget struct {
	mu           sync.Mutex
	MaxWorkers   int
	MemoryCap    uint64
	MemoryUsed   uint64
	Reservations map[string]uint64
}

// NewKumoIOBudget derives a bounded worker pool from quotaCores (4x, capped at 32).
func NewKumoIOBudget(quotaCores int, memoryCap uint64) *KumoIOBudget {
	if quotaCores < 1 {
		quotaCores = 1
	}
	workers := quotaCores * 4
	if workers > 32 {
		workers = 32
	}
	return &KumoIOBudget{
		MaxWorkers:   workers,
		MemoryCap:    memoryCap,
		Reservations: map[string]uint64{},
	}
}

// Reserve allocates bytes for id, failing if MemoryCap would be exceeded.
func (b *KumoIOBudget) Reserve(id string, bytes uint64) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.MemoryUsed+bytes > b.MemoryCap {
		return fmt.Errorf("bench: IO memory budget exceeded (%d + %d > %d)", b.MemoryUsed, bytes, b.MemoryCap)
	}
	b.MemoryUsed += bytes
	b.Reservations[id] += bytes
	return nil
}

// Release frees the reservation held by id.
func (b *KumoIOBudget) Release(id string) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if amt, ok := b.Reservations[id]; ok {
		if amt <= b.MemoryUsed {
			b.MemoryUsed -= amt
		} else {
			b.MemoryUsed = 0
		}
		delete(b.Reservations, id)
	}
}
