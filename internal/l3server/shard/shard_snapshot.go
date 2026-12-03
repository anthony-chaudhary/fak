package shard

import (
	"time"

	"github.com/anthony-chaudhary/fak/internal/l3server/alloc"
	"github.com/anthony-chaudhary/fak/internal/l3server/index"
	"github.com/anthony-chaudhary/fak/internal/l3server/snapshot"
)

// handleSnapshot iterates all index entries and returns KVEntries for serialization.
func (s *Shard) handleSnapshot(op ShardOp) OpResult {
	now := time.Now().UnixMilli()
	var entries []snapshot.KVEntry

	s.idx.Iter(func(_ uint64, e index.Entry) bool {
		// Skip expired entries
		if e.TTL > 0 && now > e.TTL {
			return true
		}

		a := s.allocForEntry(e)

		// Read key
		keyClassIdx := findAllocClassIn(a, uint64(e.KeyLen))
		if keyClassIdx < 0 {
			return true
		}
		keyData := a.Read(alloc.Allocation{ClassIdx: keyClassIdx, Offset: e.KeyOffset, Size: a.ClassSize(keyClassIdx)})
		key := make([]byte, e.KeyLen)
		copy(key, keyData[:e.KeyLen])

		// Read value
		valClassIdx := findAllocClassIn(a, uint64(e.ValueLen))
		if valClassIdx < 0 {
			return true
		}
		valData := a.Read(alloc.Allocation{ClassIdx: valClassIdx, Offset: e.ValueOffset, Size: a.ClassSize(valClassIdx)})
		value := make([]byte, e.ValueLen)
		copy(value, valData[:e.ValueLen])

		// Compute remaining TTL
		var ttlMs int64
		if e.TTL > 0 {
			ttlMs = e.TTL - now
			if ttlMs <= 0 {
				return true // expired during iteration
			}
		}

		entries = append(entries, snapshot.KVEntry{Key: key, Value: value, TTLMs: ttlMs})
		return true
	})

	return OpResult{SnapshotEntries: entries, OK: true}
}

// handleRestore bulk-loads entries from a snapshot. Mirrors handleSet+doSetEntry:
// uses eviction-aware allocation so post-boot admin restore makes room under pressure,
// frees pre-existing entries before overwriting to avoid alloc leak / double-Admit, and
// updates metrics + size tracker so Prometheus and auto-tune see restored data.
func (s *Shard) handleRestore(op ShardOp) OpResult {
	loaded := 0
	now := time.Now().UnixMilli()

	for _, entry := range op.RestoreEntries {
		var ttlAbs int64
		if entry.TTLMs > 0 {
			ttlAbs = now + entry.TTLMs
		}

		keyHash := index.KeyHash(entry.Key)
		keyLen := uint16(len(entry.Key))
		valLen := uint32(len(entry.Value))

		sa := s.allocPtr.Load().a

		// Free any pre-existing entry for this key so we don't leak its allocation
		// or double-Admit on the eviction tracker (admin restore can hit a live cache).
		oldEntry, _, oldFound := s.idx.Lookup(keyHash, keyLen)
		if oldFound {
			s.freeEntryValue(oldEntry)
			s.freeEntryKey(oldEntry)
		}

		keyAlloc, err := s.allocWithEvictionIn(sa, uint64(keyLen), EvictionKeyAlloc)
		if err != nil {
			continue // out of space even after eviction
		}
		sa.Write(keyAlloc, entry.Key)

		valAlloc, err := s.allocWithEvictionIn(sa, uint64(valLen), EvictionValueAlloc)
		if err != nil {
			sa.Free(keyAlloc)
			continue
		}
		sa.Write(valAlloc, entry.Value)

		entryFlags := uint16(index.FlagHasClassIdx)
		if valAlloc.ClassIdx != sa.FindClass(uint64(valLen)) {
			entryFlags |= index.FlagPromoted
		}
		e := index.Entry{
			KeyHash:       keyHash,
			KeyLen:        keyLen,
			KeyOffset:     keyAlloc.Offset,
			ValueOffset:   valAlloc.Offset,
			ValueLen:      valLen,
			TTL:           ttlAbs,
			Flags:         entryFlags,
			ValueClassIdx: uint8(valAlloc.ClassIdx),
			KeyClassIdx:   uint8(keyAlloc.ClassIdx),
		}
		s.idx.Insert(keyHash, e)

		if oldFound {
			s.eviction.Access(keyHash)
		} else {
			s.eviction.Admit(keyHash, keyLen)
			s.eviction.Access(keyHash)
		}

		s.metrics.IncrSets()
		s.metrics.AddBytesIn(int64(keyLen) + int64(valLen))
		s.metrics.AddKeyBytesIn(int64(keyLen))
		s.metrics.AddValueBytesIn(int64(valLen))
		if !s.sizeTracker.detected && !s.sizeTracker.frozen {
			s.sizeTracker.record(uint64(valLen))
		}

		loaded++
	}

	return OpResult{Loaded: loaded, OK: true}
}
