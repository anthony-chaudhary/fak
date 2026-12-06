package ggufload

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"hash/crc32"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"

	"github.com/anthony-chaudhary/fak/internal/kvcache"
)

const (
	prefixDiskAsyncCap     = 16
	prefixSlabV1HeaderSize = 8 + 4 + 4 + sha256.Size
	prefixSlabV2HeaderSize = 8 + 4 + 4 + 4 + 8
	prefixSlabV2Version    = uint32(2)
)

var prefixSlabCRC32CTable = crc32.MakeTable(crc32.Castagnoli)

var (
	errPrefixDiskCorrupt = errors.New("prefix disk: corrupt checkpoint slab")
	errPrefixDiskLayout  = errors.New("prefix disk: layout mismatch")
)

type kvPageDiskEntry struct {
	tenant    string
	tokens    []int
	layout    kvcache.LayoutDesc
	file      string
	fileBytes int64
	used      uint64
}

type kvPageDiskSpillReq struct {
	snap *KVPageSnapshot
	done chan struct{}
}

type KVPageSnapshotDisk struct {
	mu          sync.Mutex
	dir         string
	capBytes    int64
	heldBytes   int64
	tick        uint64
	entries     []*kvPageDiskEntry
	asyncOnce   sync.Once
	asyncInited atomic.Bool
	spillCh     chan kvPageDiskSpillReq
}

func NewKVPageSnapshotDisk(dir string, capBytes int64) *KVPageSnapshotDisk {
	return &KVPageSnapshotDisk{
		dir:      dir,
		capBytes: capBytes,
	}
}

func kvPageDiskFilename(tenant string, tokens []int) string {
	h := sha256.New()
	if tenant != "" {
		_, _ = h.Write([]byte(tenant))
		_, _ = h.Write([]byte{0})
	}
	var buf [8]byte
	for _, t := range tokens {
		binary.LittleEndian.PutUint64(buf[:], uint64(int64(t)))
		_, _ = h.Write(buf[:])
	}
	return "kvp-" + hex.EncodeToString(h.Sum(nil)[:16]) + ".slab"
}

func EncodeKVPageSnapshotSlabV2(snap *KVPageSnapshot) ([]byte, error) {
	if snap == nil {
		return nil, errPrefixDiskCorrupt
	}
	v1, err := kvcache.EncodeSnapshot(snap.ToKVCacheSnapshot())
	if err != nil {
		return nil, err
	}
	if len(v1) < prefixSlabV1HeaderSize {
		return nil, errPrefixDiskCorrupt
	}
	payload := v1[prefixSlabV1HeaderSize:]
	out := make([]byte, prefixSlabV2HeaderSize+len(payload))
	copy(out[0:8], kvcache.SnapshotMagic)
	binary.LittleEndian.PutUint32(out[8:12], prefixSlabV2Version)
	binary.LittleEndian.PutUint32(out[12:16], 0)
	binary.LittleEndian.PutUint32(out[16:20], crc32.Checksum(payload, prefixSlabCRC32CTable))
	binary.LittleEndian.PutUint64(out[20:28], uint64(len(payload)))
	copy(out[prefixSlabV2HeaderSize:], payload)
	return out, nil
}

func DecodeKVPageSnapshotSlab(data []byte, expected *kvcache.LayoutDesc) (*KVPageSnapshot, error) {
	if len(data) >= prefixSlabV2HeaderSize &&
		string(data[0:8]) == kvcache.SnapshotMagic &&
		binary.LittleEndian.Uint32(data[8:12]) == prefixSlabV2Version {
		if binary.LittleEndian.Uint32(data[12:16]) != 0 {
			return nil, errPrefixDiskCorrupt
		}
		gotCRC := binary.LittleEndian.Uint32(data[16:20])
		payloadLen := binary.LittleEndian.Uint64(data[20:28])
		if payloadLen != uint64(len(data)-prefixSlabV2HeaderSize) {
			return nil, errPrefixDiskCorrupt
		}
		payload := data[prefixSlabV2HeaderSize:]
		if crc32.Checksum(payload, prefixSlabCRC32CTable) != gotCRC {
			return nil, errPrefixDiskCorrupt
		}
		v1 := make([]byte, prefixSlabV1HeaderSize+len(payload))
		copy(v1[0:8], kvcache.SnapshotMagic)
		binary.LittleEndian.PutUint32(v1[8:12], kvcache.SnapshotVersion)
		binary.LittleEndian.PutUint32(v1[12:16], 0)
		sum := sha256.Sum256(payload)
		copy(v1[16:48], sum[:])
		copy(v1[prefixSlabV1HeaderSize:], payload)
		data = v1
	}
	snap, err := kvcache.DecodeSnapshot(data, expected)
	if err != nil {
		if errors.Is(err, kvcache.ErrSnapshotIncompatible) {
			return nil, errPrefixDiskLayout
		}
		return nil, errPrefixDiskCorrupt
	}
	return FromKVCacheSnapshot(snap), nil
}

func (d *KVPageSnapshotDisk) RemoveExact(tokens []int) {
	d.RemoveExactForTenant("", tokens)
}

func (d *KVPageSnapshotDisk) RemoveExactForTenant(tenant string, tokens []int) {
	if d == nil {
		return
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	d.removeExactLocked(tenant, tokens)
}

func (d *KVPageSnapshotDisk) removeExactLocked(tenant string, tokens []int) {
	for i, e := range d.entries {
		if e.tenant == tenant && len(e.tokens) == len(tokens) && hasTokenPrefix(tokens, e.tokens) {
			_ = os.Remove(e.file)
			d.heldBytes -= e.fileBytes
			d.entries = append(d.entries[:i], d.entries[i+1:]...)
			return
		}
	}
}

func (d *KVPageSnapshotDisk) removeAt(idx int) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.removeAtLocked(idx)
}

func (d *KVPageSnapshotDisk) removeAtLocked(idx int) {
	e := d.entries[idx]
	_ = os.Remove(e.file)
	d.heldBytes -= e.fileBytes
	d.entries = append(d.entries[:idx], d.entries[idx+1:]...)
}

func (d *KVPageSnapshotDisk) Save(snap *KVPageSnapshot, used uint64) (int, bool, error) {
	if d == nil || snap == nil || d.capBytes <= 0 {
		return 0, false, nil
	}
	data, err := EncodeKVPageSnapshotSlabV2(snap)
	if err != nil {
		return 0, false, err
	}
	fileBytes := int64(len(data))
	if fileBytes > d.capBytes {
		return 0, false, nil
	}
	finalPath := filepath.Join(d.dir, kvPageDiskFilename(snap.Tenant, snap.Tokens))
	if err := writeFileAtomic(d.dir, finalPath, data); err != nil {
		return 0, false, err
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	d.removeExactLocked(snap.Tenant, snap.Tokens)
	if used == 0 {
		d.tick++
		used = d.tick
	} else if used > d.tick {
		d.tick = used
	}
	d.entries = append(d.entries, &kvPageDiskEntry{
		tenant:    snap.Tenant,
		tokens:    append([]int(nil), snap.Tokens...),
		layout:    snap.Layout,
		file:      finalPath,
		fileBytes: fileBytes,
		used:      used,
	})
	d.heldBytes += fileBytes
	evicted := 0
	for d.heldBytes > d.capBytes && len(d.entries) > 0 {
		lru := 0
		for i, e := range d.entries {
			if e.used < d.entries[lru].used {
				lru = i
			}
		}
		d.removeAtLocked(lru)
		evicted++
	}
	return evicted, true, nil
}

func (d *KVPageSnapshotDisk) ensureAsync() {
	d.asyncOnce.Do(func() {
		d.spillCh = make(chan kvPageDiskSpillReq, prefixDiskAsyncCap)
		d.asyncInited.Store(true)
		go func() {
			for req := range d.spillCh {
				if req.done != nil {
					close(req.done)
					continue
				}
				_, _, _ = d.Save(req.snap, 0)
			}
		}()
	})
}

func (d *KVPageSnapshotDisk) SaveAsync(snap *KVPageSnapshot) bool {
	if d == nil || snap == nil || d.capBytes <= 0 {
		return false
	}
	d.ensureAsync()
	select {
	case d.spillCh <- kvPageDiskSpillReq{snap: snap}:
		return true
	default:
		return false
	}
}

func (d *KVPageSnapshotDisk) Flush() {
	if d == nil || !d.asyncInited.Load() {
		return
	}
	done := make(chan struct{})
	d.spillCh <- kvPageDiskSpillReq{done: done}
	<-done
}

func (st *KVPageSnapshotStore) spillToDisk(victim *KVPageSnapshotEntry) {
	d := st.disk
	if d == nil || victim == nil || d.capBytes <= 0 {
		return
	}
	st.tick++
	evicted, ok, err := d.Save(victim.Snapshot, st.tick)
	if err != nil {
		st.stats.DiskErrors++
		return
	}
	if ok {
		st.stats.DiskSpills++
		st.stats.DiskEvictions += uint64(evicted)
	}
}

func (st *KVPageSnapshotStore) lookupDiskLongerThan(tenant string, prompt []int, minLen int) *KVPageSnapshotEntry {
	d := st.disk
	if d == nil {
		return nil
	}
	d.Flush()
	var exp *kvcache.LayoutDesc
	if st.layout.Layers > 0 {
		l := st.layout
		exp = &l
	}
	for {
		d.mu.Lock()
		bestIdx := -1
		for i, e := range d.entries {
			if e.tenant == tenant && len(e.tokens) < len(prompt) && len(e.tokens) > minLen &&
				(bestIdx < 0 || len(e.tokens) > len(d.entries[bestIdx].tokens)) &&
				hasTokenPrefix(prompt, e.tokens) {
				bestIdx = i
			}
		}
		if bestIdx < 0 {
			d.mu.Unlock()
			return nil
		}
		cand := d.entries[bestIdx]
		data, err := os.ReadFile(cand.file)
		if err != nil {
			d.removeAtLocked(bestIdx)
			d.mu.Unlock()
			st.stats.DiskErrors++
			continue
		}
		snap, err := DecodeKVPageSnapshotSlab(data, exp)
		if err != nil || len(snap.Tokens) != len(cand.tokens) || !hasTokenPrefix(snap.Tokens, cand.tokens) {
			d.removeAtLocked(bestIdx)
			d.mu.Unlock()
			st.stats.DiskErrors++
			continue
		}
		snap.Tenant = tenant
		d.removeAtLocked(bestIdx)
		d.mu.Unlock()

		ramBytes := snap.Bytes()
		st.tick++
		promoted := &KVPageSnapshotEntry{
			Tenant:   tenant,
			Layout:   snap.Layout,
			Tokens:   snap.Tokens,
			Snapshot: snap,
			Bytes:    ramBytes,
			Used:     st.tick,
		}
		if ramBytes <= st.capBytes {
			st.putEntry(promoted)
			st.evictRAMToCap()
		}
		st.stats.Hits++
		st.stats.DiskHits++
		st.stats.HitTokens += uint64(len(promoted.Tokens))
		return promoted
	}
}

func (s *KVPageSnapshotStore) CapBytes() int64 {
	if s == nil {
		return 0
	}
	return s.capBytes
}

func (s *KVPageSnapshotStore) String() string {
	if s == nil {
		return "<nil>"
	}
	return fmt.Sprintf("KVPageSnapshotStore(entries=%d held=%d/%d)", s.count, s.held, s.capBytes)
}
