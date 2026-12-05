package ctxmmu

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"sort"

	"github.com/anthony-chaudhary/fak/internal/blobfs"
)

func (p *KVPool) RegisterPressureHook(hook func(pressure float64)) {
	if hook == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.pressureHooks = append(p.pressureHooks, hook)
}

func (p *KVPool) TriggerPressure(pressure float64) {
	p.mu.RLock()
	hooks := make([]func(float64), len(p.pressureHooks))
	copy(hooks, p.pressureHooks)
	p.mu.RUnlock()

	for _, h := range hooks {
		if h != nil {
			h(pressure)
		}
	}
}

func (p *KVPool) SetDiskStore(store *blobfs.Store) {
	if p == nil {
		return
	}
	p.swapMu.Lock()
	p.diskStore = store
	p.cfg.DiskStore = store
	p.swapMu.Unlock()
}

func (p *KVPool) DiskStore() *blobfs.Store {
	if p == nil {
		return nil
	}
	p.swapMu.Lock()
	s := p.diskStore
	p.swapMu.Unlock()
	return s
}

func (p *KVPool) Tier() ResolvedHiCacheTier {
	if p == nil {
		return ResolvedHiCacheTier{}
	}
	return p.tier
}

func (p *KVPool) HostMaxBytes() int64 {
	if p == nil {
		return 0
	}
	return p.maxHostBytes
}

func (p *KVPool) SwapRAMBytes() int64 {
	if p == nil {
		return 0
	}
	p.swapMu.Lock()
	b := p.swapRAMBytes
	p.swapMu.Unlock()
	return b
}

func (p *KVPool) SwapNVMeCount() int {
	if p == nil {
		return 0
	}
	p.swapMu.Lock()
	n := 0
	for _, m := range p.swapMeta {
		if m != nil && m.inNVMe {
			n++
		}
	}
	p.swapMu.Unlock()
	return n
}

func (p *KVPool) isPageSwapped(seqID string, pageIdx int) bool {
	key := fmt.Sprintf("%s:%d", seqID, pageIdx)
	p.swapMu.Lock()
	_, inRAM := p.swapStore[key]
	meta, hasMeta := p.swapMeta[key]
	p.swapMu.Unlock()
	return inRAM || (hasMeta && meta != nil && (meta.inRAM || meta.inNVMe))
}

func (p *KVPool) SwapBlock(seqID string, pageIdx int) error {
	seq, ok := p.resolveSequence(seqID)
	if !ok {
		return ErrSequenceNotFound
	}
	return p.swapBlockMode(seqID, seq, pageIdx, -1, false)
}

func (p *KVPool) SpillBlock(seqID string, pageIdx int) error {
	seq, ok := p.resolveSequence(seqID)
	if !ok {
		return ErrSequenceNotFound
	}
	return p.swapBlockMode(seqID, seq, pageIdx, -1, true)
}

// expectedBlockID prevents eviction snapshots from swapping a page replaced by copy-on-write.
func (p *KVPool) swapBlock(seqID string, seq *KVSequence, pageIdx, expectedBlockID int) error {
	return p.swapBlockMode(seqID, seq, pageIdx, expectedBlockID, false)
}

func (p *KVPool) shouldWriteThroughNVMe(pageIdx int) bool {
	if p.tier.Mode == HiCacheHostModeBufferOnly {
		return true
	}
	switch p.tier.WritePolicy {
	case HiCacheWriteBack:
		return false
	case HiCacheWriteThroughSelective:
		return pageIdx == 0
	default:
		return true
	}
}

func (p *KVPool) pruneSwapOrderLocked() {
	n := 0
	for _, k := range p.swapOrder {
		_, inStore := p.swapStore[k]
		_, inMeta := p.swapMeta[k]
		if !inStore && !inMeta {
			continue
		}
		p.swapOrder[n] = k
		n++
	}
	clear(p.swapOrder[n:])
	if n == 0 && cap(p.swapOrder) > 64 {
		p.swapOrder = nil
		return
	}
	p.swapOrder = p.swapOrder[:n]
}

func (p *KVPool) rollbackSwapBlockLocked(key string, prevData []byte, hadPrevData bool, prevMeta *kvSwapMeta, hadPrevMeta bool) {
	if !hadPrevData && !hadPrevMeta {
		if cur, ok := p.swapStore[key]; ok {
			p.swapRAMBytes -= int64(len(cur))
			delete(p.swapStore, key)
		}
		delete(p.swapMeta, key)
	} else if cur, ok := p.swapStore[key]; ok {
		p.swapRAMBytes -= int64(len(cur))
		if hadPrevData {
			p.swapStore[key] = prevData
			p.swapRAMBytes += int64(len(prevData))
		} else {
			delete(p.swapStore, key)
		}
		if hadPrevMeta {
			p.swapMeta[key] = prevMeta
		} else {
			delete(p.swapMeta, key)
		}
	}
	if p.swapRAMBytes < 0 {
		p.swapRAMBytes = 0
	}
	p.pruneSwapOrderLocked()
}

func (p *KVPool) swapBlockMode(seqID string, seq *KVSequence, pageIdx, expectedBlockID int, releaseGPU bool) error {
	seq.mu.Lock()
	defer seq.mu.Unlock()
	if seq.released {
		return ErrSequenceNotFound
	}

	if pageIdx < 0 || pageIdx >= len(seq.PageTable) {
		return ErrPageNotAllocated
	}

	blockID := seq.PageTable[pageIdx]
	if blockID < 0 {
		return nil
	}
	if expectedBlockID >= 0 && blockID != expectedBlockID {
		return ErrPageNotAllocated
	}

	block, err := p.allocator.GetBlock(blockID)
	if err != nil {
		return err
	}

	if block.RefCount() > 1 {
		return ErrBlockShared
	}

	key := fmt.Sprintf("%s:%d", seqID, pageIdx)
	dataCopy := make([]byte, len(block.Data))
	copy(dataCopy, block.Data)
	pageIndices := []uint64{uint64(pageIdx), uint64(blockID), uint64(len(dataCopy))}
	var chk KVTransferChecksum
	if p.enableChecksum {
		chk = NewKVTransferChecksum(pageIndices)
	}

	p.swapMu.Lock()
	prevData, hadPrevData := p.swapStore[key]
	prevMeta, hadPrevMeta := p.swapMeta[key]
	if hadPrevData {
		p.swapRAMBytes -= int64(len(prevData))
	}
	if !hadPrevData && !hadPrevMeta {
		p.swapOrder = append(p.swapOrder, key)
	}
	p.swapStore[key] = dataCopy
	p.swapRAMBytes += int64(len(dataCopy))
	disk := p.diskStore
	p.swapMeta[key] = &kvSwapMeta{
		seqID:       seqID,
		pageIdx:     pageIdx,
		blockID:     blockID,
		inRAM:       true,
		inNVMe:      false,
		byteLen:     len(dataCopy),
		checksum:    chk,
		pageIndices: pageIndices,
		dirty:       true,
	}
	writeThrough := disk != nil && p.shouldWriteThroughNVMe(pageIdx)
	bufferOnly := disk != nil && p.tier.Mode == HiCacheHostModeBufferOnly
	overBudget := disk != nil && p.maxHostBytes > 0 && p.swapRAMBytes > p.maxHostBytes
	p.swapMu.Unlock()

	if writeThrough {
		digest, spillErr := spillToBlobfs(context.Background(), disk, dataCopy, true)
		if spillErr != nil {
			p.swapMu.Lock()
			p.rollbackSwapBlockLocked(key, prevData, hadPrevData, prevMeta, hadPrevMeta)
			p.swapMu.Unlock()
			return spillErr
		}
		p.swapMu.Lock()
		if meta, ok := p.swapMeta[key]; ok && meta != nil {
			meta.nvmeDigest = digest
			meta.inNVMe = true
			meta.dirty = false
			if bufferOnly {
				if cur, exists := p.swapStore[key]; exists {
					p.swapRAMBytes -= int64(len(cur))
					if p.swapRAMBytes < 0 {
						p.swapRAMBytes = 0
					}
					delete(p.swapStore, key)
				}
				meta.inRAM = false
			}
		}
		overBudget = p.maxHostBytes > 0 && p.swapRAMBytes > p.maxHostBytes
		p.swapMu.Unlock()
	}

	if overBudget {
		if _, evErr := p.EvictHostToNVMe(context.Background(), p.maxHostBytes); evErr != nil {
			p.swapMu.Lock()
			p.rollbackSwapBlockLocked(key, prevData, hadPrevData, prevMeta, hadPrevMeta)
			p.swapMu.Unlock()
			return evErr
		}
	}

	block.SetSwapped(true)
	if releaseGPU {
		if block.Release() <= 0 {
			p.allocator.Free(blockID)
		}
		seq.PageTable[pageIdx] = -1
	}
	return nil
}

func (p *KVPool) EvictHostToNVMe(ctx context.Context, maxRAMBytes int64) (int, error) {
	if p == nil {
		return 0, nil
	}
	if ctx == nil {
		ctx = context.Background()
	}
	type evictCand struct {
		key    string
		data   []byte
		inNVMe bool
	}

	p.swapMu.Lock()
	disk := p.diskStore
	if disk == nil {
		p.swapMu.Unlock()
		return 0, ErrSpilloverDiskUnavailable
	}
	if maxRAMBytes < 0 {
		maxRAMBytes = 0
	}
	projected := p.swapRAMBytes
	var cands []evictCand
	for _, k := range p.swapOrder {
		if projected <= maxRAMBytes {
			break
		}
		data, inRAM := p.swapStore[k]
		if !inRAM {
			continue
		}
		meta := p.swapMeta[k]
		inNVMe := meta != nil && meta.inNVMe && !meta.dirty
		var cp []byte
		if !inNVMe {
			cp = make([]byte, len(data))
			copy(cp, data)
		}
		cands = append(cands, evictCand{key: k, data: cp, inNVMe: inNVMe})
		projected -= int64(len(data))
	}
	p.swapMu.Unlock()

	evicted := 0
	for _, cand := range cands {
		var digest string
		if !cand.inNVMe {
			var err error
			digest, err = spillToBlobfs(ctx, disk, cand.data, true)
			if err != nil {
				return evicted, err
			}
		}
		p.swapMu.Lock()
		if meta, ok := p.swapMeta[cand.key]; ok && meta != nil {
			if digest != "" {
				meta.nvmeDigest = digest
				meta.inNVMe = true
				meta.dirty = false
			}
			meta.inRAM = false
		}
		if data, exists := p.swapStore[cand.key]; exists {
			p.swapRAMBytes -= int64(len(data))
			if p.swapRAMBytes < 0 {
				p.swapRAMBytes = 0
			}
			delete(p.swapStore, cand.key)
			evicted++
		}
		p.swapMu.Unlock()
	}
	return evicted, nil
}

func (p *KVPool) FlushSwapToNVMe(ctx context.Context) (int, error) {
	if p == nil {
		return 0, nil
	}
	if ctx == nil {
		ctx = context.Background()
	}
	type flushItem struct {
		key  string
		data []byte
	}
	p.swapMu.Lock()
	disk := p.diskStore
	if disk == nil {
		p.swapMu.Unlock()
		return 0, ErrSpilloverDiskUnavailable
	}
	var items []flushItem
	for _, k := range p.swapOrder {
		meta := p.swapMeta[k]
		if meta == nil || (meta.inNVMe && !meta.dirty) {
			continue
		}
		if data, ok := p.swapStore[k]; ok {
			cp := make([]byte, len(data))
			copy(cp, data)
			items = append(items, flushItem{key: k, data: cp})
		}
	}
	bufferOnly := p.tier.Mode == HiCacheHostModeBufferOnly
	p.swapMu.Unlock()

	flushed := 0
	for _, it := range items {
		digest, err := spillToBlobfs(ctx, disk, it.data, true)
		if err != nil {
			return flushed, err
		}
		p.swapMu.Lock()
		if meta, ok := p.swapMeta[it.key]; ok && meta != nil {
			meta.nvmeDigest = digest
			meta.inNVMe = true
			meta.dirty = false
			if bufferOnly {
				if data, exists := p.swapStore[it.key]; exists {
					p.swapRAMBytes -= int64(len(data))
					if p.swapRAMBytes < 0 {
						p.swapRAMBytes = 0
					}
					delete(p.swapStore, it.key)
				}
				meta.inRAM = false
			}
		}
		p.swapMu.Unlock()
		flushed++
	}
	return flushed, nil
}

func (p *KVPool) SwapInBlock(seqID string, pageIdx int) error {
	seq, ok := p.resolveSequence(seqID)
	if !ok {
		return ErrSequenceNotFound
	}

	seq.mu.Lock()
	defer seq.mu.Unlock()
	if seq.released {
		return ErrSequenceNotFound
	}

	if pageIdx < 0 || pageIdx >= len(seq.PageTable) {
		return ErrPageNotAllocated
	}

	key := fmt.Sprintf("%s:%d", seqID, pageIdx)
	p.swapMu.Lock()
	ramData, hasRAM := p.swapStore[key]
	meta := p.swapMeta[key]
	disk := p.diskStore
	var nvmeDigest string
	var chk KVTransferChecksum
	var pageIndices []uint64
	if meta != nil {
		nvmeDigest = meta.nvmeDigest
		chk = meta.checksum
		pageIndices = append([]uint64(nil), meta.pageIndices...)
	}
	var swappedData []byte
	if hasRAM {
		swappedData = make([]byte, len(ramData))
		copy(swappedData, ramData)
	}
	p.swapMu.Unlock()

	if !hasRAM {
		if disk == nil || nvmeDigest == "" {
			return ErrSwapNotFound
		}
		recovered, err := recoverFromBlobfs(context.Background(), disk, nvmeDigest)
		if err != nil {
			return err
		}
		swappedData = recovered
	}

	if len(pageIndices) == 0 && len(swappedData) > 0 {
		pageIndices = []uint64{uint64(pageIdx), uint64(seq.PageTable[pageIdx]), uint64(len(swappedData))}
	}
	if err := chk.Verify(pageIndices); err != nil {
		return err
	}
	if nvmeDigest != "" && isHex64(cleanDigest(nvmeDigest)) {
		if err := verifyPayloadSHA256(nvmeDigest, swappedData); err != nil {
			return err
		}
	}

	blockID := seq.PageTable[pageIdx]
	var block *PhysicalBlock
	if blockID >= 0 {
		var err error
		block, err = p.allocator.GetBlock(blockID)
		if err != nil {
			block = nil
		}
	}
	if block == nil {
		newBlock, allocErr := p.allocator.Allocate()
		if allocErr != nil {
			return allocErr
		}
		copy(newBlock.Data, swappedData)
		newBlock.SetSwapped(false)
		newBlock.Touch()
		seq.PageTable[pageIdx] = newBlock.ID
	} else {
		copy(block.Data, swappedData)
		block.SetSwapped(false)
		block.Touch()
	}

	p.swapMu.Lock()
	if cur, ok := p.swapStore[key]; ok {
		p.swapRAMBytes -= int64(len(cur))
		if p.swapRAMBytes < 0 {
			p.swapRAMBytes = 0
		}
		delete(p.swapStore, key)
	}
	delete(p.swapMeta, key)
	p.pruneSwapOrderLocked()
	p.swapMu.Unlock()

	return nil
}

func (p *KVPool) SaveSequenceCheckpoint(ctx context.Context, seqID string) (string, error) {
	if p == nil {
		return "", errors.New("ctxmmu: nil KVPool")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	seq, ok := p.resolveSequence(seqID)
	if !ok {
		return "", ErrSequenceNotFound
	}
	seq.mu.RLock()
	defer seq.mu.RUnlock()
	if seq.released {
		return "", ErrSequenceNotFound
	}

	p.swapMu.Lock()
	disk := p.diskStore
	p.swapMu.Unlock()
	if disk == nil {
		return "", ErrSpilloverDiskUnavailable
	}

	manifest := kvSequenceCheckpointManifest{
		Version:    1,
		SeqID:      seqID,
		TokenCount: seq.TokenCount,
		PagedKV:    seq.PagedKV,
		Config: KVPoolConfig{
			TokensPerPage:          p.cfg.TokensPerPage,
			NumLayers:              p.cfg.NumLayers,
			NumKVHeads:             p.cfg.NumKVHeads,
			HeadDim:                p.cfg.HeadDim,
			KVLoraRank:             p.cfg.KVLoraRank,
			QKRopeHeadDim:          p.cfg.QKRopeHeadDim,
			DType:                  p.cfg.DType,
			Topology:               p.cfg.Topology,
			TotalPages:             p.cfg.TotalPages,
			HiCache:                p.cfg.HiCache,
			EnableTransferChecksum: true,
		},
		Pages: make([]kvSeqPageManifest, 0, len(seq.PageTable)),
	}
	var allIndices []uint64

	for pageIdx, blockID := range seq.PageTable {
		key := fmt.Sprintf("%s:%d", seqID, pageIdx)
		var digest string
		var byteLen int
		var swapped bool
		var pageIndices []uint64
		var chk KVTransferChecksum

		p.swapMu.Lock()
		ramData, hasRAM := p.swapStore[key]
		meta := p.swapMeta[key]
		if meta != nil {
			digest = meta.nvmeDigest
			byteLen = meta.byteLen
			chk = meta.checksum
			pageIndices = append([]uint64(nil), meta.pageIndices...)
		}
		var body []byte
		if hasRAM {
			body = make([]byte, len(ramData))
			copy(body, ramData)
		}
		p.swapMu.Unlock()

		if len(body) > 0 && digest == "" {
			d, err := spillToBlobfs(ctx, disk, body, true)
			if err != nil {
				return "", err
			}
			digest = d
			byteLen = len(body)
			swapped = true
		} else if digest != "" {
			swapped = true
		} else if blockID >= 0 {
			block, err := p.allocator.GetBlock(blockID)
			if err != nil {
				return "", err
			}
			swapped = block.Swapped()
			d, err := spillToBlobfs(ctx, disk, block.Data, true)
			if err != nil {
				return "", err
			}
			digest = d
			byteLen = len(block.Data)
		} else {
			return "", ErrPageNotAllocated
		}

		if len(pageIndices) == 0 {
			pageIndices = []uint64{uint64(pageIdx), uint64(blockID), uint64(byteLen)}
		}
		if !chk.Enabled() {
			chk = NewKVTransferChecksum(pageIndices)
		}
		allIndices = append(allIndices, pageIndices...)
		manifest.Pages = append(manifest.Pages, kvSeqPageManifest{
			PageIdx:     pageIdx,
			BlockID:     blockID,
			NVMeDigest:  digest,
			ByteLen:     byteLen,
			Swapped:     swapped,
			PageIndices: pageIndices,
			Checksum:    chk,
		})
	}
	manifest.AllPageIndices = allIndices
	manifest.TransferChecksum = NewKVTransferChecksum(allIndices)
	return encodeJSONToBlobfs(ctx, disk, manifest, true)
}

func (p *KVPool) RecoverSequenceFromNVMe(ctx context.Context, store *blobfs.Store, manifestDigest string, keepSwapped bool) (*KVSequence, error) {
	if p == nil {
		return nil, errors.New("ctxmmu: nil KVPool")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if store == nil {
		store = p.DiskStore()
	}
	if store == nil {
		return nil, ErrSpilloverDiskUnavailable
	}

	var manifest kvSequenceCheckpointManifest
	if err := decodeJSONFromBlobfs(ctx, store, manifestDigest, &manifest); err != nil {
		return nil, err
	}
	if err := manifest.TransferChecksum.Verify(manifest.AllPageIndices); err != nil {
		return nil, err
	}
	var recomputed []uint64
	for _, pm := range manifest.Pages {
		idx := []uint64{uint64(pm.PageIdx), uint64(pm.BlockID), uint64(pm.ByteLen)}
		if len(pm.PageIndices) == 3 {
			idx = pm.PageIndices
		}
		if err := pm.Checksum.Verify(idx); err != nil {
			return nil, err
		}
		recomputed = append(recomputed, idx...)
	}
	if err := manifest.TransferChecksum.Verify(recomputed); err != nil {
		return nil, err
	}

	p.SetDiskStore(store)
	p.mu.RLock()
	_, exists := p.sequences[manifest.SeqID]
	p.mu.RUnlock()
	if exists {
		return nil, ErrSequenceExists
	}

	pageTable := make([]int, len(manifest.Pages))
	allocated := make([]int, 0, len(manifest.Pages))
	freeAllocated := func() {
		for _, blockID := range allocated {
			if block, err := p.allocator.GetBlock(blockID); err == nil {
				if block.Release() <= 0 {
					p.allocator.Free(blockID)
				}
			}
		}
	}

	type swapEntry struct {
		key  string
		meta *kvSwapMeta
	}
	var swapEntries []swapEntry

	for i, pm := range manifest.Pages {
		if keepSwapped {
			pageTable[i] = -1
			key := fmt.Sprintf("%s:%d", manifest.SeqID, pm.PageIdx)
			swapEntries = append(swapEntries, swapEntry{
				key: key,
				meta: &kvSwapMeta{
					seqID:       manifest.SeqID,
					pageIdx:     pm.PageIdx,
					blockID:     pm.BlockID,
					nvmeDigest:  pm.NVMeDigest,
					inRAM:       false,
					inNVMe:      true,
					byteLen:     pm.ByteLen,
					checksum:    pm.Checksum,
					pageIndices: append([]uint64(nil), pm.PageIndices...),
					dirty:       false,
				},
			})
			continue
		}
		raw, err := recoverFromBlobfs(ctx, store, pm.NVMeDigest)
		if err != nil {
			freeAllocated()
			return nil, err
		}
		if len(raw) != pm.ByteLen {
			freeAllocated()
			return nil, fmt.Errorf("%w: recovered page %d len %d != manifest %d", ErrCorruptSpillover, pm.PageIdx, len(raw), pm.ByteLen)
		}
		blk, err := p.allocator.Allocate()
		if err != nil {
			freeAllocated()
			return nil, err
		}
		allocated = append(allocated, blk.ID)
		copy(blk.Data, raw)
		blk.SetSwapped(false)
		blk.Touch()
		pageTable[i] = blk.ID
	}

	seq := &KVSequence{
		ID:           manifest.SeqID,
		TokenCount:   manifest.TokenCount,
		PageTable:    pageTable,
		PagedKV:      manifest.PagedKV,
		swappedPages: make(map[int][]byte),
	}

	p.mu.Lock()
	if _, exists := p.sequences[manifest.SeqID]; exists {
		p.mu.Unlock()
		freeAllocated()
		return nil, ErrSequenceExists
	}
	if len(swapEntries) > 0 {
		p.swapMu.Lock()
		for _, entry := range swapEntries {
			p.swapMeta[entry.key] = entry.meta
			p.swapOrder = append(p.swapOrder, entry.key)
		}
		p.swapMu.Unlock()
	}
	p.sequences[manifest.SeqID] = seq
	p.mu.Unlock()

	return seq, nil
}

func (p *KVPool) CorruptSwapChecksumForTest(seqID string, pageIdx int) bool {
	if p == nil {
		return false
	}
	key := fmt.Sprintf("%s:%d", seqID, pageIdx)
	p.swapMu.Lock()
	defer p.swapMu.Unlock()
	meta, ok := p.swapMeta[key]
	if !ok || meta == nil {
		return false
	}
	meta.checksum = NewKVTransferChecksum(append(append([]uint64(nil), meta.pageIndices...), 0xdeadbeef))
	return true
}

func (p *KVPool) SwappedNVMeDigest(seqID string, pageIdx int) string {
	if p == nil {
		return ""
	}
	key := fmt.Sprintf("%s:%d", seqID, pageIdx)
	p.swapMu.Lock()
	defer p.swapMu.Unlock()
	if meta := p.swapMeta[key]; meta != nil && meta.nvmeDigest != "" {
		return meta.nvmeDigest
	}
	if b, ok := p.swapStore[key]; ok && len(b) > 0 {
		sum := sha256.Sum256(b)
		return hex.EncodeToString(sum[:])
	}
	return ""
}

func (p *KVPool) EvictLRU(targetBlocks int) (int, error) {
	if targetBlocks <= 0 {
		return 0, nil
	}

	reclaimed, err := p.allocator.RecycleLRU(targetBlocks)
	if err != nil {
		return 0, err
	}
	if len(reclaimed) >= targetBlocks {
		return len(reclaimed), nil
	}

	evicted := len(reclaimed)

	type pageRef struct {
		seqID      string
		seq        *KVSequence
		pageIdx    int
		blockID    int
		lastAccess int64
	}
	var candidates []pageRef

	p.mu.RLock()
	for sID, seq := range p.sequences {
		seq.mu.RLock()
		for pIdx, bID := range seq.PageTable {
			if bID >= 0 {
				if b, bErr := p.allocator.GetBlock(bID); bErr == nil && !b.Swapped() && b.RefCount() == 1 {
					candidates = append(candidates, pageRef{
						seqID:      sID,
						seq:        seq,
						pageIdx:    pIdx,
						blockID:    bID,
						lastAccess: b.LastAccess(),
					})
				}
			}
		}
		seq.mu.RUnlock()
	}
	p.mu.RUnlock()

	sort.Slice(candidates, func(i, j int) bool {
		if candidates[i].lastAccess != candidates[j].lastAccess {
			return candidates[i].lastAccess < candidates[j].lastAccess
		}
		if candidates[i].seqID != candidates[j].seqID {
			return candidates[i].seqID < candidates[j].seqID
		}
		return candidates[i].pageIdx < candidates[j].pageIdx
	})

	for _, cand := range candidates {
		if evicted >= targetBlocks {
			break
		}
		if swapErr := p.swapBlockMode(cand.seqID, cand.seq, cand.pageIdx, cand.blockID, true); swapErr == nil {
			evicted++
		}
	}

	return evicted, nil
}
