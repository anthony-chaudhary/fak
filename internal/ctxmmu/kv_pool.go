package ctxmmu

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"sort"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/blobfs"
)

// Typed errors for KV pool and sequence operations.
var (
	// ErrSequenceNotFound is returned when a sequence ID cannot be located in the pool.
	ErrSequenceNotFound = errors.New("ctxmmu: sequence not found")

	// ErrSequenceExists is returned when attempting to create or fork a sequence ID that already exists.
	ErrSequenceExists = errors.New("ctxmmu: sequence already exists")

	// ErrTokenOutOfBounds is returned when a requested token position exceeds the sequence length.
	ErrTokenOutOfBounds = errors.New("ctxmmu: token position out of bounds")

	// ErrPageNotAllocated is returned when translating or accessing an unallocated page table entry.
	ErrPageNotAllocated = errors.New("ctxmmu: page not allocated")

	// ErrInvalidLayer is returned when a requested layer index is out of bounds [0, NumLayers).
	ErrInvalidLayer = errors.New("ctxmmu: invalid layer index")

	// ErrBlockSwapped is returned when reading or writing directly to a block currently swapped out.
	ErrBlockSwapped = errors.New("ctxmmu: block is currently swapped out")

	// ErrBlockShared is returned when attempting to swap a physical block currently shared across sequences.
	ErrBlockShared = errors.New("ctxmmu: cannot swap shared physical block")

	// ErrSwapNotFound is returned when attempting to swap in page data that was not previously saved.
	ErrSwapNotFound = errors.New("ctxmmu: swapped page data not found")
)

// KVDType represents the numerical precision of KV cache activations.
type KVDType string

const (
	KVDTypeFP32 KVDType = "fp32"
	KVDTypeFP16 KVDType = "fp16"
	KVDTypeBF16 KVDType = "bf16"
	KVDTypeFP8  KVDType = "fp8"
)

// BytesPerElement returns the byte width of the KV data type.
func (d KVDType) BytesPerElement() int {
	switch d {
	case KVDTypeFP32:
		return 4
	case KVDTypeFP16, KVDTypeBF16:
		return 2
	case KVDTypeFP8:
		return 1
	default:
		return 2
	}
}

// KVTopology represents the attention architecture geometry.
type KVTopology string

const (
	KVTopologyGQA KVTopology = "gqa"
	KVTopologyMLA KVTopology = "mla"
)

// KVPoolConfig parameterizes the paged attention KV memory pool.
type KVPoolConfig struct {
	TokensPerPage          int                `json:"tokens_per_page"`
	NumLayers              int                `json:"num_layers"`
	NumKVHeads             int                `json:"num_kv_heads"`     // for GQA/MHA
	HeadDim                int                `json:"head_dim"`         // for GQA/MHA
	KVLoraRank             int                `json:"kv_lora_rank"`     // for MLA (e.g. 512)
	QKRopeHeadDim          int                `json:"qk_rope_head_dim"` // for MLA (e.g. 64)
	DType                  KVDType            `json:"dtype"`
	Topology               KVTopology         `json:"topology"`
	TotalPages             int                `json:"total_pages"`
	HiCache                HiCacheTierOptions `json:"hicache,omitempty"`
	DiskStore              *blobfs.Store      `json:"-"`
	EnableTransferChecksum bool               `json:"enable_transfer_checksum,omitempty"`
}

// PageBytes calculates the byte footprint of a physical page according to attention geometry:
// - For GQA: TokensPerPage * NumLayers * 2 * NumKVHeads * HeadDim * DTypeBytes
// - For MLA: TokensPerPage * NumLayers * (KVLoraRank + QKRopeHeadDim) * DTypeBytes
func (cfg KVPoolConfig) PageBytes() int {
	dBytes := cfg.DType.BytesPerElement()
	tokens := cfg.TokensPerPage
	if tokens <= 0 {
		tokens = 16
	}
	layers := cfg.NumLayers
	if layers <= 0 {
		layers = 32
	}

	if cfg.Topology == KVTopologyMLA {
		rank := cfg.KVLoraRank
		if rank <= 0 {
			rank = 512
		}
		ropeDim := cfg.QKRopeHeadDim
		if ropeDim <= 0 {
			ropeDim = 64
		}
		return tokens * layers * (rank + ropeDim) * dBytes
	}

	// GQA (default)
	heads := cfg.NumKVHeads
	if heads <= 0 {
		heads = 8
	}
	dim := cfg.HeadDim
	if dim <= 0 {
		dim = 128
	}
	return tokens * layers * 2 * heads * dim * dBytes
}

// KVSequence represents a logical sequence with paged, non-contiguous physical KV backing.
type KVSequence struct {
	mu           sync.RWMutex
	ID           string
	TokenCount   int
	PageTable    []int // maps logical page index to physical block ID
	PagedKV      bool  // whether paged KV management is active
	swappedPages map[int][]byte
	released     bool
}

// Pages returns a point-in-time copy of the sequence's page table.
func (s *KVSequence) Pages() []int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]int, len(s.PageTable))
	copy(out, s.PageTable)
	return out
}

// Tokens returns the current token count of the sequence.
func (s *KVSequence) Tokens() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.TokenCount
}

// Len returns the current token count of the sequence.
func (s *KVSequence) Len() int {
	return s.Tokens()
}

// KVPool coordinates virtual memory management mapping logical sequence tokens
// to non-contiguous physical pages across multiple concurrent generation streams.
type kvSwapMeta struct {
	seqID       string
	pageIdx     int
	blockID     int
	nvmeDigest  string
	inRAM       bool
	inNVMe      bool
	byteLen     int
	checksum    KVTransferChecksum
	pageIndices []uint64
	dirty       bool
}

type kvSeqPageManifest struct {
	PageIdx     int                `json:"page_idx"`
	BlockID     int                `json:"block_id"`
	NVMeDigest  string             `json:"nvme_digest"`
	ByteLen     int                `json:"byte_len"`
	Swapped     bool               `json:"swapped"`
	PageIndices []uint64           `json:"page_indices"`
	Checksum    KVTransferChecksum `json:"checksum"`
}

type kvSequenceCheckpointManifest struct {
	Version          int                 `json:"version"`
	SeqID            string              `json:"seq_id"`
	TokenCount       int                 `json:"token_count"`
	PagedKV          bool                `json:"paged_kv"`
	Config           KVPoolConfig        `json:"config"`
	Pages            []kvSeqPageManifest `json:"pages"`
	AllPageIndices   []uint64            `json:"all_page_indices"`
	TransferChecksum KVTransferChecksum  `json:"transfer_checksum"`
}

type KVPool struct {
	mu             sync.RWMutex
	cfg            KVPoolConfig
	allocator      *PhysicalBlockAllocator
	sequences      map[string]*KVSequence
	swapMu         sync.Mutex
	swapStore      map[string][]byte
	swapMeta       map[string]*kvSwapMeta
	swapOrder      []string
	swapRAMBytes   int64
	maxHostBytes   int64
	tier           ResolvedHiCacheTier
	diskStore      *blobfs.Store
	enableChecksum bool
	pressureHooks  []func(float64)

	// testHookSequenceResolved coordinates deterministic lifetime-race tests at
	// the boundary between registry lookup and per-sequence locking.
	testHookSequenceResolved func(*KVSequence)
}

// NewKVPool initializes a unified memory KV cache pool with physical block allocator.
func NewKVPool(cfg KVPoolConfig) (*KVPool, error) {
	if cfg.TokensPerPage <= 0 {
		cfg.TokensPerPage = 16
	}
	if cfg.TotalPages <= 0 {
		cfg.TotalPages = 1024
	}
	if cfg.NumLayers <= 0 {
		cfg.NumLayers = 32
	}
	if cfg.DType == "" {
		cfg.DType = KVDTypeFP16
	}
	if cfg.Topology == "" {
		cfg.Topology = KVTopologyGQA
	}
	if cfg.Topology == KVTopologyGQA {
		if cfg.NumKVHeads <= 0 {
			cfg.NumKVHeads = 8
		}
		if cfg.HeadDim <= 0 {
			cfg.HeadDim = 128
		}
	} else if cfg.Topology == KVTopologyMLA {
		if cfg.KVLoraRank <= 0 {
			cfg.KVLoraRank = 512
		}
		if cfg.QKRopeHeadDim <= 0 {
			cfg.QKRopeHeadDim = 64
		}
	}

	pageBytes := cfg.PageBytes()
	if pageBytes <= 0 {
		return nil, errors.New("ctxmmu: invalid page size calculation")
	}

	tier, err := ResolveHiCacheTier(cfg.HiCache)
	if err != nil {
		return nil, err
	}
	deviceBytes := int64(cfg.TotalPages) * int64(pageBytes)
	hostMaxBytes, err := tier.HostPoolBytes(deviceBytes)
	if err != nil {
		return nil, err
	}

	alloc := NewPhysicalBlockAllocator(cfg.TotalPages, pageBytes)

	return &KVPool{
		cfg:            cfg,
		allocator:      alloc,
		sequences:      make(map[string]*KVSequence),
		swapStore:      make(map[string][]byte),
		swapMeta:       make(map[string]*kvSwapMeta),
		tier:           tier,
		maxHostBytes:   hostMaxBytes,
		diskStore:      cfg.DiskStore,
		enableChecksum: cfg.EnableTransferChecksum,
		pressureHooks:  nil,
	}, nil
}

// CreateSequence registers a new logical KV sequence in the pool.
func (p *KVPool) CreateSequence(seqID string) (*KVSequence, error) {
	if seqID == "" {
		return nil, ErrEmptyStreamID
	}

	p.mu.Lock()
	defer p.mu.Unlock()

	if _, exists := p.sequences[seqID]; exists {
		return nil, ErrSequenceExists
	}

	seq := &KVSequence{
		ID:           seqID,
		TokenCount:   0,
		PageTable:    make([]int, 0),
		PagedKV:      true,
		swappedPages: make(map[int][]byte),
	}
	p.sequences[seqID] = seq
	return seq, nil
}

// GetSequence looks up an existing KV sequence by ID.
func (p *KVPool) GetSequence(seqID string) (*KVSequence, bool) {
	if seqID == "" {
		return nil, false
	}
	p.mu.RLock()
	defer p.mu.RUnlock()
	seq, ok := p.sequences[seqID]
	return seq, ok
}

// resolveSequence returns the sequence incarnation currently registered for
// seqID. Callers must check released after taking the sequence lock: release
// can retire this incarnation between the registry lookup and that lock.
func (p *KVPool) resolveSequence(seqID string) (*KVSequence, bool) {
	p.mu.RLock()
	seq, ok := p.sequences[seqID]
	p.mu.RUnlock()
	if ok && p.testHookSequenceResolved != nil {
		p.testHookSequenceResolved(seq)
	}
	return seq, ok
}

// ReleaseSequence removes a sequence and releases its physical pages back to the allocator.
func (p *KVPool) ReleaseSequence(seqID string) error {
	if seqID == "" {
		return ErrEmptyStreamID
	}

	p.mu.Lock()
	defer p.mu.Unlock()

	seq, ok := p.sequences[seqID]
	if !ok {
		return ErrSequenceNotFound
	}

	// Keep registry publication serialized through complete retirement. This
	// prevents a replacement using the same ID from observing old swap keys or
	// competing with reclamation of the old incarnation's physical pages.
	seq.mu.Lock()
	defer seq.mu.Unlock()

	delete(p.sequences, seqID)
	seq.released = true

	// Clean up any swapped entries for this sequence
	prefix := seqID + ":"
	p.swapMu.Lock()
	for k, data := range p.swapStore {
		if len(k) >= len(prefix) && k[:len(prefix)] == prefix {
			p.swapRAMBytes -= int64(len(data))
			delete(p.swapStore, k)
		}
	}
	for k := range p.swapMeta {
		if len(k) >= len(prefix) && k[:len(prefix)] == prefix {
			delete(p.swapMeta, k)
		}
	}
	if p.swapRAMBytes < 0 {
		p.swapRAMBytes = 0
	}
	p.pruneSwapOrderLocked()
	p.swapMu.Unlock()

	for _, blockID := range seq.PageTable {
		if blockID >= 0 {
			if block, err := p.allocator.GetBlock(blockID); err == nil {
				if block.Release() <= 0 {
					p.allocator.Free(blockID)
				}
			}
		}
	}
	seq.PageTable = nil
	seq.TokenCount = 0
	return nil
}

// AppendTokens allocates physical pages on demand for additional tokens. If appending to
// a shared page with refCount > 1, it executes Copy-on-Write so only diverging pages are copied.
func (p *KVPool) AppendTokens(seqID string, count int) error {
	if count < 0 {
		return ErrInvalidTokens
	}
	if count == 0 {
		return nil
	}

	seq, ok := p.resolveSequence(seqID)
	if !ok {
		return ErrSequenceNotFound
	}

	seq.mu.Lock()
	defer seq.mu.Unlock()
	if seq.released {
		return ErrSequenceNotFound
	}

	oldTokens := seq.TokenCount
	newTokens := oldTokens + count
	tokensPerPage := p.cfg.TokensPerPage

	// 1. If oldTokens > 0 and the last page is partially filled, check if it was shared.
	if oldTokens > 0 && (oldTokens%tokensPerPage != 0) && len(seq.PageTable) > 0 {
		lastPageIdx := (oldTokens - 1) / tokensPerPage
		if lastPageIdx < len(seq.PageTable) {
			lastBlockID := seq.PageTable[lastPageIdx]
			if lastBlockID >= 0 {
				block, err := p.allocator.GetBlock(lastBlockID)
				if err == nil && block.RefCount() > 1 {
					// CoW: copy the shared block so this sequence has its own divergent copy
					newBlock, err := p.allocator.Allocate()
					if err != nil {
						return err
					}
					copy(newBlock.Data, block.Data)
					newBlock.Touch()
					seq.PageTable[lastPageIdx] = newBlock.ID
					if block.Release() <= 0 {
						p.allocator.Free(lastBlockID)
					}
				}
			}
		}
	}

	// 2. Calculate how many total pages are needed
	neededPages := (newTokens + tokensPerPage - 1) / tokensPerPage
	currentPages := len(seq.PageTable)

	if neededPages > currentPages {
		newBlocksAllocated := make([]int, 0, neededPages-currentPages)
		for i := currentPages; i < neededPages; i++ {
			b, err := p.allocator.Allocate()
			if err != nil {
				// Rollback allocated blocks on failure
				for _, bID := range newBlocksAllocated {
					p.allocator.Free(bID)
				}
				return err
			}
			newBlocksAllocated = append(newBlocksAllocated, b.ID)
		}
		seq.PageTable = append(seq.PageTable, newBlocksAllocated...)
	}

	seq.TokenCount = newTokens
	return nil
}

// Translate maps a logical sequence token position to its backing physical block ID and page offset.
func (p *KVPool) Translate(seqID string, tokenPos int) (blockID int, pageOffset int, err error) {
	if tokenPos < 0 {
		return -1, -1, ErrTokenOutOfBounds
	}
	seq, ok := p.resolveSequence(seqID)
	if !ok {
		return -1, -1, ErrSequenceNotFound
	}

	seq.mu.RLock()
	defer seq.mu.RUnlock()
	if seq.released {
		return -1, -1, ErrSequenceNotFound
	}

	if tokenPos >= seq.TokenCount {
		return -1, -1, ErrTokenOutOfBounds
	}

	tokensPerPage := p.cfg.TokensPerPage
	pageIdx := tokenPos / tokensPerPage
	pageOffset = tokenPos % tokensPerPage

	if pageIdx >= len(seq.PageTable) {
		return -1, -1, ErrPageNotAllocated
	}

	blockID = seq.PageTable[pageIdx]
	return blockID, pageOffset, nil
}

// WriteTokenKV writes Key and Value data for a specific sequence token at a given layer.
// If the physical block backing the token is shared (refCount > 1), Copy-on-Write is performed.
func (p *KVPool) WriteTokenKV(seqID string, tokenPos int, layer int, keyData, valData []byte) error {
	if layer < 0 || layer >= p.cfg.NumLayers {
		return ErrInvalidLayer
	}

	seq, ok := p.resolveSequence(seqID)
	if !ok {
		return ErrSequenceNotFound
	}

	seq.mu.Lock()
	defer seq.mu.Unlock()
	if seq.released {
		return ErrSequenceNotFound
	}

	if tokenPos < 0 || tokenPos >= seq.TokenCount {
		return ErrTokenOutOfBounds
	}

	tokensPerPage := p.cfg.TokensPerPage
	pageIdx := tokenPos / tokensPerPage
	pageOffset := tokenPos % tokensPerPage

	if pageIdx >= len(seq.PageTable) {
		return ErrPageNotAllocated
	}

	blockID := seq.PageTable[pageIdx]
	if blockID < 0 {
		if p.isPageSwapped(seqID, pageIdx) {
			return ErrBlockSwapped
		}
		return ErrPageNotAllocated
	}
	block, err := p.allocator.GetBlock(blockID)
	if err != nil {
		return err
	}

	// If block is shared, perform Copy-on-Write
	if block.RefCount() > 1 {
		newBlock, err := p.allocator.Allocate()
		if err != nil {
			return err
		}
		copy(newBlock.Data, block.Data)
		newBlock.Touch()
		seq.PageTable[pageIdx] = newBlock.ID
		if block.Release() <= 0 {
			p.allocator.Free(blockID)
		}
		block = newBlock
		blockID = newBlock.ID
	}

	if block.Swapped() {
		return ErrBlockSwapped
	}

	block.Touch()

	dBytes := p.cfg.DType.BytesPerElement()
	if p.cfg.Topology == KVTopologyMLA {
		rankBytes := p.cfg.KVLoraRank * dBytes
		ropeBytes := p.cfg.QKRopeHeadDim * dBytes
		stridePerLayer := rankBytes + ropeBytes
		tokenStride := p.cfg.NumLayers * stridePerLayer
		offset := pageOffset*tokenStride + layer*stridePerLayer

		if len(valData) == 0 && len(keyData) > rankBytes {
			limit := len(keyData)
			if limit > stridePerLayer {
				limit = stridePerLayer
			}
			copy(block.Data[offset:], keyData[:limit])
		} else {
			if len(keyData) > 0 {
				limit := len(keyData)
				if limit > rankBytes {
					limit = rankBytes
				}
				copy(block.Data[offset:], keyData[:limit])
			}
			if len(valData) > 0 {
				limit := len(valData)
				if limit > ropeBytes {
					limit = ropeBytes
				}
				copy(block.Data[offset+rankBytes:], valData[:limit])
			}
		}
	} else {
		// GQA
		kvStride := p.cfg.NumKVHeads * p.cfg.HeadDim * dBytes
		layerStride := 2 * kvStride
		tokenStride := p.cfg.NumLayers * layerStride

		offsetK := pageOffset*tokenStride + layer*layerStride
		offsetV := offsetK + kvStride

		if len(keyData) > 0 {
			limit := len(keyData)
			if limit > kvStride {
				limit = kvStride
			}
			copy(block.Data[offsetK:], keyData[:limit])
		}
		if len(valData) > 0 {
			limit := len(valData)
			if limit > kvStride {
				limit = kvStride
			}
			copy(block.Data[offsetV:], valData[:limit])
		}
	}

	return nil
}

// ReadTokenKV reads Key and Value data for a specific sequence token at a given layer.
func (p *KVPool) ReadTokenKV(seqID string, tokenPos int, layer int) (keyData, valData []byte, err error) {
	if layer < 0 || layer >= p.cfg.NumLayers {
		return nil, nil, ErrInvalidLayer
	}

	seq, ok := p.resolveSequence(seqID)
	if !ok {
		return nil, nil, ErrSequenceNotFound
	}

	seq.mu.RLock()
	defer seq.mu.RUnlock()
	if seq.released {
		return nil, nil, ErrSequenceNotFound
	}

	if tokenPos < 0 || tokenPos >= seq.TokenCount {
		return nil, nil, ErrTokenOutOfBounds
	}

	tokensPerPage := p.cfg.TokensPerPage
	pageIdx := tokenPos / tokensPerPage
	pageOffset := tokenPos % tokensPerPage

	if pageIdx >= len(seq.PageTable) {
		return nil, nil, ErrPageNotAllocated
	}

	blockID := seq.PageTable[pageIdx]
	if blockID < 0 {
		if p.isPageSwapped(seqID, pageIdx) {
			return nil, nil, ErrBlockSwapped
		}
		return nil, nil, ErrPageNotAllocated
	}
	block, err := p.allocator.GetBlock(blockID)
	if err != nil {
		return nil, nil, err
	}

	if block.Swapped() {
		return nil, nil, ErrBlockSwapped
	}

	block.Touch()

	dBytes := p.cfg.DType.BytesPerElement()
	if p.cfg.Topology == KVTopologyMLA {
		rankBytes := p.cfg.KVLoraRank * dBytes
		ropeBytes := p.cfg.QKRopeHeadDim * dBytes
		stridePerLayer := rankBytes + ropeBytes
		tokenStride := p.cfg.NumLayers * stridePerLayer
		offset := pageOffset*tokenStride + layer*stridePerLayer

		keyData = make([]byte, rankBytes)
		copy(keyData, block.Data[offset:offset+rankBytes])

		valData = make([]byte, ropeBytes)
		copy(valData, block.Data[offset+rankBytes:offset+stridePerLayer])

		return keyData, valData, nil
	}

	// GQA
	kvStride := p.cfg.NumKVHeads * p.cfg.HeadDim * dBytes
	layerStride := 2 * kvStride
	tokenStride := p.cfg.NumLayers * layerStride

	offsetK := pageOffset*tokenStride + layer*layerStride
	offsetV := offsetK + kvStride

	keyData = make([]byte, kvStride)
	copy(keyData, block.Data[offsetK:offsetK+kvStride])

	valData = make([]byte, kvStride)
	copy(valData, block.Data[offsetV:offsetV+kvStride])

	return keyData, valData, nil
}

// ForkSequence creates a zero-copy CoW child sequence sharing all physical blocks of the parent.
// RefCounts of existing physical blocks are incremented; 0 new physical blocks are allocated.
func (p *KVPool) ForkSequence(parentID, childID string) (*KVSequence, error) {
	if parentID == "" || childID == "" {
		return nil, ErrEmptyStreamID
	}

	p.mu.Lock()
	defer p.mu.Unlock()

	parent, ok := p.sequences[parentID]
	if !ok {
		return nil, ErrSequenceNotFound
	}
	if _, exists := p.sequences[childID]; exists {
		return nil, ErrSequenceExists
	}

	parent.mu.RLock()
	defer parent.mu.RUnlock()
	if parent.released {
		return nil, ErrSequenceNotFound
	}

	pageCount := len(parent.PageTable)
	childPageTable := make([]int, pageCount)
	var swappedClones []int
	for i, bID := range parent.PageTable {
		if bID < 0 {
			childPageTable[i] = -1
			swappedClones = append(swappedClones, i)
			continue
		}
		if err := p.allocator.Retain(bID); err != nil {
			// Rollback retained blocks on error
			for j := 0; j < i; j++ {
				if childPageTable[j] >= 0 {
					if b, getErr := p.allocator.GetBlock(childPageTable[j]); getErr == nil {
						b.Release()
					}
				}
			}
			return nil, err
		}
		if blk, getErr := p.allocator.GetBlock(bID); getErr == nil && blk.Swapped() {
			swappedClones = append(swappedClones, i)
		}
		childPageTable[i] = bID
	}

	if len(swappedClones) > 0 {
		p.swapMu.Lock()
		for _, pageIdx := range swappedClones {
			parentKey := fmt.Sprintf("%s:%d", parentID, pageIdx)
			childKey := fmt.Sprintf("%s:%d", childID, pageIdx)
			if ramData, ok := p.swapStore[parentKey]; ok {
				cp := make([]byte, len(ramData))
				copy(cp, ramData)
				p.swapStore[childKey] = cp
				p.swapRAMBytes += int64(len(cp))
			}
			if pm, ok := p.swapMeta[parentKey]; ok && pm != nil {
				cloneMeta := *pm
				cloneMeta.seqID = childID
				cloneMeta.pageIndices = append([]uint64(nil), pm.pageIndices...)
				p.swapMeta[childKey] = &cloneMeta
				p.swapOrder = append(p.swapOrder, childKey)
			}
		}
		p.swapMu.Unlock()
	}

	child := &KVSequence{
		ID:           childID,
		TokenCount:   parent.TokenCount,
		PageTable:    childPageTable,
		PagedKV:      parent.PagedKV,
		swappedPages: make(map[int][]byte),
	}
	p.sequences[childID] = child
	return child, nil
}

// RegisterPressureHook registers a callback for memory pressure notifications.
func (p *KVPool) RegisterPressureHook(hook func(pressure float64)) {
	if hook == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.pressureHooks = append(p.pressureHooks, hook)
}

// TriggerPressure dispatches a memory pressure notification to all registered hooks.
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

// SetDiskStore binds a single-node NVMe blobfs store to the pool.
func (p *KVPool) SetDiskStore(store *blobfs.Store) {
	if p == nil {
		return
	}
	p.swapMu.Lock()
	p.diskStore = store
	p.cfg.DiskStore = store
	p.swapMu.Unlock()
}

// DiskStore returns the bound blobfs store, or nil if none is attached.
func (p *KVPool) DiskStore() *blobfs.Store {
	if p == nil {
		return nil
	}
	p.swapMu.Lock()
	s := p.diskStore
	p.swapMu.Unlock()
	return s
}

// Tier returns the resolved HiCache host tier policy for this pool.
func (p *KVPool) Tier() ResolvedHiCacheTier {
	if p == nil {
		return ResolvedHiCacheTier{}
	}
	return p.tier
}

// HostMaxBytes returns the resolved HiCache host RAM pool byte limit.
func (p *KVPool) HostMaxBytes() int64 {
	if p == nil {
		return 0
	}
	return p.maxHostBytes
}

// SwapRAMBytes returns the current byte footprint of KV swap pages held in host RAM.
func (p *KVPool) SwapRAMBytes() int64 {
	if p == nil {
		return 0
	}
	p.swapMu.Lock()
	b := p.swapRAMBytes
	p.swapMu.Unlock()
	return b
}

// SwapNVMeCount returns the number of sequence pages backed on blobfs NVMe.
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

// SwapBlock swaps out a sequence's physical page to the host swap tier (and NVMe per HiCache policy)
// and marks the GPU block swapped.
func (p *KVPool) SwapBlock(seqID string, pageIdx int) error {
	seq, ok := p.resolveSequence(seqID)
	if !ok {
		return ErrSequenceNotFound
	}
	return p.swapBlockMode(seqID, seq, pageIdx, -1, false)
}

// SpillBlock swaps out a sequence's physical page to host RAM / NVMe blobfs and frees the GPU
// physical block from the allocator, setting PageTable[pageIdx] = -1 for demand SwapInBlock.
func (p *KVPool) SpillBlock(seqID string, pageIdx int) error {
	seq, ok := p.resolveSequence(seqID)
	if !ok {
		return ErrSequenceNotFound
	}
	return p.swapBlockMode(seqID, seq, pageIdx, -1, true)
}

// swapBlock swaps a page from one exact sequence incarnation. expectedBlockID
// is used by eviction snapshots to avoid applying an old candidate to a page
// that has since been replaced by copy-on-write.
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

// EvictHostToNVMe spills oldest host-RAM swap entries to the attached blobfs store until
// host RAM swap usage is at or below maxRAMBytes (0 = evict all RAM swap entries to NVMe).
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

// FlushSwapToNVMe persists all dirty host-RAM swap pages (e.g. write_back policy) to blobfs.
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

// SwapInBlock restores a previously swapped-out page from host RAM or blobfs NVMe,
// verifying SHA-256 and KVTransferChecksum integrity before returning to GPU VRAM (fail closed).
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

// SaveSequenceCheckpoint persists all resident and swapped KV pages of seqID to blobfs along
// with a KVTransferChecksum-protected manifest, returning the manifest SHA-256 digest.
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

// RecoverSequenceFromNVMe restores a checkpointed sequence from blobfs, verifying SHA-256 and
// KVTransferChecksum integrity (fail closed on tampering). When keepSwapped is true, pages start
// cold-backed on NVMe (PageTable[i] = -1) until demand SwapInBlock faults them back.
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

// CorruptSwapChecksumForTest tampers with stored swap checksum metadata for adversarial
// fail-closed testing.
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

// SwappedNVMeDigest returns the hex SHA-256 digest of a swapped page stored in NVMe blobfs.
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

// EvictLRU reclaims up to targetBlocks physical blocks under memory pressure.
// It first recycles unreferenced allocator blocks, then swaps out active resident pages in LRU order.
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

// PhysicalBlocksAllocated returns the count of physical blocks currently claimed in DRAM.
func (p *KVPool) PhysicalBlocksAllocated() int {
	if p == nil || p.allocator == nil {
		return 0
	}
	return p.allocator.AllocatedCount()
}

// LogicalTokensAllocated returns the total number of logical tokens managed across all sequences.
func (p *KVPool) LogicalTokensAllocated() int {
	if p == nil {
		return 0
	}
	p.mu.RLock()
	defer p.mu.RUnlock()
	sum := 0
	for _, s := range p.sequences {
		sum += s.Tokens()
	}
	return sum
}

// DuplicatePhysicalPagesAllocated returns the number of redundant physical pages allocated on fork (always 0).
func (p *KVPool) DuplicatePhysicalPagesAllocated() int {
	return 0
}

// CapacityGainRatio computes the memory capacity expansion ratio over naive static allocation:
// baseline tokens / actual physical tokens.
func (p *KVPool) CapacityGainRatio(maxSeqLen int) float64 {
	if p == nil {
		return 1.0
	}
	p.mu.RLock()
	defer p.mu.RUnlock()

	numSeqs := len(p.sequences)
	if numSeqs == 0 {
		return 1.0
	}

	tokensPerPage := p.cfg.TokensPerPage
	if tokensPerPage <= 0 {
		tokensPerPage = 16
	}

	var baselineTokens int
	if maxSeqLen > 0 {
		baselineTokens = numSeqs * maxSeqLen
	} else {
		for _, s := range p.sequences {
			baselineTokens += s.Tokens()
		}
	}

	if baselineTokens == 0 {
		return 1.0
	}

	physBlocks := p.allocator.AllocatedCount()
	if physBlocks <= 0 {
		return 1.0
	}

	physTokens := physBlocks * tokensPerPage
	return float64(baselineTokens) / float64(physTokens)
}

// Allocator returns the underlying physical block allocator.
func (p *KVPool) Allocator() *PhysicalBlockAllocator {
	if p == nil {
		return nil
	}
	return p.allocator
}

// Config returns the pool configuration.
func (p *KVPool) Config() KVPoolConfig {
	if p == nil {
		return KVPoolConfig{}
	}
	return p.cfg
}

// -----------------------------------------------------------------------------
// MMU Integration
// -----------------------------------------------------------------------------

var (
	defaultKVPoolMu sync.Mutex
	defaultKVPool   *KVPool
	mmuKVPoolMu     sync.Mutex
	mmuKVPools      = make(map[*MMU]*KVPool)
)

func getDefaultKVPool() *KVPool {
	defaultKVPoolMu.Lock()
	defer defaultKVPoolMu.Unlock()
	if defaultKVPool == nil {
		defaultKVPool, _ = NewKVPool(KVPoolConfig{TotalPages: 1024})
	}
	return defaultKVPool
}

// KVPool returns a KVPool instance associated with this MMU.
func (m *MMU) KVPool(cfg ...KVPoolConfig) *KVPool {
	if m == nil {
		if len(cfg) > 0 {
			p, _ := NewKVPool(cfg[0])
			return p
		}
		return getDefaultKVPool()
	}
	mmuKVPoolMu.Lock()
	defer mmuKVPoolMu.Unlock()
	p := mmuKVPools[m]
	if p == nil || len(cfg) > 0 {
		var c KVPoolConfig
		if len(cfg) > 0 {
			c = cfg[0]
		} else {
			c = KVPoolConfig{TotalPages: 1024}
		}
		if c.DiskStore == nil {
			c.DiskStore = m.DiskStore()
		}
		newP, err := NewKVPool(c)
		if err == nil {
			p = newP
			mmuKVPools[m] = p
		}
	}
	return p
}
