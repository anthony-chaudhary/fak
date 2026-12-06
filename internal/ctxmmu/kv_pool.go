package ctxmmu

import (
	"errors"
	"fmt"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/blobfs"
	"github.com/anthony-chaudhary/fak/internal/kvbudget"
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

	BytesPerFP8  = 1
	BytesPerFP32 = 4

	DefaultTokensPerPage    = 16
	DefaultKVPoolPages      = 1024
	DefaultKVNumLayers      = 32
	DefaultGQAHeads         = 8
	DefaultGQAHeadDim       = 128
	DefaultMLAKVLoraRank    = 512
	DefaultMLAQKRopeHeadDim = 64
)

// BytesPerElement returns the byte width of the KV data type.
func (d KVDType) BytesPerElement() int {
	switch d {
	case KVDTypeFP32:
		return BytesPerFP32
	case KVDTypeFP16, KVDTypeBF16:
		return BytesPerF16
	case KVDTypeFP8:
		return BytesPerFP8
	default:
		return BytesPerF16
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

func KVPoolConfigFromShape(shape kvbudget.Shape) KVPoolConfig {
	cfg := KVPoolConfig{
		TokensPerPage: DefaultTokensPerPage,
		TotalPages:    DefaultKVPoolPages,
		NumLayers:     shape.Layers,
		DType:         KVDTypeFP16,
	}
	if shape.Kind == kvbudget.MLA && (shape.KVLoraRank > 0 || shape.QKRopeHeadDim > 0) {
		cfg.Topology = KVTopologyMLA
		cfg.KVLoraRank = shape.KVLoraRank
		cfg.QKRopeHeadDim = shape.QKRopeHeadDim
		return cfg.withDefaults()
	}
	cfg.Topology = KVTopologyGQA
	cfg.NumKVHeads = shape.NumKVHeads
	cfg.HeadDim = shape.HeadDim
	return cfg.withDefaults()
}

func (cfg KVPoolConfig) withDefaults() KVPoolConfig {
	if cfg.TokensPerPage <= 0 {
		cfg.TokensPerPage = DefaultTokensPerPage
	}
	if cfg.TotalPages <= 0 {
		cfg.TotalPages = DefaultKVPoolPages
	}
	if cfg.NumLayers <= 0 {
		cfg.NumLayers = DefaultKVNumLayers
	}
	if cfg.DType == "" {
		cfg.DType = KVDTypeFP16
	}
	if cfg.Topology == "" {
		cfg.Topology = KVTopologyGQA
	}
	if cfg.Topology == KVTopologyMLA {
		if cfg.KVLoraRank <= 0 {
			cfg.KVLoraRank = DefaultMLAKVLoraRank
		}
		if cfg.QKRopeHeadDim <= 0 {
			cfg.QKRopeHeadDim = DefaultMLAQKRopeHeadDim
		}
		return cfg
	}
	if cfg.NumKVHeads <= 0 {
		cfg.NumKVHeads = DefaultGQAHeads
	}
	if cfg.HeadDim <= 0 {
		cfg.HeadDim = DefaultGQAHeadDim
	}
	return cfg
}

// PageBytes calculates the byte footprint of a physical page according to attention geometry:
// - For GQA: TokensPerPage * NumLayers * 2 * NumKVHeads * HeadDim * DTypeBytes
// - For MLA: TokensPerPage * NumLayers * (KVLoraRank + QKRopeHeadDim) * DTypeBytes
func (cfg KVPoolConfig) PageBytes() int {
	resolved := cfg.withDefaults()
	dBytes := cfg.DType.BytesPerElement()
	if resolved.Topology == KVTopologyMLA {
		return resolved.TokensPerPage * resolved.NumLayers * (resolved.KVLoraRank + resolved.QKRopeHeadDim) * dBytes
	}
	return resolved.TokensPerPage * resolved.NumLayers * 2 * resolved.NumKVHeads * resolved.HeadDim * dBytes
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
	cfg = cfg.withDefaults()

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

func (p *KVPool) PhysicalBlocksAllocated() int {
	if p == nil || p.allocator == nil {
		return 0
	}
	return p.allocator.AllocatedCount()
}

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

func (p *KVPool) DuplicatePhysicalPagesAllocated() int {
	return 0
}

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
		tokensPerPage = DefaultTokensPerPage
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

func (p *KVPool) Allocator() *PhysicalBlockAllocator {
	if p == nil {
		return nil
	}
	return p.allocator
}

func (p *KVPool) Config() KVPoolConfig {
	if p == nil {
		return KVPoolConfig{}
	}
	return p.cfg
}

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
		defaultKVPool, _ = NewKVPool(KVPoolConfig{TotalPages: DefaultKVPoolPages})
	}
	return defaultKVPool
}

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
			c = KVPoolConfig{TotalPages: DefaultKVPoolPages}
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
