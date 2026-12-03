package quantmatrix

import (
	"fmt"
	"sync"
)

// DMSPagedCacheConfig configures a per-layer resizable paged KV block table.
type DMSPagedCacheConfig struct {
	NumLayers           int
	BlockSize           int
	InitialBlocksPerSeq int
	MaxBlocksPerLayer   int
}

type seqLayerSlot struct {
	blocks     []int
	liveTokens int
}

type layerBlockPool struct {
	freeStack []int
	usedCount int
	seqs      map[int]*seqLayerSlot
}

// DMSPagedBlockTable manages per-layer resizable KV block tables with
// preallocation and eviction-aware fast update.
type DMSPagedBlockTable struct {
	mu  sync.Mutex
	cfg DMSPagedCacheConfig
	// layers[layer] holds the independent physical block pool and sequence mappings.
	layers []*layerBlockPool
}

// NewDMSPagedBlockTable constructs a per-layer paged KV block table.
func NewDMSPagedBlockTable(cfg DMSPagedCacheConfig) (*DMSPagedBlockTable, error) {
	if cfg.NumLayers < 1 {
		return nil, fmt.Errorf("quantmatrix: numLayers must be >= 1, got %d", cfg.NumLayers)
	}
	if cfg.BlockSize < 1 {
		return nil, fmt.Errorf("quantmatrix: blockSize must be >= 1, got %d", cfg.BlockSize)
	}
	if cfg.MaxBlocksPerLayer < 1 {
		return nil, fmt.Errorf("quantmatrix: maxBlocksPerLayer must be >= 1, got %d", cfg.MaxBlocksPerLayer)
	}
	if cfg.InitialBlocksPerSeq < 0 {
		cfg.InitialBlocksPerSeq = 0
	}

	layers := make([]*layerBlockPool, cfg.NumLayers)
	for l := 0; l < cfg.NumLayers; l++ {
		free := make([]int, cfg.MaxBlocksPerLayer)
		for i := 0; i < cfg.MaxBlocksPerLayer; i++ {
			// Pop from end so block IDs allocate 0, 1, 2, ...
			free[i] = cfg.MaxBlocksPerLayer - 1 - i
		}
		layers[l] = &layerBlockPool{
			freeStack: free,
			seqs:      make(map[int]*seqLayerSlot),
		}
	}
	return &DMSPagedBlockTable{
		cfg:    cfg,
		layers: layers,
	}, nil
}

// AllocateSeq registers seqID across all layers and preallocates at least
// max(ceil(numTokens/BlockSize), InitialBlocksPerSeq) blocks per layer.
func (t *DMSPagedBlockTable) AllocateSeq(seqID, numTokens int) error {
	if numTokens < 0 {
		return fmt.Errorf("quantmatrix: numTokens must be >= 0, got %d", numTokens)
	}
	t.mu.Lock()
	defer t.mu.Unlock()

	if _, exists := t.layers[0].seqs[seqID]; exists {
		return fmt.Errorf("quantmatrix: seq %d already allocated", seqID)
	}
	needBlocks := (numTokens + t.cfg.BlockSize - 1) / t.cfg.BlockSize
	if needBlocks < t.cfg.InitialBlocksPerSeq {
		needBlocks = t.cfg.InitialBlocksPerSeq
	}
	for l, pool := range t.layers {
		if len(pool.freeStack) < needBlocks {
			// Roll back previously allocated layers on OOM.
			for prev := 0; prev < l; prev++ {
				t.freeSeqLayerLocked(prev, seqID)
			}
			return fmt.Errorf("quantmatrix: layer %d out of blocks (need %d, free %d)", l, needBlocks, len(pool.freeStack))
		}
		blocks := popBlocksLocked(pool, needBlocks)
		pool.seqs[seqID] = &seqLayerSlot{
			blocks:     blocks,
			liveTokens: numTokens,
		}
	}
	return nil
}

// EnsureCapacity resizes seqID's block table on layer so it can hold totalTokens.
func (t *DMSPagedBlockTable) EnsureCapacity(seqID, layer, totalTokens int) error {
	if totalTokens < 0 {
		return fmt.Errorf("quantmatrix: totalTokens must be >= 0, got %d", totalTokens)
	}
	t.mu.Lock()
	defer t.mu.Unlock()

	pool, slot, err := t.lookupLocked(seqID, layer)
	if err != nil {
		return err
	}
	needBlocks := (totalTokens + t.cfg.BlockSize - 1) / t.cfg.BlockSize
	if needBlocks > len(slot.blocks) {
		add := needBlocks - len(slot.blocks)
		if len(pool.freeStack) < add {
			return fmt.Errorf("quantmatrix: layer %d out of blocks (need %d more, free %d)", layer, add, len(pool.freeStack))
		}
		slot.blocks = append(slot.blocks, popBlocksLocked(pool, add)...)
	}
	slot.liveTokens = totalTokens
	return nil
}

// FastUpdateEvict applies a per-token keepMask for (seqID, layer), compacts the
// live token count, and returns newly emptied tail blocks to the free pool.
func (t *DMSPagedBlockTable) FastUpdateEvict(seqID, layer int, keepMask []bool) (evictedTokens, freedBlocks int, err error) {
	t.mu.Lock()
	defer t.mu.Unlock()

	pool, slot, err := t.lookupLocked(seqID, layer)
	if err != nil {
		return 0, 0, err
	}
	if len(keepMask) != slot.liveTokens {
		return 0, 0, fmt.Errorf("quantmatrix: keepMask len %d != liveTokens %d", len(keepMask), slot.liveTokens)
	}
	kept := 0
	for _, keep := range keepMask {
		if keep {
			kept++
		}
	}
	evictedTokens = slot.liveTokens - kept
	slot.liveTokens = kept

	neededBlocks := (kept + t.cfg.BlockSize - 1) / t.cfg.BlockSize
	if len(slot.blocks) > neededBlocks {
		freedBlocks = len(slot.blocks) - neededBlocks
		for i := neededBlocks; i < len(slot.blocks); i++ {
			pool.freeStack = append(pool.freeStack, slot.blocks[i])
			pool.usedCount--
		}
		slot.blocks = slot.blocks[:neededBlocks]
	}
	return evictedTokens, freedBlocks, nil
}

// FreeSeq releases all blocks held by seqID across every layer.
func (t *DMSPagedBlockTable) FreeSeq(seqID int) error {
	t.mu.Lock()
	defer t.mu.Unlock()

	if _, exists := t.layers[0].seqs[seqID]; !exists {
		return fmt.Errorf("quantmatrix: unknown seq %d", seqID)
	}
	for l := range t.layers {
		t.freeSeqLayerLocked(l, seqID)
	}
	return nil
}

// SeqBlocks returns a copy of the physical block IDs assigned to (seqID, layer).
func (t *DMSPagedBlockTable) SeqBlocks(seqID, layer int) ([]int, int, error) {
	t.mu.Lock()
	defer t.mu.Unlock()

	_, slot, err := t.lookupLocked(seqID, layer)
	if err != nil {
		return nil, 0, err
	}
	cp := make([]int, len(slot.blocks))
	copy(cp, slot.blocks)
	return cp, slot.liveTokens, nil
}

// LayerStats returns used blocks, free blocks, and total live tokens on layer.
func (t *DMSPagedBlockTable) LayerStats(layer int) (usedBlocks, freeBlocks, liveTokens int, err error) {
	t.mu.Lock()
	defer t.mu.Unlock()

	if layer < 0 || layer >= len(t.layers) {
		return 0, 0, 0, fmt.Errorf("quantmatrix: layer %d out of range [0, %d)", layer, len(t.layers))
	}
	pool := t.layers[layer]
	for _, slot := range pool.seqs {
		liveTokens += slot.liveTokens
	}
	return pool.usedCount, len(pool.freeStack), liveTokens, nil
}

func (t *DMSPagedBlockTable) lookupLocked(seqID, layer int) (*layerBlockPool, *seqLayerSlot, error) {
	if layer < 0 || layer >= len(t.layers) {
		return nil, nil, fmt.Errorf("quantmatrix: layer %d out of range [0, %d)", layer, len(t.layers))
	}
	pool := t.layers[layer]
	slot, ok := pool.seqs[seqID]
	if !ok {
		return nil, nil, fmt.Errorf("quantmatrix: unknown seq %d on layer %d", seqID, layer)
	}
	return pool, slot, nil
}

func (t *DMSPagedBlockTable) freeSeqLayerLocked(layer, seqID int) {
	pool := t.layers[layer]
	slot, ok := pool.seqs[seqID]
	if !ok {
		return
	}
	for _, blk := range slot.blocks {
		pool.freeStack = append(pool.freeStack, blk)
		pool.usedCount--
	}
	delete(pool.seqs, seqID)
}

func popBlocksLocked(pool *layerBlockPool, count int) []int {
	out := make([]int, count)
	n := len(pool.freeStack)
	for i := 0; i < count; i++ {
		out[i] = pool.freeStack[n-1-i]
	}
	pool.freeStack = pool.freeStack[:n-count]
	pool.usedCount += count
	return out
}
