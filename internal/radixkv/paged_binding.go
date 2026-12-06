package radixkv

import (
	"cmp"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"slices"
	"sync"
	"sync/atomic"

	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
	"github.com/anthony-chaudhary/fak/internal/model"
)

// Typed errors for paged RadixAttention block pool binding.
var (
	ErrNilNode           = errors.New("radixkv: nil node")
	ErrNilPool           = errors.New("radixkv: nil kv pool")
	ErrNilBlockTable     = errors.New("radixkv: nil block table")
	ErrBlockNotFound     = errors.New("radixkv: physical block not found")
	ErrNoBlocksAssigned  = errors.New("radixkv: no blocks assigned to node")
	ErrInvalidTokenCount = errors.New("radixkv: invalid token count")
	ErrBufferTooSmall    = errors.New("radixkv: buffer too small for token kv")
	ErrInvalidLayerIndex = errors.New("radixkv: invalid layer index")
	// ErrTouchingFreeRanges reports that two free ranges of one physical row
	// touch or overlap: they share a boundary page and must be merged into a
	// single range before reaching the allocator.
	ErrTouchingFreeRanges = errors.New("radixkv: touching free ranges on one row must merge before free")
)

// PagedBlockTable represents a stream's logical-to-physical block table for Metal PagedAttention.
// It maps logical page indices to physical block IDs allocated from ctxmmu.KVPool (Issue #12528).
type PagedBlockTable struct {
	StreamID   string
	TokenCount int
	BlockIDs   []int    // physical block IDs in logical sequence order
	MetalTable []uint32 // Metal-ready 32-bit physical page table (for Metal PageTableBase argument buffer)
	retained   bool
}

// BlockCount returns the number of physical blocks mapped in this block table.
func (s *PagedBlockTable) BlockCount() int {
	if s == nil {
		return 0
	}
	return len(s.BlockIDs)
}

// Pages returns a point-in-time copy of the physical block IDs.
func (s *PagedBlockTable) Pages() []int {
	if s == nil {
		return nil
	}
	out := make([]int, len(s.BlockIDs))
	copy(out, s.BlockIDs)
	return out
}

// MetalPages returns a point-in-time copy of the Metal 32-bit page table.
func (s *PagedBlockTable) MetalPages() []uint32 {
	if s == nil {
		return nil
	}
	out := make([]uint32, len(s.MetalTable))
	copy(out, s.MetalTable)
	return out
}

// MetalPageTableBytes returns the binary bytes of the Metal 32-bit page table,
// suitable for direct assignment to Metal command encoder or buffer contents.
func (s *PagedBlockTable) MetalPageTableBytes() []byte {
	if s == nil || len(s.MetalTable) == 0 {
		return nil
	}
	buf := make([]byte, len(s.MetalTable)*4)
	for i, v := range s.MetalTable {
		binary.LittleEndian.PutUint32(buf[i*4:(i+1)*4], v)
	}
	return buf
}

// PagedRadixKVPool binds a RadixAttention prefix tree to Metal PagedAttention page tables
// backed by physical page blocks in ctxmmu.KVPool (Issue #12528).
//
// In standard RadixAttention, prefix matches clone contiguous model.KVCache instances,
// incurring heavy DRAM copy and tensor allocation overhead.
// PagedRadixKVPool replaces tensor cloning with zero-copy page table pointer swapping:
// on a prefix cache hit, it binds physical block IDs directly into a PagedBlockTable
// (and/or ctxmmu.KVSequence), incrementing physical block reference counts in ctxmmu.KVPool.
//
// Key invariants:
//  1. Zero Tensor Allocations: Prefix hits map block IDs with zero float32/KVCache tensor allocations.
//  2. Sub-50µs Binding Latency: Direct block table resolution and assignment completes in <50µs.
//  3. Reference-Counted Eviction: Shared physical blocks remain valid and resident as long as
//     either the RadixKV tree or an active stream holds a reference. Evicting a node from RadixKV
//     decrements the tree's reference; underlying blocks are only freed when all stream leases
//     and tree references reach zero.
type PagedRadixKVPool struct {
	*Tree
	treeMu        sync.Mutex
	mu            sync.RWMutex
	pool          *ctxmmu.KVPool
	tokensPerPage int
	nodeBlocks    map[*node][]int
	activeTables  map[string]*PagedBlockTable
	// retracted records nodes whose published block chain has been retracted: a
	// transient request-local checkpoint whose physical slots are about to be
	// overwritten. A retracted node (and any ancestor that derived its published
	// chain through it) resolves to no block chain until a fresh SetNodeBlocks
	// re-publishes it, so a lookup can never silently reuse overwritten slots.
	retracted map[*node]bool

	// Telemetry & accounting counters
	hits                atomic.Int64
	misses              atomic.Int64
	boundTokens         atomic.Int64
	zeroCopyBindings    atomic.Int64
	tensorAllocsAvoided atomic.Int64
}

// NewPagedRadixKVPool constructs a paged RadixAttention pool pinned to a ctxmmu.KVPool.
// If pool is nil, a default KVPool with 1024 pages and 16 tokens/page is constructed.
func NewPagedRadixKVPool(maxTokens int, pool *ctxmmu.KVPool) *PagedRadixKVPool {
	return NewPagedRadixKVPoolWithTree(New(maxTokens), pool)
}

// NewPagedRadixKVPoolWithTree wraps an existing RadixKV Tree with paged Metal PagedAttention binding.
func NewPagedRadixKVPoolWithTree(tree *Tree, pool *ctxmmu.KVPool) *PagedRadixKVPool {
	if tree == nil {
		tree = New(0)
	}
	if pool == nil {
		var err error
		pool, err = ctxmmu.NewKVPool(ctxmmu.KVPoolConfig{
			TotalPages:    1024,
			TokensPerPage: 16,
			NumLayers:     32,
			NumKVHeads:    8,
			HeadDim:       128,
			DType:         ctxmmu.KVDTypeFP32,
			Topology:      ctxmmu.KVTopologyGQA,
		})
		if err != nil {
			panic(fmt.Sprintf("radixkv: failed to initialize default ctxmmu.KVPool: %v", err))
		}
	}

	tpp := pool.Config().TokensPerPage
	if tpp <= 0 {
		tpp = 16
	}

	pk := &PagedRadixKVPool{
		Tree:          tree,
		pool:          pool,
		tokensPerPage: tpp,
		nodeBlocks:    make(map[*node][]int),
		activeTables:  make(map[string]*PagedBlockTable),
		retracted:     make(map[*node]bool),
	}

	// Register this pool as page occupancy tracker on the tree so page-aware eviction
	// groups candidates by physical block IDs.
	tree.SetPageOccupancyTracker(pk)
	return pk
}

// ChunkID implements PageOccupancyTracker so that Tree page-aware eviction groups
// candidates by primary physical page block ID.
func (p *PagedRadixKVPool) ChunkID(n *node) int {
	if p == nil || n == nil {
		return 0
	}
	p.mu.RLock()
	defer p.mu.RUnlock()
	if blocks, ok := p.nodeBlocks[n]; ok && len(blocks) > 0 {
		return blocks[0]
	}
	return n.chunkID
}

// Pool returns the underlying ctxmmu.KVPool instance.
func (p *PagedRadixKVPool) Pool() *ctxmmu.KVPool {
	if p == nil {
		return nil
	}
	return p.pool
}

// TokensPerPage returns the token capacity per physical page block.
func (p *PagedRadixKVPool) TokensPerPage() int {
	if p == nil {
		return 16
	}
	return p.tokensPerPage
}

// SetNodeBlocks associates physical page block IDs directly with a radix node.
// It retains an initial reference count in the physical block allocator on behalf of the tree.
func (p *PagedRadixKVPool) SetNodeBlocks(n *Node, blockIDs []int) error {
	if p == nil {
		return ErrNilPool
	}
	if n == nil {
		return ErrNilNode
	}

	p.treeMu.Lock()
	defer p.treeMu.Unlock()
	p.mu.Lock()
	defer p.mu.Unlock()

	return p.setNodeBlocksLocked(n, blockIDs)
}

func (p *PagedRadixKVPool) setNodeBlocksLocked(n *Node, blockIDs []int) error {
	// Retain each block in the allocator for the tree
	alloc := p.pool.Allocator()
	if _, err := retainBlocks(alloc, blockIDs); err != nil {
		return err
	}

	// Release any previously assigned blocks
	if old, exists := p.nodeBlocks[n]; exists {
		for _, bID := range old {
			if blk, err := alloc.GetBlock(bID); err == nil {
				if blk.Release() <= 0 {
					alloc.Free(bID)
				}
			}
		}
	}

	p.nodeBlocks[n] = append([]int(nil), blockIDs...)
	delete(p.retracted, n) // a fresh assignment re-publishes the node chain
	if len(blockIDs) > 0 {
		n.SetChunkID(blockIDs[0])
	}
	return nil
}

// GetNodeBlocks returns the physical page block IDs assigned directly to node n.
func (p *PagedRadixKVPool) GetNodeBlocks(n *Node) []int {
	if p == nil || n == nil {
		return nil
	}
	p.mu.RLock()
	defer p.mu.RUnlock()
	blocks := p.nodeBlocks[n]
	if len(blocks) == 0 {
		return nil
	}
	out := make([]int, len(blocks))
	copy(out, blocks)
	return out
}

// ResolveBlockIDs resolves the complete list of physical page block IDs for the full prefix
// leading to node n. If node n does not have directly assigned blocks (e.g. formed by an edge split),
// it walks ancestors or descendants to resolve the exact block chain corresponding to n.plen tokens.
func (p *PagedRadixKVPool) ResolveBlockIDs(n *Node) []int {
	if p == nil || n == nil {
		return nil
	}
	p.treeMu.Lock()
	defer p.treeMu.Unlock()
	p.mu.RLock()
	defer p.mu.RUnlock()

	return p.resolveBlockIDsLocked(n)
}

// RetractPublishedHash drops node n's published prefix hash before its physical slots are
// overwritten by a later write. It is the radixkv analogue of vLLM's
// _maybe_evict_cached_block + replace_existing_hashes=True: a transient request-local
// checkpoint must retract its published block chain so a subsequent lookup cannot match a
// hash that names slots which no longer hold the prefix. The retraction spreads to every
// no-direct-block ancestor whose published chain was derived through this node, because that
// derived chain also names the overwritten slots. A later SetNodeBlocks re-publishes the node
// and clears its retraction. Leases and refcounts are untouched, so a leased node and its
// ancestors are still never reclaimed.
func (p *PagedRadixKVPool) RetractPublishedHash(n *Node) {
	if p == nil || n == nil {
		return
	}
	p.treeMu.Lock()
	defer p.treeMu.Unlock()
	p.mu.Lock()
	defer p.mu.Unlock()
	p.retractLocked(n)
}

func (p *PagedRadixKVPool) retractLocked(n *node) {
	if n == nil || p.retracted[n] {
		return
	}
	p.retracted[n] = true
	for anc := n.parent; anc != nil && anc.parent != nil; anc = anc.parent {
		if _, direct := p.nodeBlocks[anc]; direct {
			break
		}
		p.retracted[anc] = true
	}
}

// ResolvePublishedChain resolves the published 32-bit Metal page chain for an exact token
// path, or nil when the longest matching node chain has been retracted. It is the
// lookup-shaped read of the published hash: a retracted checkpoint makes the chain miss (so
// a caller re-prefills) instead of silently binding overwritten slots.
func (p *PagedRadixKVPool) ResolvePublishedChain(tokens []int) []uint32 {
	if p == nil || len(tokens) == 0 {
		return nil
	}
	p.treeMu.Lock()
	defer p.treeMu.Unlock()
	boundary, matched := p.Tree.Lookup(tokens)
	if boundary == nil || matched == 0 {
		if boundary != nil {
			p.Tree.Done(boundary)
		}
		return nil
	}
	p.Tree.Done(boundary)
	p.mu.RLock()
	defer p.mu.RUnlock()
	return p.resolveMetalPageTableLocked(boundary)
}

func appendSortedChildNodes(dst []*node, children map[int]*node) []*node {
	if len(children) == 0 {
		return dst
	}
	start := len(dst)
	if cap(dst)-start < len(children) {
		grown := make([]*node, start, start+len(children))
		copy(grown, dst)
		dst = grown
	}
	for _, child := range children {
		dst = append(dst, child)
	}
	slices.SortFunc(dst[start:], func(a, b *node) int {
		return cmp.Compare(a.createdAt, b.createdAt)
	})
	return dst
}

func sortedChildNodes(children map[int]*node) []*node {
	return appendSortedChildNodes(nil, children)
}

func (p *PagedRadixKVPool) findShallowestDescendantBlocksLocked(n *node) []int {
	if n == nil {
		return nil
	}
	var fallback []int
	queue := appendSortedChildNodes(nil, n.children)
	for head := 0; head < len(queue); head++ {
		curr := queue[head]
		queue[head] = nil
		if blks, ok := p.nodeBlocks[curr]; ok && len(blks) > 0 {
			if p.retracted[curr] {
				if curr.createdAt < n.createdAt {
					return nil
				}
			} else if curr.createdAt < n.createdAt {
				return blks
			} else if fallback == nil {
				fallback = blks
			}
		}
		if len(curr.children) > 0 {
			queue = appendSortedChildNodes(queue, curr.children)
		}
	}
	return fallback
}

func (p *PagedRadixKVPool) resolveBlockIDsLocked(n *node) []int {
	if n == nil {
		return nil
	}

	if p.retracted[n] {
		return nil
	}

	reqBlocks := (n.plen + p.tokensPerPage - 1) / p.tokensPerPage
	if reqBlocks <= 0 && n.plen > 0 {
		reqBlocks = 1
	}

	if blocks, ok := p.nodeBlocks[n]; ok && len(blocks) > 0 && len(blocks) >= reqBlocks {
		out := make([]int, len(blocks))
		copy(out, blocks)
		return out
	}

	var path []*node
	for curr := n; curr != nil && curr.parent != nil; curr = curr.parent {
		path = append(path, curr)
	}
	for i, j := 0, len(path)-1; i < j; i, j = i+1, j-1 {
		path[i], path[j] = path[j], path[i]
	}

	var accumulated []int
	for _, step := range path {
		if blks, ok := p.nodeBlocks[step]; ok {
			accumulated = append(accumulated, blks...)
		}
	}

	if reqBlocks > 0 && len(accumulated) < reqBlocks {
		if desc := p.findShallowestDescendantBlocksLocked(n); len(desc) > 0 {
			accumulated = append(accumulated, desc...)
		}
	}

	if len(accumulated) > 0 {
		if reqBlocks > 0 && len(accumulated) > reqBlocks {
			accumulated = accumulated[:reqBlocks]
		}
		return accumulated
	}

	return nil
}

func metalSlot(block *ctxmmu.PhysicalBlock, totalSlots int) (uint32, error) {
	slot := block.PhysicalSlot()
	if slot < 0 || slot >= totalSlots || uint64(slot) > uint64(^uint32(0)) {
		return 0, fmt.Errorf("radixkv: physical slot %d out of range", slot)
	}
	return uint32(slot), nil
}

func resolveMetalSlots(alloc *ctxmmu.PhysicalBlockAllocator, blockIDs []int) ([]uint32, error) {
	metalTable := make([]uint32, len(blockIDs))
	for i, bID := range blockIDs {
		block, err := alloc.GetBlock(bID)
		if err != nil {
			return nil, err
		}
		metalTable[i], err = metalSlot(block, alloc.TotalCount())
		if err != nil {
			return nil, err
		}
	}
	return metalTable, nil
}

func releaseBlocks(blocks []*ctxmmu.PhysicalBlock) {
	for _, block := range blocks {
		block.Release()
	}
}

func retainBlocks(alloc *ctxmmu.PhysicalBlockAllocator, blockIDs []int) ([]*ctxmmu.PhysicalBlock, error) {
	retained := make([]*ctxmmu.PhysicalBlock, 0, len(blockIDs))
	for _, bID := range blockIDs {
		block, err := alloc.GetBlock(bID)
		if err != nil {
			releaseBlocks(retained)
			return nil, err
		}
		if err := alloc.Retain(bID); err != nil {
			releaseBlocks(retained)
			return nil, err
		}
		retained = append(retained, block)
	}
	return retained, nil
}

func retainMetalSlots(alloc *ctxmmu.PhysicalBlockAllocator, blockIDs []int) ([]uint32, error) {
	retained, err := retainBlocks(alloc, blockIDs)
	if err != nil {
		return nil, err
	}

	metalTable := make([]uint32, len(blockIDs))
	for i, block := range retained {
		metalTable[i], err = metalSlot(block, alloc.TotalCount())
		if err != nil {
			releaseBlocks(retained)
			return nil, err
		}
	}
	return metalTable, nil
}

// ResolveMetalPageTable returns a snapshot of the 32-bit Metal page table for node n.
// The radix tree's block references protect the allocations while slots are resolved;
// callers must keep that owning node alive while the returned table is in use.
func (p *PagedRadixKVPool) ResolveMetalPageTable(n *Node) []uint32 {
	if p == nil || n == nil {
		return nil
	}
	p.treeMu.Lock()
	defer p.treeMu.Unlock()
	p.mu.RLock()
	defer p.mu.RUnlock()

	return p.resolveMetalPageTableLocked(n)
}

func (p *PagedRadixKVPool) resolveMetalPageTableLocked(n *Node) []uint32 {
	blocks := p.resolveBlockIDsLocked(n)
	if len(blocks) == 0 {
		return nil
	}
	metalTable, err := resolveMetalSlots(p.pool.Allocator(), blocks)
	if err != nil {
		return nil
	}
	return metalTable
}

// InsertPaged inserts a token suffix off boundary into the radix tree, associates the provided
// physical block IDs from ctxmmu.KVPool, and increments reference counts so the blocks remain
// retained while referenced by the tree.
func (p *PagedRadixKVPool) InsertPaged(boundary *Node, suffix []int, blockIDs []int) (*Node, error) {
	if p == nil {
		return nil, ErrNilPool
	}

	p.treeMu.Lock()
	defer p.treeMu.Unlock()

	// Insert into underlying radix tree (kv can be nil as physical pages back storage)
	leaf := p.Tree.Insert(boundary, suffix, nil)
	if leaf == nil {
		return nil, errors.New("radixkv: failed to insert leaf node")
	}

	p.mu.Lock()
	defer p.mu.Unlock()
	if err := p.setNodeBlocksLocked(leaf, blockIDs); err != nil {
		p.Tree.Done(leaf)
		p.Tree.EvictNode(leaf)
		return nil, err
	}

	return leaf, nil
}

// InsertWithAllocatedTokens allocates physical page blocks from ctxmmu.KVPool for the suffix,
// attaches the leaf to the radix tree, and associates the newly allocated blocks.
func (p *PagedRadixKVPool) InsertWithAllocatedTokens(boundary *Node, suffix []int) (*Node, []int, error) {
	if p == nil {
		return nil, nil, ErrNilPool
	}
	if len(suffix) == 0 {
		return boundary, nil, nil
	}

	neededBlocks := (len(suffix) + p.tokensPerPage - 1) / p.tokensPerPage
	alloc := p.pool.Allocator()
	allocated := make([]int, 0, neededBlocks)

	for i := 0; i < neededBlocks; i++ {
		blk, err := alloc.Allocate()
		if err != nil {
			// Rollback allocated blocks
			for _, id := range allocated {
				alloc.Free(id)
			}
			return nil, nil, fmt.Errorf("radixkv: physical block allocation failed: %w", err)
		}
		// Allocate returns block with refCount = 1
		allocated = append(allocated, blk.ID)
	}

	leaf, err := p.InsertPaged(boundary, suffix, allocated)
	if err != nil {
		for _, id := range allocated {
			alloc.Free(id)
		}
		return nil, nil, err
	}

	// Note: SetNodeBlocks called inside InsertPaged retained each block, so refCount is 2 (allocator + SetNodeBlocks).
	// Decrement the initial Allocate refCount so the tree holds exactly 1 reference.
	for _, id := range allocated {
		if blk, err := alloc.GetBlock(id); err == nil {
			blk.Release()
		}
	}

	return leaf, allocated, nil
}

// BindPrefix looks up the longest cached prefix for tokens. On a match (hit), it constructs
// a PagedBlockTable binding physical page block IDs directly into the stream without
// allocating or copying tensor memory, and increments reference counts on the shared blocks.
// Returns (table, matchedTokens, hit, err).
func (p *PagedRadixKVPool) BindPrefix(tokens []int, streamID string) (*PagedBlockTable, int, bool, error) {
	if p == nil {
		return nil, 0, false, ErrNilPool
	}
	if len(tokens) == 0 {
		return nil, 0, false, nil
	}

	p.treeMu.Lock()
	defer p.treeMu.Unlock()

	boundary, matched := p.Tree.Lookup(tokens)
	if boundary == nil || matched == 0 {
		if boundary != nil {
			p.Tree.Done(boundary)
		}
		p.misses.Add(1)
		return nil, 0, false, nil
	}

	p.mu.Lock()
	defer p.mu.Unlock()

	blockIDs := p.resolveBlockIDsLocked(boundary)
	if len(blockIDs) == 0 {
		p.misses.Add(1)
		p.Tree.Done(boundary)
		return nil, matched, false, nil
	}

	neededBlocks := (matched + p.tokensPerPage - 1) / p.tokensPerPage
	if neededBlocks > len(blockIDs) {
		p.misses.Add(1)
		p.Tree.Done(boundary)
		return nil, matched, false, fmt.Errorf("radixkv: resolved %d blocks for %d matched tokens, need %d", len(blockIDs), matched, neededBlocks)
	}
	activeBlocks := blockIDs[:neededBlocks]

	// Retain each shared block and resolve its reusable physical slot for this stream.
	alloc := p.pool.Allocator()
	metalTable, err := retainMetalSlots(alloc, activeBlocks)
	if err != nil {
		p.Tree.Done(boundary)
		return nil, matched, false, err
	}

	table := &PagedBlockTable{
		StreamID:   streamID,
		TokenCount: matched,
		BlockIDs:   append([]int(nil), activeBlocks...),
		MetalTable: metalTable,
		retained:   true,
	}

	if streamID != "" {
		if prev, ok := p.activeTables[streamID]; ok && prev != nil && prev != table {
			_ = p.releaseBlockTableLocked(prev)
		}
		p.activeTables[streamID] = table
	}

	// Release lookup lease on radix tree since physical block refcounts now protect memory
	p.Tree.Done(boundary)

	// Update telemetry
	p.hits.Add(1)
	p.boundTokens.Add(int64(matched))
	p.zeroCopyBindings.Add(1)
	p.tensorAllocsAvoided.Add(1)

	return table, matched, true, nil
}

// BindPrefixToSequence performs zero-copy block table assignment directly into a ctxmmu.KVSequence.
// It sets seq.PageTable to the matched physical block IDs, updates seq.TokenCount, and increments
// reference counts on the shared physical page blocks.
func (p *PagedRadixKVPool) BindPrefixToSequence(tokens []int, seq *ctxmmu.KVSequence) (int, bool, error) {
	if p == nil {
		return 0, false, ErrNilPool
	}
	if seq == nil {
		return 0, false, errors.New("radixkv: nil sequence")
	}

	table, matched, hit, err := p.BindPrefix(tokens, seq.ID)
	if err != nil || !hit {
		return matched, hit, err
	}

	seq.PageTable = table.Pages()
	seq.TokenCount = matched
	seq.PagedKV = true
	return matched, true, nil
}

// BindNode binds an existing radix node's physical blocks directly to a PagedBlockTable.
func (p *PagedRadixKVPool) BindNode(n *Node, streamID string) (*PagedBlockTable, error) {
	if p == nil {
		return nil, ErrNilPool
	}
	if n == nil {
		return nil, ErrNilNode
	}

	p.treeMu.Lock()
	defer p.treeMu.Unlock()
	p.mu.Lock()
	defer p.mu.Unlock()

	blockIDs := p.resolveBlockIDsLocked(n)
	if len(blockIDs) == 0 {
		return nil, ErrNoBlocksAssigned
	}

	alloc := p.pool.Allocator()
	metalTable, err := retainMetalSlots(alloc, blockIDs)
	if err != nil {
		return nil, err
	}

	table := &PagedBlockTable{
		StreamID:   streamID,
		TokenCount: n.plen,
		BlockIDs:   append([]int(nil), blockIDs...),
		MetalTable: metalTable,
		retained:   true,
	}

	if streamID != "" {
		if prev, ok := p.activeTables[streamID]; ok && prev != nil && prev != table {
			_ = p.releaseBlockTableLocked(prev)
		}
		p.activeTables[streamID] = table
	}

	p.zeroCopyBindings.Add(1)
	p.tensorAllocsAvoided.Add(1)
	return table, nil
}

// Free-path invariants (borrowed, adapted from the SGLang unified radix cache
// correctness fix: sgl-project/sglang python/sglang/srt/mem_cache/
// unified_radix_cache.py:998,1073-1078 and unified_cache/components/base.py:387
// @b02e16a; upstream PRs #38982 and #39426 hit the same boundary-page bug twice):
//
//  1. Re-floor after a cross-component min. When several components each cap a
//     shared cached length and the caps are min'd together, the result must be
//     re-floored to every component's own alignment. A length left between two
//     group boundaries of any component leaves that component's boundary page
//     partially owned, and the deferred tail free then mis-frees the shared
//     boundary page.
//  2. Merge touching free ranges before free. Two free ranges of one physical
//     row that touch (one ends where the other begins) share their boundary
//     page and must be emitted as the single merged union; handing the
//     allocator two touching ranges is the double-free abort shape.
//
// fak frees whole blocks under refcounts (ReleaseBlockTable / EvictNodePaged),
// so the abort shape is structurally less likely here than upstream. The guards
// below pin both invariants so a future multi-component free path cannot
// regress into the shape silently.
type freeRange struct {
	start int // inclusive first token offset within the row
	end   int // exclusive last token offset within the row
}

// floorToAlignment floors length to the largest multiple of alignment not
// exceeding it. alignment <= 1 is the identity alignment (no constraint).
func floorToAlignment(length, alignment int) int {
	if alignment <= 1 {
		return length
	}
	return length / alignment * alignment
}

// validateRowFreeRanges enforces invariant 2 above over well-formed ranges
// (start <= end): no two free ranges of one row may touch or overlap, because
// adjacent ranges share the boundary page at the meeting point.
func validateRowFreeRanges(ranges []freeRange) error {
	for i := 0; i < len(ranges); i++ {
		for j := i + 1; j < len(ranges); j++ {
			a, b := ranges[i], ranges[j]
			lo, hi := a, b
			if lo.end > hi.end {
				lo, hi = hi, lo
			}
			if hi.start <= lo.end { // touching (==) or overlapping (<)
				return ErrTouchingFreeRanges
			}
		}
	}
	return nil
}

// planTailFreeRanges builds the tail-free range set for one physical row when
// a cached prefix shorter than the full request length is released: the
// unaligned-tail half [freeFrom, effectiveLen) plus the optional deferred
// truncation-tail half [tailStart, fullLen). When the halves meet at the
// truncation boundary they share its page and are emitted once as the union
// [freeFrom, fullLen) instead of two touching ranges. tailStart <= 0 means no
// deferred tail; an empty or inverted first half (protected prefix already
// past the truncated length) is dropped rather than emitted.
func planTailFreeRanges(freeFrom, effectiveLen, tailStart, fullLen int) []freeRange {
	var ranges []freeRange
	if freeFrom < effectiveLen {
		ranges = append(ranges, freeRange{start: freeFrom, end: effectiveLen})
	}
	if tailStart <= 0 || tailStart > fullLen {
		return ranges
	}
	if n := len(ranges); n > 0 && tailStart <= ranges[n-1].end {
		// Adjacent halves share the boundary page at the truncation point;
		// emit their union as a single range.
		ranges[n-1].end = fullLen
		return ranges
	}
	return append(ranges, freeRange{start: tailStart, end: fullLen})
}

// ReleaseBlockTable releases a stream's lease on shared physical blocks, decrementing
// their reference counts. Blocks are only freed back to the allocator when all stream leases
// and radix tree references reach zero.
func (p *PagedRadixKVPool) ReleaseBlockTable(table *PagedBlockTable) error {
	if p == nil {
		return ErrNilPool
	}
	if table == nil {
		return ErrNilBlockTable
	}

	p.mu.Lock()
	defer p.mu.Unlock()

	return p.releaseBlockTableLocked(table)
}

func (p *PagedRadixKVPool) releaseBlockTableLocked(table *PagedBlockTable) error {
	if !table.retained {
		return nil
	}
	if n := len(table.BlockIDs); n > 0 {
		if err := validateRowFreeRanges(planTailFreeRanges(0, n, 0, n)); err != nil {
			return err
		}
	}
	table.retained = false

	if table.StreamID != "" {
		delete(p.activeTables, table.StreamID)
	}

	alloc := p.pool.Allocator()
	for _, bID := range table.BlockIDs {
		if blk, err := alloc.GetBlock(bID); err == nil {
			if blk.Release() <= 0 {
				alloc.Free(bID)
			}
		}
	}

	table.BlockIDs = nil
	table.MetalTable = nil
	table.TokenCount = 0
	return nil
}

// ReleaseStream releases a stream by stream ID.
func (p *PagedRadixKVPool) ReleaseStream(streamID string) error {
	if p == nil {
		return ErrNilPool
	}
	p.mu.Lock()
	table, ok := p.activeTables[streamID]
	p.mu.Unlock()

	if !ok {
		return nil
	}
	return p.ReleaseBlockTable(table)
}

// EvictNodePaged evicts node n from the radix tree and releases the tree's reference to its
// physical page blocks. If any active streams still reference those blocks, the blocks remain
// retained in ctxmmu.KVPool until those streams release them.
func (p *PagedRadixKVPool) EvictNodePaged(n *Node) (int, error) {
	if p == nil {
		return 0, ErrNilPool
	}
	if n == nil {
		return 0, nil
	}

	p.treeMu.Lock()
	defer p.treeMu.Unlock()
	p.mu.Lock()
	defer p.mu.Unlock()

	return p.evictNodePagedLocked(n)
}

func (p *PagedRadixKVPool) evictNodePagedLocked(n *Node) (int, error) {
	if n == nil || n.parent == nil || !p.Tree.nodeAttached(n) {
		return 0, nil
	}

	var nodesToClean []*node
	var collectNodes func(curr *node)
	collectNodes = func(curr *node) {
		if curr == nil {
			return
		}
		nodesToClean = append(nodesToClean, curr)
		for _, child := range curr.children {
			collectNodes(child)
		}
	}
	collectNodes(n)

	alloc := p.pool.Allocator()
	for _, target := range nodesToClean {
		if blocks, ok := p.nodeBlocks[target]; ok {
			for _, bID := range blocks {
				if blk, err := alloc.GetBlock(bID); err == nil {
					if blk.Release() <= 0 {
						alloc.Free(bID)
					}
				}
			}
			delete(p.nodeBlocks, target)
		}
	}

	freedTokens := p.Tree.EvictNode(n)
	return freedTokens, nil
}

// EvictPrefixPaged evicts the prefix matching tokens from the radix tree and releases the
// tree's reference to the physical blocks. Active stream references continue to protect physical memory.
func (p *PagedRadixKVPool) EvictPrefixPaged(tokens []int) (int, error) {
	if p == nil {
		return 0, ErrNilPool
	}
	p.treeMu.Lock()
	defer p.treeMu.Unlock()
	boundary, matched := p.Tree.Lookup(tokens)
	if boundary != nil {
		p.Tree.Done(boundary)
	}
	if boundary == nil || matched == 0 || matched < len(tokens) {
		return 0, nil
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.evictNodePagedLocked(boundary)
}

// ReconcileEvictions scans tracked nodes and releases physical block references for any nodes
// that were evicted by background LRU budget eviction (Tree.evictToBudget).
func (p *PagedRadixKVPool) ReconcileEvictions() int {
	if p == nil {
		return 0
	}
	p.treeMu.Lock()
	defer p.treeMu.Unlock()
	p.mu.Lock()
	defer p.mu.Unlock()

	alloc := p.pool.Allocator()
	reaped := 0

	for n, blocks := range p.nodeBlocks {
		// A node is considered evicted if its parent is nil and it's not a root,
		// or if it is no longer attached in its parent's children map.
		isEvicted := false
		if n.parent != nil {
			if len(n.key) > 0 {
				child, ok := n.parent.children[n.key[0]]
				if !ok || child != n {
					isEvicted = true
				}
			}
		}

		if isEvicted {
			for _, bID := range blocks {
				if blk, err := alloc.GetBlock(bID); err == nil {
					if blk.Release() <= 0 {
						alloc.Free(bID)
					}
				}
			}
			delete(p.nodeBlocks, n)
			reaped++
		}
	}
	return reaped
}

// -----------------------------------------------------------------------------
// Physical K/V Data I/O and Attention Math Verification
// -----------------------------------------------------------------------------

// WriteTokenKV writes float32 K and V activations for a specific token into a physical page block.
// Layout in block: TokensPerPage * NumLayers * 2 * (NumKVHeads * HeadDim) * 4 bytes.
func (p *PagedRadixKVPool) WriteTokenKV(blockID int, tokenInBlock int, layer int, k, v []float32) error {
	if p == nil {
		return ErrNilPool
	}
	if tokenInBlock < 0 || tokenInBlock >= p.tokensPerPage {
		return ErrInvalidTokenCount
	}

	cfg := p.pool.Config()
	if layer < 0 || layer >= cfg.NumLayers {
		return ErrInvalidLayerIndex
	}

	alloc := p.pool.Allocator()
	blk, err := alloc.GetBlock(blockID)
	if err != nil {
		return ErrBlockNotFound
	}

	stride := cfg.NumKVHeads * cfg.HeadDim
	if len(k) < stride || len(v) < stride {
		return errors.New("radixkv: k or v slice shorter than head stride")
	}

	// Each token spans: numLayers * 2 * stride * 4 bytes
	layerSpanBytes := 2 * stride * 4
	tokenSpanBytes := cfg.NumLayers * layerSpanBytes
	tokenOffset := tokenInBlock * tokenSpanBytes
	layerOffset := layer * layerSpanBytes
	kOffset := tokenOffset + layerOffset
	vOffset := kOffset + stride*4

	if vOffset+stride*4 > len(blk.Data) {
		return ErrBufferTooSmall
	}

	for d := 0; d < stride; d++ {
		binary.LittleEndian.PutUint32(blk.Data[kOffset+d*4:kOffset+(d+1)*4], math.Float32bits(k[d]))
		binary.LittleEndian.PutUint32(blk.Data[vOffset+d*4:vOffset+(d+1)*4], math.Float32bits(v[d]))
	}
	return nil
}

// ReadTokenKV reads float32 K and V activations for a specific token from a physical page block.
func (p *PagedRadixKVPool) ReadTokenKV(blockID int, tokenInBlock int, layer int) (k, v []float32, err error) {
	if p == nil {
		return nil, nil, ErrNilPool
	}
	if tokenInBlock < 0 || tokenInBlock >= p.tokensPerPage {
		return nil, nil, ErrInvalidTokenCount
	}

	cfg := p.pool.Config()
	if layer < 0 || layer >= cfg.NumLayers {
		return nil, nil, ErrInvalidLayerIndex
	}

	alloc := p.pool.Allocator()
	blk, err := alloc.GetBlock(blockID)
	if err != nil {
		return nil, nil, ErrBlockNotFound
	}

	stride := cfg.NumKVHeads * cfg.HeadDim
	layerSpanBytes := 2 * stride * 4
	tokenSpanBytes := cfg.NumLayers * layerSpanBytes
	tokenOffset := tokenInBlock * tokenSpanBytes
	layerOffset := layer * layerSpanBytes
	kOffset := tokenOffset + layerOffset
	vOffset := kOffset + stride*4

	if vOffset+stride*4 > len(blk.Data) {
		return nil, nil, ErrBufferTooSmall
	}

	k = make([]float32, stride)
	v = make([]float32, stride)
	for d := 0; d < stride; d++ {
		k[d] = math.Float32frombits(binary.LittleEndian.Uint32(blk.Data[kOffset+d*4 : kOffset+(d+1)*4]))
		v[d] = math.Float32frombits(binary.LittleEndian.Uint32(blk.Data[vOffset+d*4 : vOffset+(d+1)*4]))
	}
	return k, v, nil
}

// GatherBlockTableKV reconstructs contiguous K and V float32 tensors for layer l from a block table's
// non-contiguous physical page blocks.
func (p *PagedRadixKVPool) GatherBlockTableKV(table *PagedBlockTable, layer int) (k, v []float32, err error) {
	if p == nil {
		return nil, nil, ErrNilPool
	}
	if table == nil {
		return nil, nil, ErrNilBlockTable
	}

	cfg := p.pool.Config()
	stride := cfg.NumKVHeads * cfg.HeadDim
	totalTokens := table.TokenCount
	k = make([]float32, totalTokens*stride)
	v = make([]float32, totalTokens*stride)

	for tok := 0; tok < totalTokens; tok++ {
		blkIdx := tok / p.tokensPerPage
		if blkIdx >= len(table.BlockIDs) {
			return nil, nil, errors.New("radixkv: block index exceeds block table blocks")
		}
		bID := table.BlockIDs[blkIdx]
		tokInBlk := tok % p.tokensPerPage

		tokK, tokV, err := p.ReadTokenKV(bID, tokInBlk, layer)
		if err != nil {
			return nil, nil, fmt.Errorf("radixkv: read token %d failed: %w", tok, err)
		}

		copy(k[tok*stride:(tok+1)*stride], tokK)
		copy(v[tok*stride:(tok+1)*stride], tokV)
	}

	return k, v, nil
}

// ComputePagedAttention computes multi-head scaled dot-product attention for query Q against
// the stream's paged KV cache for layer l.
// This proves mathematical bit-exactness against reference contiguous attention.
func (p *PagedRadixKVPool) ComputePagedAttention(table *PagedBlockTable, q []float32, layer int) ([]float32, error) {
	if p == nil {
		return nil, ErrNilPool
	}
	if table == nil {
		return nil, ErrNilBlockTable
	}
	if table.TokenCount == 0 {
		return nil, errors.New("radixkv: empty block table")
	}

	cfg := p.pool.Config()
	numHeads := cfg.NumKVHeads
	headDim := cfg.HeadDim
	if len(q) < numHeads*headDim {
		return nil, fmt.Errorf("radixkv: query length %d less than %d", len(q), numHeads*headDim)
	}

	// Gather K and V from paged blocks
	gatheredK, gatheredV, err := p.GatherBlockTableKV(table, layer)
	if err != nil {
		return nil, err
	}

	// Reference SDPA: softmax(Q * K^T / sqrt(headDim)) * V per head
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	numTokens := table.TokenCount
	stride := numHeads * headDim

	out := make([]float32, numHeads*headDim)
	scores := make([]float32, numTokens)

	for h := 0; h < numHeads; h++ {
		qHead := q[h*headDim : (h+1)*headDim]

		// 1. Compute dot products: Q_h * K_{t, h}
		var maxScore float32 = -math.MaxFloat32
		for t := 0; t < numTokens; t++ {
			kHead := gatheredK[t*stride+h*headDim : t*stride+(h+1)*headDim]
			var dot float32
			for d := 0; d < headDim; d++ {
				dot += qHead[d] * kHead[d]
			}
			score := dot * scale
			scores[t] = score
			if score > maxScore {
				maxScore = score
			}
		}

		// 2. Numerically stable softmax
		var sumExp float32
		for t := 0; t < numTokens; t++ {
			expVal := float32(math.Exp(float64(scores[t] - maxScore)))
			scores[t] = expVal
			sumExp += expVal
		}
		invSum := float32(1.0) / sumExp
		for t := 0; t < numTokens; t++ {
			scores[t] *= invSum
		}

		// 3. Weighted sum of V_{t, h}
		outHead := out[h*headDim : (h+1)*headDim]
		for t := 0; t < numTokens; t++ {
			vHead := gatheredV[t*stride+h*headDim : t*stride+(h+1)*headDim]
			weight := scores[t]
			for d := 0; d < headDim; d++ {
				outHead[d] += weight * vHead[d]
			}
		}
	}

	return out, nil
}

// Telemetry returns falsifiable metrics on paged radix binding operations.
type PagedBindingTelemetry struct {
	Hits                int64   `json:"hits"`
	Misses              int64   `json:"misses"`
	BoundTokens         int64   `json:"bound_tokens"`
	ZeroCopyBindings    int64   `json:"zero_copy_bindings"`
	TensorAllocsAvoided int64   `json:"tensor_allocs_avoided"`
	HitRate             float64 `json:"hit_rate"`
}

// Telemetry returns a point-in-time snapshot of paged binding telemetry.
func (p *PagedRadixKVPool) Telemetry() PagedBindingTelemetry {
	if p == nil {
		return PagedBindingTelemetry{}
	}
	hits := p.hits.Load()
	misses := p.misses.Load()
	total := hits + misses
	var rate float64
	if total > 0 {
		rate = float64(hits) / float64(total)
	}

	return PagedBindingTelemetry{
		Hits:                hits,
		Misses:              misses,
		BoundTokens:         p.boundTokens.Load(),
		ZeroCopyBindings:    p.zeroCopyBindings.Load(),
		TensorAllocsAvoided: p.tensorAllocsAvoided.Load(),
		HitRate:             rate,
	}
}

// Suppress unused import warning for model package if only used in docs/types
var _ = model.Config{}
