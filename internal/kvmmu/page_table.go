package kvmmu

import (
	"sync"
	"sync/atomic"
)

// PageTokens defines the fixed number of tokens per physical KV page block (16 tokens).
const PageTokens = 16

// PhysicalPage represents a single fixed-size physical page block of KV cache.
type PhysicalPage struct {
	ID        int64
	Tokens    [PageTokens]int
	NumTokens int
	RefCount  atomic.Int32
	Pinned    bool
}

// PagePool manages an allocation pool of fixed-size physical pages.
type PagePool struct {
	pages   map[int64]*PhysicalPage
	freeIDs []int64
	nextID  atomic.Int64
	mu      sync.RWMutex
}

// NewPagePool initializes and returns an empty physical page pool.
func NewPagePool() *PagePool {
	return &PagePool{
		pages:   make(map[int64]*PhysicalPage),
		freeIDs: make([]int64, 0),
	}
}

// AllocatePage allocates a physical page from the pool with RefCount initialized to 1.
// If reusable pages exist in the free list, one is recycled; otherwise a new page is allocated.
func (p *PagePool) AllocatePage() *PhysicalPage {
	p.mu.Lock()
	defer p.mu.Unlock()

	if len(p.freeIDs) > 0 {
		lastIdx := len(p.freeIDs) - 1
		id := p.freeIDs[lastIdx]
		p.freeIDs = p.freeIDs[:lastIdx]

		page := p.pages[id]
		page.Tokens = [PageTokens]int{}
		page.NumTokens = 0
		page.RefCount.Store(1)
		page.Pinned = false
		return page
	}

	id := p.nextID.Add(1)
	page := &PhysicalPage{
		ID: id,
	}
	page.RefCount.Store(1)
	p.pages[id] = page
	return page
}

// FreePage returns a page back to the free list when its reference count reaches zero.
func (p *PagePool) FreePage(id int64) {
	p.mu.Lock()
	defer p.mu.Unlock()

	page, exists := p.pages[id]
	if !exists {
		return
	}

	// Guard against duplicate frees
	for _, fid := range p.freeIDs {
		if fid == id {
			return
		}
	}

	page.RefCount.Store(0)
	page.NumTokens = 0
	page.Tokens = [PageTokens]int{}
	page.Pinned = false
	p.freeIDs = append(p.freeIDs, id)
}

// ActivePageCount returns the number of physical pages currently in use.
func (p *PagePool) ActivePageCount() int {
	p.mu.RLock()
	defer p.mu.RUnlock()

	return len(p.pages) - len(p.freeIDs)
}

// Page retrieves a physical page by ID from the pool, or nil if not found.
func (p *PagePool) Page(id int64) *PhysicalPage {
	p.mu.RLock()
	defer p.mu.RUnlock()

	return p.pages[id]
}

// GetPage is an alias for Page to look up a physical page by ID.
func (p *PagePool) GetPage(id int64) *PhysicalPage {
	return p.Page(id)
}

// V2PTable represents a virtual-to-physical paged KV mapping table for speculative branches.
type V2PTable struct {
	pool          *PagePool
	PageIDs       []int64
	TotalTokens   int
	BranchID      string
	ParentID      string
	Authoritative bool
	mu            sync.RWMutex
}

// Pool returns the underlying physical page pool.
func (t *V2PTable) Pool() *PagePool {
	return t.pool
}

// MaxDescriptorField is the largest value a single (block, row_in_block)
// descriptor field can represent (int32 range, matching the staged tile ABI).
const MaxDescriptorField = 1<<31 - 1

// SpanError is the typed, leaf-attributed refusal for an unrepresentable
// paged-KV descriptor span. It fails closed: no descriptor is produced.
type SpanError struct {
	Leaf   string
	Span   int64
	Reason string
}

func (e *SpanError) Error() string {
	return "kvmmu: unrepresentable paged-KV descriptor span for leaf " + e.Leaf + ": " + e.Reason
}

// PagedDescriptor addresses a KV row as (Block, RowInBlock), each bounded by
// the owning leaf's own share rather than a flat single index.
type PagedDescriptor struct {
	Leaf       string
	Block      int32
	RowInBlock int32
}

// NewPagedDescriptor builds the descriptor for flat row index `row` inside a
// leaf whose share is leafRows rows. It refuses (typed *SpanError) a negative
// or out-of-share row, a non-positive share, or a block index that does not
// fit the descriptor field. It never widens the field to hide an overflow.
func NewPagedDescriptor(leaf string, row, leafRows int64) (PagedDescriptor, error) {
	if leafRows <= 0 {
		return PagedDescriptor{}, &SpanError{Leaf: leaf, Span: leafRows, Reason: "leaf share must be positive"}
	}
	if row < 0 || row >= leafRows {
		return PagedDescriptor{}, &SpanError{Leaf: leaf, Span: row, Reason: "row outside the leaf's share"}
	}
	blocks := (leafRows + PageTokens - 1) / PageTokens
	if blocks-1 > MaxDescriptorField {
		return PagedDescriptor{}, &SpanError{Leaf: leaf, Span: leafRows, Reason: "block index exceeds descriptor field"}
	}
	return PagedDescriptor{Leaf: leaf, Block: int32(row / PageTokens), RowInBlock: int32(row % PageTokens)}, nil
}
