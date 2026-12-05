package model

type PagedKVPool struct {
	blockTokens int         // page size: tokens per physical block
	stride      int         // float32 per token, per plane, per layer = NumKVHeads*HeadDim
	nLayers     int         //
	planes      int         // planes per token per layer: 2 = {K,V}; 3 = {K,V,Kraw} (see paged_evict.go)
	blocks      [][]float32 // physical storage, indexed by block id (len == blockFloats())
	ref         []int       // reference count per block id; 0 == free
	free        []int       // free list of reusable block ids

	MaxBlocks int

	loweredMaxBlocks int
	maxBlocksLowered bool // distinguishes an explicit zero ceiling from no lowering

	reclaimFreeBacking bool

	misuseReleases int
}

func (p *PagedKVPool) LowerMaxBlocks(n int) bool {
	limit, bounded := p.reservationMaxBlocks()
	if n < 0 || (bounded && n >= limit) {
		return false
	}
	p.loweredMaxBlocks = n
	p.maxBlocksLowered = true
	return true
}

func (p *PagedKVPool) reservationMaxBlocks() (limit int, bounded bool) {
	limit, bounded = p.MaxBlocks, p.MaxBlocks > 0
	if p.maxBlocksLowered && (!bounded || p.loweredMaxBlocks < limit) {
		return p.loweredMaxBlocks, true
	}
	return limit, bounded
}

// Alloc allocates and returns an owned block id from the pool.
func (p *PagedKVPool) Alloc() int {
	return p.alloc()
}

// Release returns a block id reference to the pool.
func (p *PagedKVPool) Release(id int) {
	p.release(id)
}

func (p *PagedKVPool) MisuseReleases() int { return p.misuseReleases }

// FreeBlocks returns the count of free blocks currently in the pool.
func (p *PagedKVPool) FreeBlocks() int {
	return len(p.free)
}

func (p *PagedKVPool) TotalBlocks() int {
	return len(p.blocks)
}

func NewPagedKVPool(cfg Config, blockTokens int) *PagedKVPool {
	if blockTokens <= 0 {
		blockTokens = 16
	}
	stride := cfg.NumKVHeads * cfg.HeadDim
	if stride < 0 {
		stride = 0
	}
	nLayers := cfg.NumLayers
	if nLayers < 0 {
		nLayers = 0
	}
	return &PagedKVPool{blockTokens: blockTokens, stride: stride, nLayers: nLayers, planes: 2}
}

func (p *PagedKVPool) blockFloats() int { return p.nLayers * p.planes * p.blockTokens * p.stride }

func (p *PagedKVPool) slot(layer, plane, tok int) int {
	return ((layer*p.planes+plane)*p.blockTokens + tok) * p.stride
}

func (p *PagedKVPool) alloc() int {
	if n := len(p.free); n > 0 {
		id := p.free[n-1]
		p.free = p.free[:n-1]
		p.ref[id] = 1
		if p.reclaimFreeBacking && p.blocks[id] == nil {
			p.blocks[id] = make([]float32, p.blockFloats())
		} else {
			clear(p.blocks[id])
		}
		return id
	}
	id := len(p.blocks)
	if cap(p.free) < id+1 {
		capacity := 2 * (id + 1)
		free := make([]int, len(p.free), capacity)
		copy(free, p.free)
		p.free = free
	}
	p.blocks = append(p.blocks, make([]float32, p.blockFloats()))
	p.ref = append(p.ref, 1)
	return id
}

// release drops one reference to a block; the last reference returns it to the free list.
func (p *PagedKVPool) release(id int) {
	if id < 0 || id >= len(p.ref) || p.ref[id] == 0 {
		p.misuseReleases++
		return
	}
	p.ref[id]--
	if p.ref[id] == 0 {
		if p.reclaimFreeBacking {
			p.blocks[id] = nil
		}
		p.free = append(p.free, id)
	}
}

func (p *PagedKVPool) PhysicalBlocks() int {
	n := 0
	for _, r := range p.ref {
		if r > 0 {
			n++
		}
	}
	return n
}

// BlockTokens is the pool's page size (tokens per physical block).
func (p *PagedKVPool) BlockTokens() int { return p.blockTokens }

type PagedKV struct {
	pool    *PagedKVPool
	table   []int // page table: table[i] is the physical block id for logical block i
	nTokens int   // live token count; <= len(table)*blockTokens
}

// NewSequence mints an empty sequence backed by this pool.
func (p *PagedKVPool) NewSequence() *PagedKV { return &PagedKV{pool: p} }

// Len is the number of tokens written to this sequence.
func (s *PagedKV) Len() int { return s.nTokens }

func (s *PagedKV) Blocks() int { return len(s.table) }

func (s *PagedKV) ensureOwned(li int) {
	old := s.table[li]
	if s.pool.ref[old] == 1 {
		return
	}
	nb := s.pool.alloc()
	copy(s.pool.blocks[nb], s.pool.blocks[old])
	s.pool.release(old) // this sequence no longer references the shared original
	s.table[li] = nb
}

func (s *PagedKV) Append(k, v [][]float32) {
	s.appendPlanes([][][]float32{k, v})
}

func (s *PagedKV) ensureBlockForOffset(pos int) (off int, blk []float32) {
	p := s.pool
	li := pos / p.blockTokens
	off = pos % p.blockTokens
	if li == len(s.table) {
		s.table = append(s.table, p.alloc())
	} else {
		s.ensureOwned(li)
	}
	return off, p.blocks[s.table[li]]
}

func (s *PagedKV) appendPlanes(planes [][][]float32) {
	p := s.pool
	off, blk := s.ensureBlockForOffset(s.nTokens)
	for plane, rows := range planes {
		if plane >= p.planes {
			break
		}
		for l := 0; l < p.nLayers && l < len(rows); l++ {
			dst := p.slot(l, plane, off)
			copy(blk[dst:dst+p.stride], rows[l])
		}
	}
	s.nTokens++
}

func (s *PagedKV) appendLayerPlanes(layer int, planes [][]float32) {
	p := s.pool
	if layer < 0 || layer >= p.nLayers {
		panic("model: PagedKV layer out of range")
	}
	var pos int
	if layer == 0 {
		pos = s.nTokens
	} else {
		if s.nTokens == 0 {
			panic("model: PagedKV layer append before layer 0")
		}
		pos = s.nTokens - 1
	}
	off, blk := s.ensureBlockForOffset(pos)
	for plane, row := range planes {
		if plane >= p.planes {
			break
		}
		dst := p.slot(layer, plane, off)
		copy(blk[dst:dst+p.stride], row)
	}
	if layer == 0 {
		s.nTokens++
	}
}

func (s *PagedKV) Fork() *PagedKV {
	n := &PagedKV{pool: s.pool, table: append([]int(nil), s.table...), nTokens: s.nTokens}
	for _, b := range n.table {
		s.pool.ref[b]++
	}
	return n
}

func (s *PagedKV) gather(layer, isV int) []float32 {
	return s.gatherPageRows(layer, isV, nil)
}

func (s *PagedKV) gatherPageRows(layer, plane int, observed *pagedReadCollector) []float32 {
	p := s.pool
	if observed != nil {
		clear(observed.planePrefixValues)
	}
	out := make([]float32, s.nTokens*p.stride)
	for pos := 0; pos < s.nTokens; pos += p.blockTokens {
		id := s.table[pos/p.blockTokens]
		blk := p.blocks[id]
		values := min(p.blockTokens, s.nTokens-pos) * p.stride
		src := p.slot(layer, plane, 0)
		copied := copy(out[pos*p.stride:pos*p.stride+values], blk[src:src+values])
		if observed != nil && copied > 0 {
			observed.record(id, copied)
		}
	}
	return out
}

// GatherK reconstructs the contiguous K run for one layer (paged → contiguous).
func (s *PagedKV) GatherK(layer int) []float32 { return s.gather(layer, 0) }

// GatherV reconstructs the contiguous V run for one layer (paged → contiguous).
func (s *PagedKV) GatherV(layer int) []float32 { return s.gather(layer, 1) }

func (s *PagedKV) Free() {
	for _, b := range s.table {
		s.pool.release(b)
	}
	s.table = nil
	s.nTokens = 0
}

func (s *PagedKV) OverheadRatio() float64 {
	if s.nTokens == 0 {
		return 0
	}
	allocatedSlots := len(s.table) * s.pool.blockTokens
	return float64(allocatedSlots-s.nTokens) / float64(s.nTokens)
}
