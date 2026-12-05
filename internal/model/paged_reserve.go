package model

func (p *PagedKVPool) blocksForTokens(n int) int {
	if p.blockTokens <= 0 || n <= 0 {
		return 0
	}
	return (n + p.blockTokens - 1) / p.blockTokens
}

func (p *PagedKVPool) canReserveBlocks(n int) bool {
	if n <= 0 {
		return true
	}
	limit, bounded := p.reservationMaxBlocks()
	if !bounded {
		return true
	}
	budget := limit - len(p.blocks)
	if budget < 0 {
		budget = 0
	}
	return len(p.free)+budget >= n
}

func (s *PagedKV) TryReserveBlocks(n int) bool {
	p := s.pool
	if !p.canReserveBlocks(n) {
		return false
	}
	for i := 0; i < n; i++ {
		s.table = append(s.table, p.alloc())
	}
	return true
}

func (s *PagedKV) Reserve(extraTokens int) {
	if extraTokens <= 0 {
		return
	}
	want := s.pool.blocksForTokens(s.nTokens + extraTokens)
	s.TryReserveBlocks(want - len(s.table))
}

func (s *PagedKV) Clone() *PagedKV {
	p := s.pool
	n := &PagedKV{pool: p, table: make([]int, len(s.table)), nTokens: s.nTokens}
	for i, src := range s.table {
		nb := p.alloc()
		copy(p.blocks[nb], p.blocks[src])
		n.table[i] = nb
	}
	return n
}

func (s *PagedKV) CloneWithReserve(extraTokens int) *PagedKV {
	n := s.Clone()
	n.Reserve(extraTokens)
	return n
}
