package ctxmmu

// eviction_page_aware.go implements the unreferenced-only session eviction
// rule (M3): a referenced session's warm prefix is never paged out or evicted
// while cold (unreferenced) sessions' KV can still be reclaimed. Under memory
// pressure the pool reclaims only blocks whose refCount <= 0 — a released
// session's KV — oldest-first, and stops at the first referenced block. A
// session actively holding warm-prefix KV (refCount > 0, routed per #58)
// therefore keeps its pages resident even when the pressure exceeds the
// unreferenced supply, so warm-TTFT p99 is held under eviction pressure.

// EvictUnreferencedSessions reclaims up to targetBlocks physical blocks under
// memory pressure, but ONLY from unreferenced sessions (blocks with
// refCount <= 0, i.e. a released session's KV). It NEVER swaps out or evicts a
// page belonging to a still-referenced session (refCount > 0) — even when the
// pressure exceeds the unreferenced supply. It returns the number of blocks
// reclaimed, capped at the unreferenced supply; when only referenced sessions
// remain it returns fewer than targetBlocks and leaves their warm KV resident.
func (p *KVPool) EvictUnreferencedSessions(targetBlocks int) (int, error) {
	if p == nil || p.allocator == nil || targetBlocks <= 0 {
		return 0, nil
	}
	reclaimed, err := p.allocator.RecycleLRU(targetBlocks)
	return len(reclaimed), err
}

func (p *KVPool) NewWorkingSetLRSFromLayout(w, sinkBlocks, localBlocks, maxCPUBlocks int) (*WorkingSetLRS, error) {
	layout, err := NewWorkingSetPartition(w, sinkBlocks, localBlocks)
	if err != nil {
		return nil, err
	}
	return NewWorkingSetLRS(layout, maxCPUBlocks)
}

// EvictWorkingSetLRS runs capped-C LRS sparse eviction over ws, optionally applying 1-hop successor co-fetch.
func (p *KVPool) EvictWorkingSetLRS(
	ws *WorkingSetLRS,
	scores []float64,
	step int64,
	localStartBlk int,
	numValidBlocks int,
	transferCapC int,
	successorCofetch bool,
) (TransferBatch, error) {
	if p == nil || ws == nil {
		return TransferBatch{}, ErrInvalidWorkingSetPartition
	}
	effScores := scores
	if successorCofetch {
		effScores = PropagateSuccessorScores(scores)
	}
	return ws.DeltaSelectAndEvict(effScores, step, localStartBlk, numValidBlocks, transferCapC)
}
