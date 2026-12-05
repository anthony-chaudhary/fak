package ctxmmu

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
