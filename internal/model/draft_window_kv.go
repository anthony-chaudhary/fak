package model

import (
	"errors"
	"fmt"
)

var (
	ErrDraftWindowKVConfig = errors.New("model: invalid windowed draft KV configuration")
	ErrDraftWindowKVBudget = errors.New("model: windowed draft KV budget exhausted")
)

// DraftLayerBackend names the attention path one draft layer decodes through.
type DraftLayerBackend string

const (
	DraftLayerFullContextMLA DraftLayerBackend = "full_context_mla"
	DraftLayerWindowedMLA    DraftLayerBackend = "windowed_mla"
)

func PickDraftLayerBackends(windows []int, kv KVPrecision) ([]DraftLayerBackend, error) {
	backends := make([]DraftLayerBackend, len(windows))
	for i, w := range windows {
		switch {
		case w < 0:
			return nil, fmt.Errorf("%w: draft layer %d has window %d", ErrDraftWindowKVConfig, i, w)
		case w == 0:
			backends[i] = DraftLayerFullContextMLA
		case kv == KVPrecisionFP32 || kv == KVPrecisionFP16 || kv == KVPrecisionBF16:
			backends[i] = DraftLayerWindowedMLA
		default:
			return nil, fmt.Errorf("%w: draft layer %d is windowed but KV precision %q has no windowed path", ErrDraftWindowKVConfig, i, kv)
		}
	}
	return backends, nil
}

func DraftWindowKVBlocksPerSeq(window, blockTokens, maxStepTokens int) (int, error) {
	if window < 1 || blockTokens < 1 || maxStepTokens < 1 {
		return 0, fmt.Errorf("%w: window=%d block_tokens=%d max_step_tokens=%d", ErrDraftWindowKVConfig, window, blockTokens, maxStepTokens)
	}
	return (window-1+maxStepTokens+blockTokens-1)/blockTokens + 1, nil
}

type DraftWindowKVPlan struct {
	TargetBlocks      int
	DraftBlocks       int
	DraftBlocksPerSeq int
}

func PlanDraftWindowKV(totalBlocks, draftSeqs, window, blockTokens, maxStepTokens int) (DraftWindowKVPlan, error) {
	perSeq, err := DraftWindowKVBlocksPerSeq(window, blockTokens, maxStepTokens)
	if err != nil {
		return DraftWindowKVPlan{}, err
	}
	if draftSeqs < 1 {
		return DraftWindowKVPlan{}, fmt.Errorf("%w: draft_seqs=%d", ErrDraftWindowKVConfig, draftSeqs)
	}
	draft := perSeq * draftSeqs
	if draft >= totalBlocks {
		return DraftWindowKVPlan{}, fmt.Errorf("%w: windowed draft group needs %d of %d blocks, leaving none for the target", ErrDraftWindowKVBudget, draft, totalBlocks)
	}
	return DraftWindowKVPlan{TargetBlocks: totalBlocks - draft, DraftBlocks: draft, DraftBlocksPerSeq: perSeq}, nil
}

type DraftWindowKVPool struct {
	window      int
	blockTokens int
	capacity    int
	used        int
	evicted     int
	seqs        map[int]draftWindowSeq
}

type draftWindowSeq struct {
	firstBlock int
	end        int
}

// NewDraftWindowKVPool builds an empty windowed draft group.
func NewDraftWindowKVPool(window, blockTokens, capacityBlocks int) (*DraftWindowKVPool, error) {
	if window < 1 || blockTokens < 1 || capacityBlocks < 1 {
		return nil, fmt.Errorf("%w: window=%d block_tokens=%d capacity_blocks=%d", ErrDraftWindowKVConfig, window, blockTokens, capacityBlocks)
	}
	return &DraftWindowKVPool{
		window:      window,
		blockTokens: blockTokens,
		capacity:    capacityBlocks,
		seqs:        make(map[int]draftWindowSeq),
	}, nil
}

func (s draftWindowSeq) blocks(blockTokens int) int {
	return (s.end+blockTokens-1)/blockTokens - s.firstBlock
}

func (p *DraftWindowKVPool) Append(seq, tokens int) (int, error) {
	if p == nil || p.seqs == nil {
		return 0, fmt.Errorf("%w: uninitialized pool", ErrDraftWindowKVConfig)
	}
	if tokens < 1 {
		return 0, fmt.Errorf("%w: append of %d tokens", ErrDraftWindowKVConfig, tokens)
	}
	old := p.seqs[seq]
	next := draftWindowSeq{firstBlock: old.firstBlock, end: old.end + tokens}
	// The step's first new position attends back to old.end-(window-1).
	if oldest := old.end - (p.window - 1); oldest > 0 {
		if b := oldest / p.blockTokens; b > next.firstBlock {
			next.firstBlock = b
		}
	}
	held := old.blocks(p.blockTokens)
	need := next.blocks(p.blockTokens)
	if p.used-held+need > p.capacity {
		return 0, fmt.Errorf("%w: sequence %d needs %d blocks, %d of %d free", ErrDraftWindowKVBudget, seq, need, p.capacity-p.used+held, p.capacity)
	}
	released := next.firstBlock - old.firstBlock
	p.seqs[seq] = next
	p.used += need - held
	p.evicted += released
	return released, nil
}

// Release frees every block seq holds and returns the count.
func (p *DraftWindowKVPool) Release(seq int) int {
	if p == nil {
		return 0
	}
	s, ok := p.seqs[seq]
	if !ok {
		return 0
	}
	held := s.blocks(p.blockTokens)
	delete(p.seqs, seq)
	p.used -= held
	return held
}

func (p *DraftWindowKVPool) Retained(seq int) (start, end int, ok bool) {
	if p == nil {
		return 0, 0, false
	}
	s, ok := p.seqs[seq]
	if !ok {
		return 0, 0, false
	}
	return s.firstBlock * p.blockTokens, s.end, true
}

// SeqBlocks is the number of blocks seq currently holds.
func (p *DraftWindowKVPool) SeqBlocks(seq int) int {
	if p == nil {
		return 0
	}
	s, ok := p.seqs[seq]
	if !ok {
		return 0
	}
	return s.blocks(p.blockTokens)
}

// Used is the number of blocks held across all sequences.
func (p *DraftWindowKVPool) Used() int {
	if p == nil {
		return 0
	}
	return p.used
}

// Capacity is the group's own block budget.
func (p *DraftWindowKVPool) Capacity() int {
	if p == nil {
		return 0
	}
	return p.capacity
}

// Evicted is the running count of blocks the sliding window has released.
func (p *DraftWindowKVPool) Evicted() int {
	if p == nil {
		return 0
	}
	return p.evicted
}

type DraftTargetKVPrefixShare struct {
	plan           DraftWindowKVPlan
	pool           *DraftWindowKVPool
	embeddingAlias *EmbeddingTable
	totalBlocks    int
	sharedPrefix   int
	w3CopyBytes    int64
}

func NewDraftTargetKVPrefixShare(target *Model, drafter EmbeddingTableIdentity, totalBlocks, draftSeqs, window, blockTokens, maxStepTokens int) (*DraftTargetKVPrefixShare, error) {
	plan, err := PlanDraftWindowKV(totalBlocks, draftSeqs, window, blockTokens, maxStepTokens)
	if err != nil {
		return nil, err
	}
	pool, err := NewDraftWindowKVPool(window, blockTokens, plan.DraftBlocks)
	if err != nil {
		return nil, err
	}
	var alias *EmbeddingTable
	if target != nil {
		alias, err = target.AliasDrafterEmbeddingTable(drafter)
		if err != nil {
			return nil, err
		}
	}
	return &DraftTargetKVPrefixShare{
		plan:           plan,
		pool:           pool,
		embeddingAlias: alias,
		totalBlocks:    totalBlocks,
	}, nil
}

func (s *DraftTargetKVPrefixShare) AttachSharedPrefixBlocks(blocks int) error {
	if s == nil {
		return fmt.Errorf("%w: nil prefix share", ErrDraftWindowKVConfig)
	}
	if blocks < 0 || blocks > s.plan.TargetBlocks {
		return fmt.Errorf("%w: shared prefix blocks=%d outside [0, %d]", ErrDraftWindowKVBudget, blocks, s.plan.TargetBlocks)
	}
	s.sharedPrefix = blocks
	return nil
}

func (s *DraftTargetKVPrefixShare) AppendDraftTokens(seq, tokens int) (int, error) {
	if s == nil || s.pool == nil {
		return 0, fmt.Errorf("%w: uninitialized prefix share", ErrDraftWindowKVConfig)
	}
	return s.pool.Append(seq, tokens)
}

// ReleaseSeq releases seq's windowed draft blocks.
func (s *DraftTargetKVPrefixShare) ReleaseSeq(seq int) int {
	if s == nil || s.pool == nil {
		return 0
	}
	return s.pool.Release(seq)
}

func (s *DraftTargetKVPrefixShare) W7DuplicateRatio() float64 {
	if s == nil || s.totalBlocks <= 0 || s.pool == nil {
		return 0
	}
	return float64(s.pool.Used()) / float64(s.totalBlocks)
}

// W3CopyBytes reports copy bytes incurred by draft/target prefix sharing (0).
func (s *DraftTargetKVPrefixShare) W3CopyBytes() int64 {
	if s == nil {
		return 0
	}
	return s.w3CopyBytes
}

// SharedPrefixBlocks returns the number of target prefix blocks shared zero-copy.
func (s *DraftTargetKVPrefixShare) SharedPrefixBlocks() int {
	if s == nil {
		return 0
	}
	return s.sharedPrefix
}

// EmbeddingAlias returns the aliased drafter embedding table, if attached.
func (s *DraftTargetKVPrefixShare) EmbeddingAlias() *EmbeddingTable {
	if s == nil {
		return nil
	}
	return s.embeddingAlias
}

// Plan returns the disjoint target/draft block budget split.
func (s *DraftTargetKVPrefixShare) Plan() DraftWindowKVPlan { return s.plan }

// Pool returns the underlying windowed draft KV pool.
func (s *DraftTargetKVPrefixShare) Pool() *DraftWindowKVPool { return s.pool }
