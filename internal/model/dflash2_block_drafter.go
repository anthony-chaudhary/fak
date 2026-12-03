package model

import (
	"errors"
	"slices"
)

var (
	// ErrDFlash2DrafterConfig refuses invalid depth, context window, or empty target taps.
	ErrDFlash2DrafterConfig = errors.New("model: invalid dflash2 block drafter config")
	// ErrDFlash2DrafterTapMismatch refuses target-layer tap batches whose layer count disagrees with config.
	ErrDFlash2DrafterTapMismatch = errors.New("model: dflash2 target tap layer count mismatch")
	// ErrDFlash2DrafterOutputShape refuses forward outputs whose draft hidden row count disagrees with depth.
	ErrDFlash2DrafterOutputShape = errors.New("model: dflash2 forward output shape mismatch")
	// ErrDFlash2DrafterCommitInvalid refuses negative or oversized commit counts.
	ErrDFlash2DrafterCommitInvalid = errors.New("model: dflash2 commit count invalid")
)

// DFlash2BlockDrafterConfig configures a DFlash2 block drafter.
type DFlash2BlockDrafterConfig struct {
	Depth          int
	MaskTokenID    uint32
	TargetLayerIDs []int
	ContextWindow  int
}

// DFlash2SharedTargetHead provides the target model's shared token embedding
// and shared LM head projection so the drafter owns neither table.
type DFlash2SharedTargetHead interface {
	EmbedTokens(tokens []uint32) [][]float32
	ProjectLogits(hidden []float32) []float32
}

// DFlash2BlockForwardInput is the single-forward input for one DFlash2 draft round.
type DFlash2BlockForwardInput struct {
	BlockEmbeddings [][]float32 // [depth+1][hidden] for [anchor, mask...]
	ConcatTaps      []float32   // concatenated target-layer taps for committed context
	ContextKVLen    int         // persistent committed context K/V rows before this round
}

// DFlash2BlockForwardOutput holds the drafter's single-forward hidden states
// for the depth mask positions; block K/V is ephemeral and dropped after the call.
type DFlash2BlockForwardOutput struct {
	DraftHidden [][]float32 // [depth][hidden]
	ContextRows int         // newly written persistent context K/V rows (0 on propose-only)
}

// DFlash2BlockRunner executes one drafter forward pass over [anchor, mask*depth].
type DFlash2BlockRunner interface {
	ForwardBlock(in DFlash2BlockForwardInput) (DFlash2BlockForwardOutput, error)
}

// DFlash2BlockDrafter implements the DFlash2 speculative block drafter:
// one forward over [anchor, mask*depth], conditioned on concatenated target
// layer taps, sharing target embedding + LM head, writing only committed
// context K/V and dropping block K/V so no rollback state is ever needed.
type DFlash2BlockDrafter struct {
	cfg          DFlash2BlockDrafterConfig
	head         DFlash2SharedTargetHead
	runner       DFlash2BlockRunner
	committedLen int
	contextKVLen int
}

// NewDFlash2BlockDrafter constructs a stateless-rollback DFlash2 block drafter.
func NewDFlash2BlockDrafter(cfg DFlash2BlockDrafterConfig, head DFlash2SharedTargetHead, runner DFlash2BlockRunner) (*DFlash2BlockDrafter, error) {
	if cfg.Depth <= 0 || cfg.ContextWindow <= 0 || len(cfg.TargetLayerIDs) == 0 || head == nil || runner == nil {
		return nil, ErrDFlash2DrafterConfig
	}
	cfgCopy := cfg
	cfgCopy.TargetLayerIDs = slices.Clone(cfg.TargetLayerIDs)
	return &DFlash2BlockDrafter{
		cfg:    cfgCopy,
		head:   head,
		runner: runner,
	}, nil
}

// ContextKVLen returns the number of persistent committed context K/V rows.
// Ephemeral block K/V rows are never retained here.
func (d *DFlash2BlockDrafter) ContextKVLen() int {
	return d.contextKVLen
}

// CommittedLen returns the total number of committed tokens observed.
func (d *DFlash2BlockDrafter) CommittedLen() int {
	return d.committedLen
}

// BuildBlockTokens constructs the [anchor, mask * depth] input sequence.
func (d *DFlash2BlockDrafter) BuildBlockTokens(anchor uint32) []uint32 {
	tokens := make([]uint32, 1+d.cfg.Depth)
	tokens[0] = anchor
	for i := 1; i < len(tokens); i++ {
		tokens[i] = d.cfg.MaskTokenID
	}
	return tokens
}

// Propose runs exactly one drafter forward pass over [anchor, mask*depth]
// conditioned on concatenated targetTaps, projects through the shared LM head,
// and returns Depth greedy draft tokens without mutating persistent context K/V.
func (d *DFlash2BlockDrafter) Propose(anchor uint32, targetTaps [][]float32) ([]uint32, error) {
	if len(targetTaps) != len(d.cfg.TargetLayerIDs) {
		return nil, ErrDFlash2DrafterTapMismatch
	}
	concat := concatTargetTaps(targetTaps)
	blockTokens := d.BuildBlockTokens(anchor)
	blockEmbs := d.head.EmbedTokens(blockTokens)
	if len(blockEmbs) != len(blockTokens) {
		return nil, ErrDFlash2DrafterOutputShape
	}

	out, err := d.runner.ForwardBlock(DFlash2BlockForwardInput{
		BlockEmbeddings: blockEmbs,
		ConcatTaps:      concat,
		ContextKVLen:    d.contextKVLen,
	})
	if err != nil {
		return nil, err
	}
	if len(out.DraftHidden) != d.cfg.Depth {
		return nil, ErrDFlash2DrafterOutputShape
	}

	draft := make([]uint32, d.cfg.Depth)
	for i, h := range out.DraftHidden {
		logits := d.head.ProjectLogits(h)
		if len(logits) == 0 {
			return nil, ErrDFlash2DrafterOutputShape
		}
		draft[i] = argmaxFloat32(logits)
	}
	// Block K/V is dropped by the runner; contextKVLen is unchanged until Commit.
	return draft, nil
}

// Commit absorbs acceptedCount newly committed tokens into the persistent
// context K/V length and trims to ContextWindow. Because block K/V was never
// persisted during Propose, partial acceptance needs no rollback state.
func (d *DFlash2BlockDrafter) Commit(acceptedCount int) error {
	if acceptedCount < 0 {
		return ErrDFlash2DrafterCommitInvalid
	}
	d.committedLen += acceptedCount
	d.contextKVLen += acceptedCount
	if d.contextKVLen > d.cfg.ContextWindow {
		d.contextKVLen = d.cfg.ContextWindow
	}
	return nil
}

func concatTargetTaps(taps [][]float32) []float32 {
	total := 0
	for _, t := range taps {
		total += len(t)
	}
	out := make([]float32, 0, total)
	for _, t := range taps {
		out = append(out, t...)
	}
	return out
}

func argmaxFloat32(vals []float32) uint32 {
	bestIdx := 0
	bestVal := vals[0]
	for i := 1; i < len(vals); i++ {
		if vals[i] > bestVal {
			bestVal = vals[i]
			bestIdx = i
		}
	}
	return uint32(bestIdx)
}
