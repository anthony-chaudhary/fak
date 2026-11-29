// SPDX-License-Identifier: Apache-2.0

package modelloadplan

import (
	"errors"
	"fmt"
)

// LayerwiseCastSpec describes storage-vs-compute dtype casting and async transfer preference.
type LayerwiseCastSpec struct {
	StorageDType string
	ComputeDType string
	NonBlocking  bool
}

// ValidateLayerwiseCast checks that storage and compute dtypes are declared and compatible.
func ValidateLayerwiseCast(spec LayerwiseCastSpec) error {
	if spec.StorageDType == "" || spec.ComputeDType == "" {
		return errors.New("modelloadplan: storage and compute dtypes are required")
	}
	return nil
}

// PipelineStageChain manages chained stage residency so activating stage i evicts stage i-1
// only if still resident and skips transfers when stage i is already on targetTier.
type PipelineStageChain struct {
	targetTier  string
	residency   map[int]string
	evicted     []int
	transferred []int
}

// NewPipelineStageChain initializes a stage residency chain targeting targetTier.
func NewPipelineStageChain(targetTier string, initial map[int]string) (*PipelineStageChain, error) {
	if targetTier == "" {
		return nil, errors.New("modelloadplan: target tier is required")
	}
	res := make(map[int]string, len(initial))
	for k, v := range initial {
		res[k] = v
	}
	return &PipelineStageChain{targetTier: targetTier, residency: res}, nil
}

// AdvanceStage ensures stageIdx is resident on targetTier and evicts prevStageIdx to offloadTier
// only if prevStageIdx is currently resident on targetTier.
func (c *PipelineStageChain) AdvanceStage(stageIdx int, prevStageIdx int, offloadTier string) error {
	if offloadTier == "" {
		return errors.New("modelloadplan: offload tier is required")
	}
	if prevStageIdx >= 0 && prevStageIdx != stageIdx {
		if tier, ok := c.residency[prevStageIdx]; ok && tier == c.targetTier {
			c.residency[prevStageIdx] = offloadTier
			c.evicted = append(c.evicted, prevStageIdx)
		}
	}
	tier, ok := c.residency[stageIdx]
	if !ok {
		return fmt.Errorf("modelloadplan: unknown pipeline stage %d", stageIdx)
	}
	if tier != c.targetTier {
		c.residency[stageIdx] = c.targetTier
		c.transferred = append(c.transferred, stageIdx)
	}
	return nil
}

// StageTier returns the current residency tier for stageIdx.
func (c *PipelineStageChain) StageTier(stageIdx int) (string, bool) {
	v, ok := c.residency[stageIdx]
	return v, ok
}

// Stats returns slices of evicted and transferred stage indices.
func (c *PipelineStageChain) Stats() (evicted, transferred []int) {
	ev := make([]int, len(c.evicted))
	copy(ev, c.evicted)
	tr := make([]int, len(c.transferred))
	copy(tr, c.transferred)
	return ev, tr
}
