package ggufload

import (
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

const routedExpertHostFallbackStage = "moe_prefill_expert_host_routed"

func init() {
	compute.DeclareHostFallbackStage(routedExpertHostFallbackStage)
}

func emptyQuantExpertSlotTensor(be compute.Backend, typ TensorType, dt compute.Dtype, shape []int, zeroRaw []byte) compute.Tensor {
	switch typ {
	case TensorQ2_K:
		return compute.NewQ2K(be, shape, zeroRaw)
	case TensorQ3_K:
		return compute.NewQ3K(be, shape, zeroRaw)
	case TensorQ4_K:
		return compute.NewQ4K(be, shape, zeroRaw)
	case TensorQ5_K:
		return compute.NewQ5K(be, shape, zeroRaw)
	case TensorQ6_K:
		return compute.NewQ6K(be, shape, zeroRaw)
	default:
		return compute.NewRawIQ(be, dt, shape, zeroRaw)
	}
}

func runHostRoutedExpertPairs(
	dt compute.Dtype,
	nexp int,
	demandPaged bool,
	readIDs func() ([]int32, error),
	runPair func(eid, pairIdx int) error,
	applyScale func() error,
) error {
	if demandPaged || nexp == 0 {
		return fmt.Errorf("routed expert prefill: expert dtype %s has no indexed kernel", dt)
	}
	compute.CountHostFallback(routedExpertHostFallbackStage)
	logFastPathFallbackOnce(routedExpertHostFallbackStage, "unindexed_dtype",
		fmt.Sprintf("expert dtype %v has no indexed kernel, so per-expert host-routed matvec runs for this tensor", dt))
	got, err := readIDs()
	if err != nil {
		return err
	}
	counts := make([]int, nexp)
	for _, rawID := range got {
		id := int(rawID)
		if id < 0 || id >= nexp {
			return fmt.Errorf("routed expert prefill: routed expert id %d out of range [0,%d)", id, nexp)
		}
		counts[id]++
	}
	offsets := make([]int, nexp+1)
	for eid, cnt := range counts {
		offsets[eid+1] = offsets[eid] + cnt
	}
	order := make([]int, len(got))
	cursor := make([]int, nexp)
	copy(cursor, offsets[:nexp])
	for pairIdx, rawID := range got {
		id := int(rawID)
		order[cursor[id]] = pairIdx
		cursor[id]++
	}
	for eid := 0; eid < nexp; eid++ {
		for idx := offsets[eid]; idx < offsets[eid+1]; idx++ {
			if err := runPair(eid, order[idx]); err != nil {
				return err
			}
		}
	}
	if applyScale != nil {
		return applyScale()
	}
	return nil
}
