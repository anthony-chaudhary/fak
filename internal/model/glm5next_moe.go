package model

import (
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/compute/slotstream"
)

type GLM5NextSlotStreamPlan struct {
	NumLayers     int
	SlotsPerLayer int
	Pool          *slotstream.MultiTensorSlotPool
	Engine        *slotstream.StreamEngine
}

func NewGLM5NextSlotStreamPlan(numMoELayers int) (*GLM5NextSlotStreamPlan, error) {
	return NewGLM5NextSlotStreamPlanForDevice(numMoELayers, 0)
}

func NewGLM5NextSlotStreamPlanForDevice(numMoELayers int, deviceVRAMBytes int64) (*GLM5NextSlotStreamPlan, error) {
	if numMoELayers <= 0 {
		numMoELayers = 42
	}
	pool, err := slotstream.NewMultiTensorSlotPoolForDevice(numMoELayers, slotstream.DefaultGLM5NextSlotsPerLayer, deviceVRAMBytes)
	if err != nil {
		return nil, fmt.Errorf("glm5next slotstream: %w", err)
	}
	return &GLM5NextSlotStreamPlan{
		NumLayers:     numMoELayers,
		SlotsPerLayer: slotstream.DefaultGLM5NextSlotsPerLayer,
		Pool:          pool,
		Engine:        slotstream.NewStreamEngine(pool),
	}, nil
}

type GLM5NextExpertSource interface {
	ExpertBytes(layer, expert int) ([]byte, error)
}

type GLM5NextExpertCodec interface {
	Decode(slotData []byte, inDim, interDim int) (GLM5NextExpertWeight, error)
}

type GLM5NextStreamedMoEResult struct {
	Out    []float32
	Hits   int // routed experts already resident in a slot
	Misses int // routed experts paged in from the source this call
	Slots  int // preallocated slots per layer (the working-set ceiling)
	Layer  int
}

func ExecuteGLM5NextStreamedMoE(
	layer int,
	x []float32,
	route GLM5NextMoERouteResult,
	shared GLM5NextExpertWeight,
	inDim, interDim int,
	plan *GLM5NextSlotStreamPlan,
	source GLM5NextExpertSource,
	codec GLM5NextExpertCodec,
	now int64,
) (GLM5NextStreamedMoEResult, error) {
	res := GLM5NextStreamedMoEResult{Out: make([]float32, inDim), Layer: layer}
	if plan == nil || plan.Engine == nil {
		return res, fmt.Errorf("glm5next slotstream: nil plan or engine")
	}
	pool := plan.Pool
	if pool == nil {
		pool = plan.Engine.Pool
	}
	if pool == nil {
		return res, fmt.Errorf("glm5next slotstream: nil pool")
	}
	res.Slots = plan.SlotsPerLayer

	// 1. Shared expert stays resident; it is never paged.
	if len(shared.WAct) > 0 {
		sharedOut := executeSwiGLU(x, shared.WAct, shared.WUp, shared.WDown, inDim, interDim)
		for i := 0; i < inDim; i++ {
			res.Out[i] += sharedOut[i]
		}
	}

	// 2. Routed experts: page each into a slot before executing.
	for i, expIdx := range route.ExpertIndices {
		if i >= len(route.Weights) {
			break
		}
		weight := route.Weights[i]
		if weight == 0 {
			continue
		}
		var slotData []byte
		var streamErr error
		eng := slotstream.NewStreamEngine(pool)
		eng.SourceStream = func(id int, dst []byte) error {
			if source != nil {
				data, err := source.ExpertBytes(layer, id)
				if err != nil {
					streamErr = fmt.Errorf("glm5next slotstream: source layer %d expert %d: %w", layer, id, err)
					return streamErr
				}
				if len(data) != len(dst) {
					streamErr = fmt.Errorf("glm5next slotstream: expert record %d bytes, want %d", len(data), len(dst))
					return streamErr
				}
				copy(dst, data)
			}
			slotData = dst
			return nil
		}
		hits, misses, _, err := eng.StreamPicks(layer, []int{expIdx}, now)
		if err != nil {
			if streamErr != nil {
				return res, streamErr
			}
			return res, fmt.Errorf("glm5next slotstream: no slot for layer %d expert %d", layer, expIdx)
		}
		res.Hits += hits
		res.Misses += misses

		if codec == nil {
			continue
		}
		if slotData == nil {
			slot, hit := pool.AcquireSlot(layer, expIdx, now)
			if slot == nil || !hit {
				return res, fmt.Errorf("glm5next slotstream: no resident slot for layer %d expert %d", layer, expIdx)
			}
			slotData = slot.Data
		}
		exp, err := codec.Decode(slotData, inDim, interDim)
		if err != nil {
			return res, fmt.Errorf("glm5next slotstream: decode layer %d expert %d: %w", layer, expIdx, err)
		}
		if len(exp.WAct) == 0 {
			continue
		}
		expOut := executeSwiGLU(x, exp.WAct, exp.WUp, exp.WDown, inDim, interDim)
		for j := 0; j < inDim; j++ {
			res.Out[j] += weight * expOut[j]
		}
	}

	return res, nil
}
