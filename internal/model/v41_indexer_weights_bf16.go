package model

import (
	"fmt"
	"math"
)

func v41IndexWeightsBF16(l int, projected []float32, dim, nHeads int) ([]float32, error) {
	return v41IndexWeightsBF16Device(l, projected, dim, nHeads, nil, nil)
}

func v41IndexWeightScale(dim, nHeads int) float32 {
	return float32(math.Pow(float64(dim), -0.5) * math.Pow(float64(nHeads), -0.5))
}

func v41IndexWeightsBF16Device(l int, projected []float32, dim, nHeads int, publish v41BF16BoundaryFunc, scaled v41IndexWeightScaleFunc) ([]float32, error) {
	const leaf = "indexer.weights_proj.weight"
	if dim <= 0 || nHeads <= 0 || len(projected) != nHeads {
		return nil, &V41ProjectionOperationError{
			Layer: l, Leaf: leaf, Stage: string(v41StageIndexer),
			Cause: v41StageErr(v41StageIndexer, l, fmt.Errorf("%w: invalid index weight geometry", ErrV41ForwardStage)),
		}
	}
	weights, err := v41IndexBF16Publish(l, leaf, "projection", projected, publish)
	if err != nil {
		return nil, err
	}
	scale := v41IndexWeightScale(dim, nHeads)
	if scaled != nil {
		out, err := scaled(l, weights, scale)
		if err != nil {
			return nil, err
		}
		if len(out) != len(weights) {
			return nil, &V41IndexWeightScaleOperationError{Layer: l, Cause: errV41IndexWeightScaleResult}
		}
		return out, nil
	}
	for h := range weights {
		weights[h] = float32(weights[h] * scale)
	}
	return v41IndexBF16Publish(l, leaf, "scaled weight", weights, publish)
}
