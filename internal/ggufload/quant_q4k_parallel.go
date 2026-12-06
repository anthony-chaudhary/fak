package ggufload

import (
	"context"

	"github.com/anthony-chaudhary/fak/internal/model"
)

func LoadModelQ4KParallel(ctx context.Context, path string, p *LoadProfiler, pcfg ParallelGGUFConfig, opts ...Q4KLoadOption) (*model.Model, error) {
	return loadModelQ4KProfileOptionsContext(ctx, path, p, func(pth string) (*WeightSource, error) {
		return OpenWeightsParallel(pth, pcfg)
	}, opts...)
}
