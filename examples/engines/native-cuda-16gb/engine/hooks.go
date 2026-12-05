package engine

import (
	"context"
	"os"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
	"github.com/anthony-chaudhary/fak/pkg/enginekit/runtime"
)

func OpenRuntime(ctx context.Context) (*runtime.Runtime, error) {
	cfg := runtime.Config{
		Backend:       runtime.BackendCUDA,
		ModelPath:     os.Getenv("FAK_MODEL_PATH"),
		GGUFPath:      os.Getenv("FAK_GGUF_PATH"),
		ContextWindow: 32768,
		MaxBatchSize:  8,
		KVBudgetMB:    12288,
	}
	rt, err := runtime.Open(ctx, cfg)
	if err != nil {
		cfg.Backend = runtime.BackendAuto
		return runtime.Open(ctx, cfg)
	}
	return rt, nil
}

func NewHooks(ctx context.Context) (enginekit.Hooks, func() error, error) {
	rt, err := OpenRuntime(ctx)
	if err != nil {
		return enginekit.Hooks{}, nil, err
	}
	return rt.Hooks(), rt.Close, nil
}
