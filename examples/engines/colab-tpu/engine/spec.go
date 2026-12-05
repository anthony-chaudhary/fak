package engine

import "github.com/anthony-chaudhary/fak/pkg/enginekit"

func BuildSpec() (enginekit.Engine, error) {
	return enginekit.New("colab-tpu", "0.1.0").
		WithHardware(enginekit.HardwareTarget{
			Backend:      "tpu",
			Device:       "tpu-v5e-1",
			VRAMGB:       16,
			Count:        1,
			Interconnect: "ici",
		}).
		WithModel(enginekit.ModelTarget{
			ID:            "qwen3.8-8b",
			Family:        "qwen3.8",
			Format:        "safetensors",
			Quantization:  "bf16",
			ContextWindow: 32768,
		}).
		WithUseCase(enginekit.UseCaseProfile{
			Audience:        "research-notebook",
			UseCase:         "colab-tpu-serving",
			Workload:        "interactive",
			LatencySLOMs:    60,
			PrivacyBoundary: "tenant-scoped",
		}).
		WithComponent(enginekit.Component{
			ID:         "tpu-xla-kvmmu",
			Plane:      enginekit.PlaneKVMMU,
			PinMode:    enginekit.PinFollowRoot,
			Provenance: enginekit.Provenance{Source: "github.com/anthony-chaudhary/fak", Version: "v0.43.1-0.20260814184635-613a82b762e2"},
		}).
		WithComponent(enginekit.Component{
			ID:         "tpu-v5e-scheduler",
			Plane:      enginekit.PlaneScheduler,
			PinMode:    enginekit.PinFollowRoot,
			Provenance: enginekit.Provenance{Source: "github.com/anthony-chaudhary/fak", Version: "v0.43.1-0.20260814184635-613a82b762e2"},
		}).
		WithInvariants(
			enginekit.Invariant{Name: "greedy-parity", Kind: "parity", Params: map[string]any{"min_greedy_parity": 1.0}},
			enginekit.Invariant{Name: "ctx-concurrency", Kind: "concurrency_context", Params: map[string]any{"min_context_window": 32768, "min_concurrency": 4}},
			enginekit.Invariant{Name: "hbm-16gb-cap", Kind: "memory_envelope", Params: map[string]any{"max_vram_gb": 16.0}},
		).
		WithEvalGates(
			enginekit.ParityGate{MinGreedyParity: 1.0},
			enginekit.ConcurrencyContextGate{MinContextWindow: 32768, MinConcurrency: 4},
			enginekit.MemoryEnvelopeGate{MaxVRAMGB: 16.0},
		).
		Build()
}
