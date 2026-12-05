package engine

import "github.com/anthony-chaudhary/fak/pkg/enginekit"

func BuildSpec() (enginekit.Engine, error) {
	return enginekit.New("native-cuda-16gb", "0.1.0").
		WithHardware(enginekit.HardwareTarget{
			Backend: "cuda",
			Device:  "rtx-16gb",
			VRAMGB:  16,
			Count:   1,
		}).
		WithModel(enginekit.ModelTarget{
			ID:            "qwen3.8-8b",
			Family:        "qwen3.8",
			Format:        "gguf",
			Quantization:  "q4_k_m",
			ContextWindow: 32768,
		}).
		WithUseCase(enginekit.UseCaseProfile{
			Audience:        "local-dev",
			UseCase:         "native-cuda-serving",
			Workload:        "interactive",
			LatencySLOMs:    40,
			PrivacyBoundary: "local-only",
		}).
		WithComponent(enginekit.Component{
			ID:         "cuda-fp16-kvmmu",
			Plane:      enginekit.PlaneKVMMU,
			PinMode:    enginekit.PinFollowRoot,
			Provenance: enginekit.Provenance{Source: "github.com/anthony-chaudhary/fak", Version: "v0.43.1-0.20260814184635-613a82b762e2"},
		}).
		WithComponent(enginekit.Component{
			ID:         "continuous-batch-scheduler",
			Plane:      enginekit.PlaneScheduler,
			PinMode:    enginekit.PinFollowRoot,
			Provenance: enginekit.Provenance{Source: "github.com/anthony-chaudhary/fak", Version: "v0.43.1-0.20260814184635-613a82b762e2"},
		}).
		WithInvariants(
			enginekit.Invariant{Name: "greedy-parity", Kind: "parity", Params: map[string]any{"min_greedy_parity": 1.0}},
			enginekit.Invariant{Name: "ctx-concurrency", Kind: "concurrency_context", Params: map[string]any{"min_context_window": 32768, "min_concurrency": 8}},
			enginekit.Invariant{Name: "vram-16gb-cap", Kind: "memory_envelope", Params: map[string]any{"max_vram_gb": 16.0}},
		).
		WithEvalGates(
			enginekit.ParityGate{MinGreedyParity: 1.0},
			enginekit.ConcurrencyContextGate{MinContextWindow: 32768, MinConcurrency: 8},
			enginekit.MemoryEnvelopeGate{MaxVRAMGB: 16.0},
		).
		Build()
}
