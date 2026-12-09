package compute

import (
	"slices"
	"strings"
	"sync/atomic"
)

type HotReloadSlotSpec struct {
	SlotID           int      `json:"slot_id"`
	Op               string   `json:"op"`
	DefaultSymbol    string   `json:"default_symbol"`
	ABISignature     string   `json:"abi_signature"`
	ModelFamilies    []string `json:"model_families"`
	Backends         []string `json:"backends"`
	DefaultParityTol float64  `json:"default_parity_tol"`
	WitnessScope     string   `json:"witness_scope"`
}

var hotReloadCatalog = [cudaHRSlotCount]HotReloadSlotSpec{
	{
		SlotID:           cudaHRSlotRMSNorm,
		Op:               cudaHROpNames[cudaHRSlotRMSNorm],
		DefaultSymbol:    defaultCUDAHotReloadSymbol(cudaHROpNames[cudaHRSlotRMSNorm]),
		ABISignature:     "void(const float*, const float*, float*, int, int, float)",
		ModelFamilies:    []string{"dense", "qwen", "qwen35", "llama", "inkling2"},
		Backends:         []string{"cuda"},
		DefaultParityTol: 1e-4,
		WitnessScope:     "decode_step",
	},
	{
		SlotID:           cudaHRSlotSwiGLU,
		Op:               cudaHROpNames[cudaHRSlotSwiGLU],
		DefaultSymbol:    defaultCUDAHotReloadSymbol(cudaHROpNames[cudaHRSlotSwiGLU]),
		ABISignature:     "void(const float*, const float*, float*, int)",
		ModelFamilies:    []string{"dense", "qwen", "llama"},
		Backends:         []string{"cuda"},
		DefaultParityTol: 1e-4,
		WitnessScope:     "decode_step",
	},
	{
		SlotID:           cudaHRSlotAdd,
		Op:               cudaHROpNames[cudaHRSlotAdd],
		DefaultSymbol:    defaultCUDAHotReloadSymbol(cudaHROpNames[cudaHRSlotAdd]),
		ABISignature:     "void(float*, const float*, int)",
		ModelFamilies:    []string{"dense", "qwen", "qwen35", "llama", "inkling2"},
		Backends:         []string{"cuda"},
		DefaultParityTol: 1e-4,
		WitnessScope:     "decode_step",
	},
	{
		SlotID:           cudaHRSlotArgmax,
		Op:               cudaHROpNames[cudaHRSlotArgmax],
		DefaultSymbol:    defaultCUDAHotReloadSymbol(cudaHROpNames[cudaHRSlotArgmax]),
		ABISignature:     "void(const float*, int, int*)",
		ModelFamilies:    []string{"dense", "qwen", "llama"},
		Backends:         []string{"cuda"},
		DefaultParityTol: 0,
		WitnessScope:     "sampling",
	},
	{
		SlotID:           cudaHRSlotQ4KGEMV,
		Op:               cudaHROpNames[cudaHRSlotQ4KGEMV],
		DefaultSymbol:    defaultCUDAHotReloadSymbol(cudaHROpNames[cudaHRSlotQ4KGEMV]),
		ABISignature:     "void(const unsigned char*, const float2*, const float*, float*, int, int, int)",
		ModelFamilies:    []string{"dense", "qwen", "llama"},
		Backends:         []string{"cuda"},
		DefaultParityTol: 1e-4,
		WitnessScope:     "decode_step",
	},
	{
		SlotID:           cudaHRSlotQ80GEMV,
		Op:               cudaHROpNames[cudaHRSlotQ80GEMV],
		DefaultSymbol:    defaultCUDAHotReloadSymbol(cudaHROpNames[cudaHRSlotQ80GEMV]),
		ABISignature:     "void(const signed char*, const float*, const signed char*, const float*, float*, int, int, int, int)",
		ModelFamilies:    []string{"dense", "qwen", "llama", "inkling2"},
		Backends:         []string{"cuda"},
		DefaultParityTol: 1e-4,
		WitnessScope:     "decode_step",
	},
	{
		SlotID:           cudaHRSlotRoPE,
		Op:               cudaHROpNames[cudaHRSlotRoPE],
		DefaultSymbol:    defaultCUDAHotReloadSymbol(cudaHROpNames[cudaHRSlotRoPE]),
		ABISignature:     "void(float*, int, int, int, double)",
		ModelFamilies:    []string{"dense", "qwen", "llama"},
		Backends:         []string{"cuda"},
		DefaultParityTol: 1e-4,
		WitnessScope:     "decode_step",
	},
	{
		SlotID:           cudaHRSlotFlashAttention,
		Op:               cudaHROpNames[cudaHRSlotFlashAttention],
		DefaultSymbol:    defaultCUDAHotReloadSymbol(cudaHROpNames[cudaHRSlotFlashAttention]),
		ABISignature:     "void(const float*, const float*, const float*, float*, int, int, int, int, float)",
		ModelFamilies:    []string{"dense", "qwen", "llama"},
		Backends:         []string{"cuda"},
		DefaultParityTol: 1e-4,
		WitnessScope:     "attention",
	},
	{
		SlotID:           cudaHRSlotGDNDecode,
		Op:               cudaHROpNames[cudaHRSlotGDNDecode],
		DefaultSymbol:    defaultCUDAHotReloadSymbol(cudaHROpNames[cudaHRSlotGDNDecode]),
		ABISignature:     "void(const float*, const float*, const float*, const float*, const float*, float*, const float*, const float*, float*, int, int, int, int, float)",
		ModelFamilies:    []string{"qwen35"},
		Backends:         []string{"cuda"},
		DefaultParityTol: 1e-4,
		WitnessScope:     "decode_step",
	},
	{
		SlotID:           cudaHRSlotRoutedExpertGEMV,
		Op:               cudaHROpNames[cudaHRSlotRoutedExpertGEMV],
		DefaultSymbol:    defaultCUDAHotReloadSymbol(cudaHROpNames[cudaHRSlotRoutedExpertGEMV]),
		ABISignature:     "void(const uint8_t*, const uint8_t*, const int*, const float*, int, float*, int, int, int, const float*, int, double, double)",
		ModelFamilies:    []string{"inkling2"},
		Backends:         []string{"cuda"},
		DefaultParityTol: 1e-4,
		WitnessScope:     "moe_decode",
	},
	{
		SlotID:           cudaHRSlotQKNormRoPECache,
		Op:               cudaHROpNames[cudaHRSlotQKNormRoPECache],
		DefaultSymbol:    defaultCUDAHotReloadSymbol(cudaHROpNames[cudaHRSlotQKNormRoPECache]),
		ABISignature:     "void(const float*, const float*, const float*, const float*, const float*, float*, float*, float*, float*, int, int, int, int, int, int, float, double)",
		ModelFamilies:    []string{"qwen35"},
		Backends:         []string{"cuda"},
		DefaultParityTol: 1e-4,
		WitnessScope:     "kv_cache",
	},
	{
		SlotID:           cudaHRSlotPLEHash,
		Op:               cudaHROpNames[cudaHRSlotPLEHash],
		DefaultSymbol:    defaultCUDAHotReloadSymbol(cudaHROpNames[cudaHRSlotPLEHash]),
		ABISignature:     "void(const int64_t*, const int64_t*, const int32_t*, const int64_t*, const int64_t*, const int64_t*, int64_t*, int, int, int, int, int, int, int64_t)",
		ModelFamilies:    []string{"qwen4exp"},
		Backends:         []string{"cuda"},
		DefaultParityTol: 0,
		WitnessScope:     "embedding",
	},
	{
		SlotID:           cudaHRSlotQ4KMMVQ,
		Op:               cudaHROpNames[cudaHRSlotQ4KMMVQ],
		DefaultSymbol:    defaultCUDAHotReloadSymbol(cudaHROpNames[cudaHRSlotQ4KMMVQ]),
		ABISignature:     "void(const void*, const void*, float*, int, int)",
		ModelFamilies:    []string{"dense", "qwen", "llama"},
		Backends:         []string{"cuda"},
		DefaultParityTol: 1e-4,
		WitnessScope:     "decode_step",
	},
	{
		SlotID:           cudaHRSlotQ6KLMHead,
		Op:               cudaHROpNames[cudaHRSlotQ6KLMHead],
		DefaultSymbol:    defaultCUDAHotReloadSymbol(cudaHROpNames[cudaHRSlotQ6KLMHead]),
		ABISignature:     "void(const unsigned char*, const float*, float*, int, int, int)",
		ModelFamilies:    []string{"dense", "qwen", "llama"},
		Backends:         []string{"cuda"},
		DefaultParityTol: 1e-4,
		WitnessScope:     "lm_head",
	},
	{
		SlotID:           cudaHRSlotGDNSSMDecode,
		Op:               cudaHROpNames[cudaHRSlotGDNSSMDecode],
		DefaultSymbol:    defaultCUDAHotReloadSymbol(cudaHROpNames[cudaHRSlotGDNSSMDecode]),
		ABISignature:     "void(const float*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, float*, float*, int, int, int, int, float)",
		ModelFamilies:    []string{"qwen35"},
		Backends:         []string{"cuda"},
		DefaultParityTol: 1e-4,
		WitnessScope:     "decode_step",
	},
	{
		SlotID:           cudaHRSlotQ4KMMQPrefill,
		Op:               cudaHROpNames[cudaHRSlotQ4KMMQPrefill],
		DefaultSymbol:    defaultCUDAHotReloadSymbol(cudaHROpNames[cudaHRSlotQ4KMMQPrefill]),
		ABISignature:     "void(const unsigned char*, const float*, float*, int, int, int)",
		ModelFamilies:    []string{"dense", "qwen", "llama"},
		Backends:         []string{"cuda"},
		DefaultParityTol: 1e-4,
		WitnessScope:     "prefill",
	},
	{
		SlotID:           cudaHRSlotCascadeAttend,
		Op:               cudaHROpNames[cudaHRSlotCascadeAttend],
		DefaultSymbol:    defaultCUDAHotReloadSymbol(cudaHROpNames[cudaHRSlotCascadeAttend]),
		ABISignature:     "void(const float*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, float*, const float*, int, int, int, int, int, int, int, int, int, float, int, int, long long, long long, long long, long long, long long, long long, long long)",
		ModelFamilies:    []string{"inkling2"},
		Backends:         []string{"cuda"},
		DefaultParityTol: 1e-4,
		WitnessScope:     "attention",
	},
	{
		SlotID:           cudaHRSlotQ80MMQPrefill,
		Op:               cudaHROpNames[cudaHRSlotQ80MMQPrefill],
		DefaultSymbol:    defaultCUDAHotReloadSymbol(cudaHROpNames[cudaHRSlotQ80MMQPrefill]),
		ABISignature:     "void(const signed char*, const float*, const float*, float*, int, int, int, int)",
		ModelFamilies:    []string{"dense", "qwen", "llama"},
		Backends:         []string{"cuda"},
		DefaultParityTol: 1e-4,
		WitnessScope:     "prefill",
	},
	{
		SlotID:           cudaHRSlotInkling2IQExpertGEMV,
		Op:               cudaHROpNames[cudaHRSlotInkling2IQExpertGEMV],
		DefaultSymbol:    defaultCUDAHotReloadSymbol(cudaHROpNames[cudaHRSlotInkling2IQExpertGEMV]),
		ABISignature:     "void(int, const uint8_t*, const int*, const float*, int, float*, int, int, const float*, int, double, double)",
		ModelFamilies:    []string{"inkling2"},
		Backends:         []string{"cuda"},
		DefaultParityTol: 1e-4,
		WitnessScope:     "moe_decode",
	},
	{
		SlotID:           cudaHRSlotInkling2AttendDecode,
		Op:               cudaHROpNames[cudaHRSlotInkling2AttendDecode],
		DefaultSymbol:    defaultCUDAHotReloadSymbol(cudaHROpNames[cudaHRSlotInkling2AttendDecode]),
		ABISignature:     "void(const float*, const float*, const float*, const float*, const void*, const void*, double*, float*, const float*, int, int, int, int, int, int, int, float, const void*, const void*, int)",
		ModelFamilies:    []string{"inkling2"},
		Backends:         []string{"cuda"},
		DefaultParityTol: 1e-4,
		WitnessScope:     "attention",
	},
}

func cloneSlotSpec(s HotReloadSlotSpec) HotReloadSlotSpec {
	s.ModelFamilies = slices.Clone(s.ModelFamilies)
	s.Backends = slices.Clone(s.Backends)
	return s
}

func hotReloadSlotSpec(slot int) (HotReloadSlotSpec, bool) {
	if slot < 0 || slot >= len(hotReloadCatalog) {
		return HotReloadSlotSpec{}, false
	}
	return cloneSlotSpec(hotReloadCatalog[slot]), true
}

func HotReloadSlotCatalog() []HotReloadSlotSpec {
	out := make([]HotReloadSlotSpec, len(hotReloadCatalog))
	for i, s := range hotReloadCatalog {
		out[i] = cloneSlotSpec(s)
	}
	return out
}

func HotReloadSlotsForFamily(family string) []HotReloadSlotSpec {
	target := strings.TrimSpace(family)
	if target == "" {
		return nil
	}
	var out []HotReloadSlotSpec
	for _, s := range hotReloadCatalog {
		for _, f := range s.ModelFamilies {
			if strings.EqualFold(f, target) {
				out = append(out, cloneSlotSpec(s))
				break
			}
		}
	}
	return out
}

type GraphGenerationTracker struct {
	captured atomic.Uint64
	hasCap   atomic.Bool
}

func (t *GraphGenerationTracker) Stale(current uint64) bool {
	if !t.hasCap.Load() {
		return true
	}
	return t.captured.Load() != current
}

func (t *GraphGenerationTracker) MarkCaptured(gen uint64) {
	t.captured.Store(gen)
	t.hasCap.Store(true)
}

func (t *GraphGenerationTracker) Reset() {
	t.hasCap.Store(false)
	t.captured.Store(0)
}

func (t *GraphGenerationTracker) Current() uint64 {
	if !t.hasCap.Load() {
		return 0
	}
	return t.captured.Load()
}
