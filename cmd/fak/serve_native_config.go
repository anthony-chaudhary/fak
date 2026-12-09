package main

import (
	"flag"
	"fmt"
	"os"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/cohortbatch"
	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/modelengine"
)

const (
	defaultCUDACoalesceGap     = 2 * time.Millisecond
	defaultCUDACoalesceMaxWait = 10 * time.Millisecond
	serveCoalesceGapEnv        = "FAK_SERVE_COALESCE_GAP_MS"
)

func resolveServeCoalesceWindow(backend string, genericDenseCohort bool) (time.Duration, time.Duration) {
	if raw := strings.TrimSpace(os.Getenv(serveCoalesceGapEnv)); raw != "" {
		var gap time.Duration
		if ms, err := strconv.Atoi(raw); err == nil {
			if ms <= 0 {
				return 0, 0
			}
			gap = time.Duration(ms) * time.Millisecond
		} else if parsed, err := time.ParseDuration(raw); err == nil {
			if parsed <= 0 {
				return 0, 0
			}
			gap = parsed
		} else {
			return 0, 0
		}
		if gap > cohortbatch.MaxDuration {
			gap = cohortbatch.MaxDuration
		}
		maxWait := min(max(cohortbatch.DefaultMaxWait, gap), cohortbatch.MaxDuration)
		return gap, maxWait
	}
	if genericDenseCohort {
		return cohortbatch.DefaultGap, cohortbatch.DefaultMaxWait
	}
	if backend == kvBackendCUDA {
		return defaultCUDACoalesceGap, defaultCUDACoalesceMaxWait
	}
	return 0, 0
}

var (
	configureNativePrefixProfile         = model.SetPrefixProfilePath
	configureNativeVulkanQ4K             = compute.ConfigureVulkanQ4K
	configureNativeQ4KSlab               = modelengine.SetQ4KGateUpOutputSlab
	configureNativeV41PrefillSumReadback = model.SetV41PrefillSumReadback
	configureNativeQwen35SplitPrefill    = model.SetQwen35SplitPrefill
)

type nativeControlFlags struct {
	prefillChunk          *int
	qwen35GDNSequence     *bool
	q4kGateUpSlab         *bool
	v41PrefillSumReadback *bool
	kvPrecision           *string
	prefixProfile         *string
	vulkanQ4KProfile      *bool
	vulkanStageQ4K        *bool
}

type nativeControlConfig struct {
	Planner               agent.InKernelPlannerConfig
	PrefixProfile         string
	VulkanQ4KProfile      bool
	VulkanStageQ4K        bool
	V41PrefillSumReadback bool
	// Qwen35SplitPrefill is the --qwen35-split-prefill switch (default off).
	Qwen35SplitPrefill bool
}

func registerNativeControlFlags(fs *flag.FlagSet) nativeControlFlags {
	return nativeControlFlags{
		prefillChunk:          fs.Int(nativeQwenQ4KPrefillChunkFlag, defaultNativeQwenQ4KPrefillChunk, "Qwen Q4_K prefill chunk ceiling in tokens (64..8192; default 512). Validated before model load and stamped into native receipts."),
		qwen35GDNSequence:     fs.Bool("native-qwen35-metal-gdn-sequence", false, "enable the experimental Qwen3.5 Metal GDN preprojected sequence path"),
		q4kGateUpSlab:         fs.Bool("native-q4k-gateup-slab", false, "reuse the bounded Q4_K gate/up output slab within each native session"),
		v41PrefillSumReadback: fs.Bool("native-v41-prefill-sum-readback", false, "enable experimental bounded DeepSeek V4.1 prefill routed-expert sum readback"),
		kvPrecision:           fs.String("kv-precision", "", "KV cache storage tier: f32 (default, exact), q8_0 (host: f32 pre-RoPE K + q8_0 K/V; ~2x more context), q4_0 (group-32 4-bit K/V; ~7x less KV memory than f32), or fp16/bf16 (--backend cuda: f32 pre-RoPE K + 16-bit K/V halves KV bytes/token; opt-in until the typed single-token decode load is fixed). Also settable via FAK_UP_KV_PRECISION. On CUDA the 16-bit tiers route prompt attention through the typed kernel; the split-KV chunked-prefill panel (prefix>=1024) runs only on the f32 tier."),
		prefixProfile:         fs.String("native-prefix-profile", "", "write native prefix-cache operation profiles to this JSONL path"),
		vulkanQ4KProfile:      fs.Bool("vulkan-q4k-profile", false, "enable Vulkan Q4_K timing profiles (requires a Vulkan backend)"),
		vulkanStageQ4K:        fs.Bool("vulkan-stage-q4k", false, "use Vulkan host-visible Q4_K staging (requires a Vulkan backend)"),
	}
}

func registerGuardNativeControlFlags(fs *flag.FlagSet) nativeControlFlags {
	return registerNativeControlFlags(fs)
}

func (f nativeControlFlags) config() nativeControlConfig {
	prec, _ := resolveKVPrecisionValue(*f.kvPrecision)
	return nativeControlConfig{
		Planner: agent.InKernelPlannerConfig{
			QwenQ4KPrefillChunkTokens: *f.prefillChunk,
			Qwen35MetalGDNSequence:    *f.qwen35GDNSequence,
			Q4KGateUpOutputSlab:       *f.q4kGateUpSlab,
			KVPrecision:               prec,
		},
		V41PrefillSumReadback: *f.v41PrefillSumReadback,
		PrefixProfile:         *f.prefixProfile,
		VulkanQ4KProfile:      *f.vulkanQ4KProfile,
		VulkanStageQ4K:        *f.vulkanStageQ4K,
	}
}

func applyNativeControls(backend compute.Backend, cfg nativeControlConfig) error {
	configureNativePrefixProfile(cfg.PrefixProfile)
	configureNativeQ4KSlab(cfg.Planner.Q4KGateUpOutputSlab)
	configureNativeV41PrefillSumReadback(cfg.V41PrefillSumReadback)
	configureNativeQwen35SplitPrefill(cfg.Qwen35SplitPrefill)
	if !cfg.VulkanQ4KProfile && !cfg.VulkanStageQ4K {
		return nil
	}
	if !configureNativeVulkanQ4K(backend, cfg.VulkanQ4KProfile, cfg.VulkanStageQ4K) {
		return fmt.Errorf("--vulkan-q4k-profile/--vulkan-stage-q4k require an initialized Vulkan backend")
	}
	return nil
}

func serveNativeControlConfig(sf *serveFlags) nativeControlConfig {
	if sf == nil {
		return nativeControlConfig{}
	}
	gpuLayers := 0
	if sf.nativeGPULayers != nil {
		gpuLayers = *sf.nativeGPULayers
	}
	// Resolve the KV tier once so the planner receives the same enum the
	// validator accepted. An unset tier (flag and env both empty) then takes
	// the serve default for this run's KV storage owner: the explicit f32
	// enum on the CUDA store, the exact f32 zero value everywhere else.
	backendName := serveRequestedKVBackendName(sf)
	prec, _ := resolveKVPrecisionValue(*sf.kvPrecision)
	if prec == "" {
		prec = defaultServeKVPrecisionForBackend(backendName)
		if prec != "" {
			// Publish the default like an explicit tier so the fit-estimator seam
			// (serve_model_fit.go) charges the density the engine will realize.
			_ = os.Setenv("FAK_UP_KV_PRECISION", string(prec))
		}
	}
	var compactBudget int
	if sf.nativeCompactHistoryBudget != nil {
		compactBudget = *sf.nativeCompactHistoryBudget
	}
	genericDenseCohort := sf.nativeGenericDenseCohort != nil && *sf.nativeGenericDenseCohort
	coalesceGap, coalesceMaxWait := resolveServeCoalesceWindow(backendName, genericDenseCohort)
	return nativeControlConfig{
		Planner: agent.InKernelPlannerConfig{
			QwenQ4KPrefillChunkTokens: *sf.nativeQwenQ4KPrefillChunk,
			Qwen35MetalGDNSequence:    *sf.nativeQwen35MetalGDNSequence,
			Q4KGateUpOutputSlab:       *sf.nativeQ4KGateUpOutputSlab,
			DenseGPULayers:            gpuLayers,
			V41EngramLookAhead:        sf.nativeV41EngramLookAhead != nil && *sf.nativeV41EngramLookAhead,
			KVPrecision:               prec,
			// An explicit --native-compact-history-budget wins; 0 leaves the field
			// zero and serveNativePlannerConfigWithContext derives it from the
			// resolved window once that is known.
			CompactHistoryBudget: compactBudget,
			// Opt the resident serve chat planner into the SAME continuous-batch
			// decode coalescer `fak up` already wires (#1590), so N concurrent
			// same-prefix turns share one batched forward instead of serializing on
			// devMu (fak#13263). This is the structural gate only: the coalescer's
			// device half (Q4_K hybrid with Metal or an exact backend batch capability) decides at run time,
			// and a non-eligible model falls back to the byte-identical serial loop.
			BatchDecode:          true,
			CoalesceGap:          coalesceGap,
			CoalesceMaxWait:      coalesceMaxWait,
			CoalesceGenericDense: genericDenseCohort,
			UseModelCohortEngine: genericDenseCohort,
		},
		V41PrefillSumReadback: sf.nativeV41PrefillSumReadback != nil && *sf.nativeV41PrefillSumReadback,
		Qwen35SplitPrefill:    sf.qwen35SplitPrefill != nil && *sf.qwen35SplitPrefill,
		PrefixProfile:         *sf.nativePrefixProfile,
		VulkanQ4KProfile:      *sf.vulkanQ4KProfile,
		VulkanStageQ4K:        *sf.vulkanStageQ4K,
	}
}

func validateServeGenericDenseCohort(sf *serveFlags, m *model.Model, backend compute.Backend, metal bool) error {
	if sf == nil || sf.nativeGenericDenseCohort == nil || !*sf.nativeGenericDenseCohort {
		return nil
	}
	const requirement = "--native-generic-dense-cohort requires a loaded host-CPU PreNorm dense Q8 model covered by the generic batch fast path"
	switch {
	case m == nil:
		return fmt.Errorf("%s (no in-kernel model is loaded)", requirement)
	case backend != nil:
		return fmt.Errorf("%s (--backend is not yet witnessed)", requirement)
	case metal:
		return fmt.Errorf("%s (Metal is not yet witnessed)", requirement)
	case serveKVPrecision() != compute.KVPrecisionF32:
		return fmt.Errorf("%s (requires f32 KV storage)", requirement)
	case !model.BatchDecodeFastPathOK(m.Cfg, true):
		return fmt.Errorf("%s (model shape is unsupported)", requirement)
	default:
		return nil
	}
}

func serveNativePlannerConfig(sf *serveFlags) agent.InKernelPlannerConfig {
	return serveNativeControlConfig(sf).Planner
}

// defaultServeKVPrecisionForBackend names the KV tier an unset --kv-precision
// resolves to for this serve's KV storage owner. The CUDA HAL store can realize
// 16-bit attended K/V (internal/compute/cuda_kv.go plus the typed
// store/load/attention kernels in compute/cuda/kv_precision.cuh), but the fp16
// DEFAULT shipped by 4dd000c1e regressed long-generation decode ~3.8x in
// interaction with per-request speculative.n_max:0 (draft-cap-0) request shapes
// [HW-WITNESSED raider-fak 2026-11-06: h2h-paired-qwen3-8-27b-q4_k_m-raider-fak-
// 20261106T0140Z-cuda.json / ...20261106T0222Z-cuda.json collapsed vs parent
// ...20261106T0343Z-cuda.json; knob isolation abba-20261106T015048Z-comparison.json
// shows f16 alone within noise - the collapse requires the n_max:0 route]. The
// CUDA default therefore returns the explicit f32 enum until the typed
// single-token decode load path is fixed (ticket
// cuda-kv-f16-typed-single-token-decode-load-20261106); fp16/bf16 stay opt-in
// via flag or FAK_UP_KV_PRECISION. Every other owner keeps the historical
// exact-f32 zero value (host, Metal, and every other HAL store hold f32 rows).
func defaultServeKVPrecisionForBackend(backend string) model.KVPrecision {
	if backend == kvBackendCUDA {
		return model.KVPrecisionFP32
	}
	return ""
}

// serveRequestedKVBackendName reports the KV storage owner a serve run resolves
// to: an explicit --backend wins FAK_BACKEND, mirroring resolveServeBackendSelection,
// and an omitted or "auto" request resolves through that same selection seam.
// Automatic selection can now pick the CUDA store (when its detected arch is
// covered), so the pre-lookup request alone no longer answers which store will
// serve. Only the CUDA store matters to the KV default (explicit f32 enum until
// the fp16 decode-load fix lands); every other owner keeps the historical
// exact-f32 zero value.
func serveRequestedKVBackendName(sf *serveFlags) string {
	requested := ""
	if sf != nil && sf.backendName != nil {
		requested = strings.ToLower(strings.TrimSpace(*sf.backendName))
	}
	if requested == "" {
		requested = strings.ToLower(strings.TrimSpace(os.Getenv("FAK_BACKEND")))
	}
	if requested == "" || requested == serveBackendAuto {
		if sel, err := resolveServeBackendSelection(requested, "", runtime.GOOS, lookupRegisteredServeBackend, probeServeCUDAArchCoverage); err == nil && sel.backend != nil {
			return serveKVBackendName(sel.backend.Name(), false)
		}
		return kvBackendHost
	}
	return serveKVBackendName(requested, false)
}

// resolveKVPrecisionValue maps the serve --kv-precision flag (with the documented
// FAK_UP_KV_PRECISION env fallback) to a model.KVPrecision tier. An empty value
// resolves to the exact f32 default; an unknown token is reported as parses=false so
// the caller can refuse at flag-validation time rather than silently serving f32.
func resolveKVPrecisionValue(flagValue string) (model.KVPrecision, bool) {
	raw := strings.TrimSpace(flagValue)
	if raw == "" {
		raw = strings.TrimSpace(os.Getenv("FAK_UP_KV_PRECISION"))
	}
	if raw == "" {
		// Return the zero value so an unset tier leaves InKernelPlannerConfig
		// byte-for-byte its historical zero. The planner reads "" as f32; the
		// serve path alone applies defaultServeKVPrecisionForBackend on top.
		return "", true
	}
	prec, err := model.ParseKVPrecision(raw)
	if err != nil {
		return "", false
	}
	// Publish the resolved tier so the fit-estimator seam (serve_model_fit.go) charges
	// the same density the engine will realize, without threading a param through every
	// sizing helper. An explicit f32 stays as the canonical tier.
	_ = os.Setenv("FAK_UP_KV_PRECISION", string(prec))
	return prec, true
}

// validateServeKVPrecision refuses an unknown --kv-precision token at serve startup,
// before any model load or listener bind, so a typo can never silently serve the
// wrong tier. An empty value (flag and env unset) is valid and means the serve
// default: the explicit f32 enum on a CUDA backend, the exact f32 zero value
// elsewhere.
func validateServeKVPrecision(flagValue string) error {
	if _, ok := resolveKVPrecisionValue(flagValue); !ok {
		raw := strings.TrimSpace(flagValue)
		if raw == "" {
			raw = strings.TrimSpace(os.Getenv("FAK_UP_KV_PRECISION"))
		}
		return fmt.Errorf("--kv-precision %q is invalid (want f32, q8_0, q4_0, fp16 or bf16)", raw)
	}
	return nil
}
