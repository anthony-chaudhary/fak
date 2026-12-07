package sotamatrix

import (
	"path"
	"sort"
	"strings"
)

type GeneralizedSeam struct {
	ID          string   `json:"id"`
	Slug        string   `json:"slug"`
	Title       string   `json:"title"`
	Category    string   `json:"category"`
	Rung        string   `json:"rung"`
	Symbols     []string `json:"symbols"`
	FileGlobs   []string `json:"file_globs"`
	Anchors     []string `json:"anchors"`
	WhenToReuse string   `json:"when_to_reuse"`
	OpSlugs     []string `json:"op_slugs,omitempty"`
}

var generalizedSeams = []GeneralizedSeam{
	{
		ID:       "G-INF-01",
		Slug:     "cascade-attention",
		Title:    "Zero-Copy Shared-Prefix Cascade Attention and CoW O(1) Fork",
		Category: "attention",
		Rung:     "R4_DEFAULT_GENERAL",
		Symbols:  []string{"CascadeArchHybrid", "CascadeModelSpec", "SharedPrefixLen"},
		FileGlobs: []string{
			"internal/compute/cascade_*.go",
			"internal/compute/cuda_cascade*.go",
			"internal/compute/metal_cascade*.go",
			"internal/ggufload/cascade_*.go",
		},
		Anchors: []string{
			"internal/compute/cascade_attention.go",
			"internal/ggufload/cascade_gqa.go",
		},
		WhenToReuse: "Shared system prefixes, multi-agent CoW prefix forks, or hybrid GQA/MLA cascade attention.",
		OpSlugs:     []string{"fused-attention"},
	},
	{
		ID:       "G-INF-02",
		Slug:     "moe-expert-cache",
		Title:    "Per-Layer VRAM MoE Expert Cache, Bulk-DMA Refill, and Wave Batching",
		Category: "moe",
		Rung:     "R4_DEFAULT_GENERAL",
		Symbols:  []string{"ExpertSlotPool", "MoEExpertBinder", "MoESpec"},
		FileGlobs: []string{
			"internal/compute/expert_slot_pool*.go",
			"internal/model/moe_expert_binder*.go",
			"internal/model/moe_hot_expert_residency*.go",
		},
		Anchors: []string{
			"internal/compute/expert_slot_pool.go",
			"internal/model/moe_expert_binder_waves.go",
			"internal/model/moe_hot_expert_residency.go",
		},
		WhenToReuse: "MoE expert VRAM LRU/SLRU/S3-FIFO slot caching, bulk-DMA refill, and wave-batched expert dispatch.",
		OpSlugs:     []string{"moe-expert-residency-ring", "moe-expert-dispatch"},
	},
	{
		ID:       "G-INF-03",
		Slug:     "vmm-weight-keeper",
		Title:    "CUDA VMM POSIX-FD Weight-Keeper and Pre-Warmed Standby",
		Category: "memory-io",
		Rung:     "R4_DEFAULT_GENERAL",
		Symbols:  []string{"GGUFTensorSlabManifest", "ValidateTensorSlabManifest", "LoadModelFromWeightKeeper"},
		FileGlobs: []string{
			"internal/ggufload/vmm_slab*.go",
			"internal/ggufload/inkling2loop_vmm_slab*.go",
			"cmd/fak/serve_vmm_keeper*.go",
		},
		Anchors: []string{
			"internal/ggufload/vmm_slab_manifest.go",
			"cmd/fak/serve_vmm_keeper.go",
		},
		WhenToReuse: "Zero-copy CUDA VMM tensor slab attachment, standby weight-keeper handoff, and fast warm restarts.",
	},
	{
		ID:       "G-INF-04",
		Slug:     "kv-prefix-store",
		Title:    "VRAM D2D Prefix Tier, V2 Binary Slab Disk Codec, and KVSpanCopier",
		Category: "kv-cache",
		Rung:     "R3_MULTI_MODEL_PROVEN",
		Symbols:  []string{"KVPageSnapshotStore", "EncodeKVPageSnapshotSlabV2", "KVSpanCopier"},
		FileGlobs: []string{
			"internal/compute/prefixstore_*.go",
			"internal/ggufload/prefixstore*.go",
		},
		Anchors: []string{
			"internal/compute/prefixstore_kv_copier.go",
			"internal/ggufload/prefixstore.go",
			"internal/ggufload/prefixstore_disk.go",
		},
		WhenToReuse: "Device-to-device KV prefix snapshots, CRC32C disk slab persistence, or cross-layout span copying.",
		OpSlugs:     []string{"kv-cache-paging"},
	},
	{
		ID:       "G-INF-05",
		Slug:     "moe-static-placement",
		Title:    "MoE Static Hybrid Placement and Quantized Prefill MMQ/MMID",
		Category: "moe",
		Rung:     "R4_DEFAULT_GENERAL",
		Symbols:  []string{"MoEModelSpec", "InstallMoEStaticPlacementWithSpec"},
		FileGlobs: []string{
			"internal/model/moe_static_placement*.go",
			"internal/model/v41_static_install*.go",
			"cmd/fak/serve_v41_static_placement*.go",
		},
		Anchors: []string{
			"internal/model/moe_static_placement.go",
			"internal/model/v41_static_install.go",
			"cmd/fak/serve_v41_static_placement.go",
		},
		WhenToReuse: "Static hybrid VRAM/RAM layer and expert placement parameterized by MoEModelSpec.",
		OpSlugs:     []string{"retained-q56-prompt-mmq"},
	},
	{
		ID:       "G-INF-06",
		Slug:     "low-bit-kv-dtype",
		Title:    "Low-Bit KV Cache Descriptor and Ingress Adapter (f32/f16/q8_0/fp8/nvfp4)",
		Category: "kv-cache",
		Rung:     "R3_MULTI_MODEL_PROVEN",
		Symbols:  []string{"KVDTypeDescriptor", "ResolveKVDType", "KVDTypeIngressAdapter"},
		FileGlobs: []string{
			"internal/ggufload/kv_dtype*.go",
			"internal/ggufload/serve_kv_dtype*.go",
			"internal/compute/cuda_kv_fp8*.go",
		},
		Anchors: []string{
			"internal/ggufload/kv_dtype.go",
			"internal/ggufload/serve_kv_dtype.go",
			"internal/compute/cuda_kv_fp8_qwen_ingress_qualification.go",
		},
		WhenToReuse: "Quantized KV cache sizing, dtype negotiation, and FP8/NVFP4 ingress qualification.",
		OpSlugs:     []string{"cuda-kv-fp8-storage", "kv-cache-transform-compression"},
	},
	{
		ID:       "G-INF-07",
		Slug:     "speculative-verifier",
		Title:    "Speculative Decoding Verifier and Forced-Span Committer",
		Category: "speculative",
		Rung:     "R3_MULTI_MODEL_PROVEN",
		Symbols:  []string{"SpeculativeDrafter", "SpeculativeTarget", "ForcedSpanCommitter", "RunSpeculativeVerifyLoop"},
		FileGlobs: []string{
			"internal/ggufload/draft_verifier*.go",
			"internal/model/draft_verifier*.go",
		},
		Anchors: []string{
			"internal/ggufload/draft_verifier.go",
			"internal/model/draft_verifier_qwen38_mtp.go",
		},
		WhenToReuse: "DFlash2, DSpark, or built-in MTP speculative draft/verify loops and span commits.",
		OpSlugs:     []string{"cuda-tree-verify-attention"},
	},
	{
		ID:       "G-INF-08",
		Slug:     "cohort-batch-ram-chunk",
		Title:    "Continuous Cohort Batching, Prefix Rewind, RAM Tier, and Prefill Chunking",
		Category: "batching",
		Rung:     "R3_MULTI_MODEL_PROVEN",
		Symbols:  []string{"cohortbatch.Engine", "PrefixRewindable", "HostRAMKVTier", "PrefillChunkPlanner"},
		FileGlobs: []string{
			"internal/cohortbatch/*.go",
			"internal/ggufload/prefix_rewind*.go",
			"internal/ggufload/host_ram_tier*.go",
			"internal/ggufload/prefill_chunk_planner*.go",
		},
		Anchors: []string{
			"internal/cohortbatch/engine.go",
			"internal/ggufload/prefix_rewind.go",
			"internal/ggufload/host_ram_tier.go",
			"internal/ggufload/prefill_chunk_planner.go",
		},
		WhenToReuse: "Concurrent request cohort batching, KV prefix rewind, host RAM tiering, or chunked prefill planning.",
		OpSlugs:     []string{"batched-prefill-panel"},
	},
	{
		ID:       "G-INF-09",
		Slug:     "parallel-h2d-upload",
		Title:    "Parallel H2D Weight Upload and NVMe Mmap Readahead",
		Category: "memory-io",
		Rung:     "R3_MULTI_MODEL_PROVEN",
		Symbols:  []string{"ParWeightUploader", "MmapReadaheadCursor", "ServeH2DUploadSummary"},
		FileGlobs: []string{
			"internal/ggufload/inkling2loop_par_upload*.go",
			"internal/ggufload/inkling2loop_upload_readahead*.go",
			"cmd/fak/serve_h2d_upload*.go",
		},
		Anchors: []string{
			"internal/ggufload/inkling2loop_par_upload.go",
			"internal/ggufload/inkling2loop_upload_readahead.go",
			"cmd/fak/serve_h2d_upload.go",
		},
		WhenToReuse: "Parallel host-to-device weight uploads and bounded NVMe mmap readahead during model startup.",
	},
	{
		ID:       "G-INF-10",
		Slug:     "device-budget-planner",
		Title:    "VRAM and Device Placement Budget Planner",
		Category: "memory-io",
		Rung:     "R3_MULTI_MODEL_PROVEN",
		Symbols:  []string{"DeviceBudgetSpec", "DevicePlacementPlan", "DeviceWorkspaceSpec"},
		FileGlobs: []string{
			"internal/ggufload/inkling2loop_device_budget*.go",
			"internal/model/minimax_m4_device_plan*.go",
		},
		Anchors: []string{
			"internal/ggufload/inkling2loop_device_budget.go",
			"internal/model/minimax_m4_device_plan.go",
		},
		WhenToReuse: "VRAM capacity planning, workspace reserve calculation, and multi-tier layer/expert budget splitting.",
	},
	{
		ID:       "G-INF-11",
		Slug:     "paged-gpudirect-swap",
		Title:    "Paged, CUDADirect, and GPUDirect KV and State Swap",
		Category: "kv-cache",
		Rung:     "R3_MULTI_MODEL_PROVEN",
		Symbols:  []string{"HybridPagedSwap", "GPUDirectKVDescriptor", "NVMeBlockMapping"},
		FileGlobs: []string{
			"internal/model/*paged_swap*.go",
			"internal/model/*cudadirect_swap*.go",
			"internal/model/*gpudirect_swap*.go",
		},
		Anchors: []string{
			"internal/model/qwen35_paged_swap.go",
			"internal/model/qwen38_cudadirect_swap.go",
			"internal/model/qwen38_gpudirect_swap.go",
		},
		WhenToReuse: "Paging hybrid linear/attention state to host RAM or NVMe block mappings across turns.",
		OpSlugs:     []string{"cuda-kv-swap-batch"},
	},
	{
		ID:       "G-INF-12",
		Slug:     "moe-prefill-window",
		Title:    "MoE Prefill Mass Pruning and Windowed Expert Streaming",
		Category: "moe",
		Rung:     "R4_DEFAULT_GENERAL",
		Symbols:  []string{"PruneMoEExpertsByMass", "SelectSalientTokens", "PlanExpertWindows"},
		FileGlobs: []string{
			"internal/ggufload/moe_prefill_window*.go",
		},
		Anchors: []string{
			"internal/ggufload/moe_prefill_window.go",
		},
		WhenToReuse: "Router-mass expert pruning, salience token selection, and windowed MoE prefill streaming.",
	},
	{
		ID:       "G-INF-13",
		Slug:     "fp4-moe-async-kv-packer",
		Title:    "FP4 MoE Weight Quant/LRU and Async FP8 KV Packer",
		Category: "moe",
		Rung:     "R3_MULTI_MODEL_PROVEN",
		Symbols:  []string{"FP4MoELRUConfig", "FP4MoEQuantizer", "KVBlockPacker", "AsyncKVPacker"},
		FileGlobs: []string{
			"internal/model/minimax_m4_fp4_moe*.go",
			"internal/model/minimax_m4_mflashkv_async*.go",
		},
		Anchors: []string{
			"internal/model/minimax_m4_fp4_moe.go",
			"internal/model/minimax_m4_mflashkv_async.go",
		},
		WhenToReuse: "FP4 MoE LRU/quantizer configuration and asynchronous FP8 KV block packing.",
	},
	{
		ID:       "G-INF-14",
		Slug:     "speculative-governor",
		Title:    "Speculative Governance (Adaptive Depth, Canary, Killswitch)",
		Category: "speculative",
		Rung:     "R4_DEFAULT_GENERAL",
		Symbols:  []string{"SpeculativeGovernor", "SpeculativeGovernorConfig", "SpeculativeDepthGovernor"},
		FileGlobs: []string{
			"internal/model/speculative_governor*.go",
		},
		Anchors: []string{
			"internal/model/speculative_governor.go",
		},
		WhenToReuse: "Concurrency-aware speculative draft depth adjustment, acceptance canarying, and auto-disable killswitches.",
	},
	{
		ID:       "G-INF-15",
		Slug:     "inkernel-decode-coordinator",
		Title:    "In-Kernel Decode Coordinators and Linear-State Prefix Cache",
		Category: "coordinator",
		Rung:     "R3_MULTI_MODEL_PROVEN",
		Symbols:  []string{"InKernelDecodeCoordinator", "InKernelDecodeSharePolicy", "LinearStatePrefixCache"},
		FileGlobs: []string{
			"internal/agent/inkernel_*.go",
			"internal/model/gdn_prefix_cache*.go",
			"internal/model/dense_prefix_snapshot*.go",
		},
		Anchors: []string{
			"internal/agent/inkernel_v41_batch.go",
			"internal/agent/inkernel_qwen_coordinator.go",
			"internal/model/gdn_prefix_cache.go",
			"internal/model/dense_prefix_snapshot.go",
		},
		WhenToReuse: "In-kernel decode coordination, shared-prefix session policies, and GDN/dense linear-state snapshots.",
	},
	{
		ID:       "G-INF-17",
		Slug:     "cuda-ptx-hot-reload",
		Title:    "In-Process CUDA PTX Kernel Hot-Reload and Kernel Slot Hot-Swap",
		Category: "hot-reload",
		Rung:     "R4_DEFAULT_GENERAL",
		Symbols:  []string{"CUDAHotReload", "KernelSlot", "fak engine reload", "POST /v1/fak/components/reload"},
		FileGlobs: []string{
			"internal/compute/cuda_hotreload_*.go",
			"internal/compute/kernel_slot*.go",
			"internal/compute/cuda/hotreload_ptx.cuh",
			"internal/compute/cuda/kernel_slot.cuh",
			"pkg/enginekit/kernel_slot*.go",
			"internal/gateway/components_cuda_reload*.go",
			"cmd/fak/engine_reload*.go",
		},
		Anchors: []string{
			"internal/compute/cuda_hotreload_types.go",
			"internal/compute/kernel_slot.go",
			"pkg/enginekit/kernel_slot.go",
			"internal/gateway/components_cuda_reload.go",
			"cmd/fak/engine_reload.go",
		},
		WhenToReuse: "Zero-restart CUDA PTX kernel iteration over resident VRAM weights with parity gating and rollback.",
	},
}

func cloneSeam(s GeneralizedSeam) GeneralizedSeam {
	s.Symbols = append([]string(nil), s.Symbols...)
	s.FileGlobs = append([]string(nil), s.FileGlobs...)
	s.Anchors = append([]string(nil), s.Anchors...)
	s.OpSlugs = append([]string(nil), s.OpSlugs...)
	return s
}

func Seams() []GeneralizedSeam {
	out := make([]GeneralizedSeam, len(generalizedSeams))
	for i, s := range generalizedSeams {
		out[i] = cloneSeam(s)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	return out
}

func SeamByKey(key string) (GeneralizedSeam, bool) {
	k := strings.ToLower(strings.TrimSpace(key))
	if k == "" {
		return GeneralizedSeam{}, false
	}
	for _, s := range generalizedSeams {
		if strings.ToLower(s.ID) == k || strings.ToLower(s.Slug) == k {
			return cloneSeam(s), true
		}
	}
	return GeneralizedSeam{}, false
}

func SeamsForPath(relPath string) []GeneralizedSeam {
	p := strings.TrimPrefix(strings.ReplaceAll(strings.TrimSpace(relPath), "\\", "/"), "./")
	if p == "" {
		return nil
	}
	var out []GeneralizedSeam
	for _, s := range generalizedSeams {
		if seamMatchesPath(s, p) {
			out = append(out, cloneSeam(s))
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	return out
}

func seamMatchesPath(s GeneralizedSeam, p string) bool {
	for _, a := range s.Anchors {
		if a == p || strings.HasSuffix(p, "/"+a) {
			return true
		}
	}
	for _, g := range s.FileGlobs {
		if matchSeamGlob(p, g) {
			return true
		}
	}
	return false
}

func matchSeamGlob(p, glob string) bool {
	g := strings.ReplaceAll(glob, "\\", "/")
	if strings.HasSuffix(g, "/*") {
		return strings.HasPrefix(p, strings.TrimSuffix(g, "*"))
	}
	ok, err := path.Match(g, p)
	return err == nil && ok
}

func MatchSeams(query string) []GeneralizedSeam {
	q := strings.TrimSpace(query)
	if q == "" {
		return Seams()
	}
	if s, ok := SeamByKey(q); ok {
		return []GeneralizedSeam{s}
	}
	if byPath := SeamsForPath(q); len(byPath) > 0 {
		return byPath
	}

	tokens := tokenizeSeamQuery(q)
	if len(tokens) == 0 {
		return nil
	}
	type scoredSeam struct {
		seam  GeneralizedSeam
		score int
	}
	var scored []scoredSeam
	lowerQ := strings.ToLower(q)
	for _, s := range generalizedSeams {
		sc := scoreSeam(s, lowerQ, tokens)
		if sc > 0 {
			scored = append(scored, scoredSeam{seam: cloneSeam(s), score: sc})
		}
	}
	sort.Slice(scored, func(i, j int) bool {
		if scored[i].score != scored[j].score {
			return scored[i].score > scored[j].score
		}
		return scored[i].seam.ID < scored[j].seam.ID
	})
	out := make([]GeneralizedSeam, len(scored))
	for i, item := range scored {
		out[i] = item.seam
	}
	return out
}

func tokenizeSeamQuery(q string) []string {
	parts := strings.FieldsFunc(strings.ToLower(q), func(r rune) bool {
		return r == ' ' || r == '\t' || r == '/' || r == '-' || r == '_' || r == ',' || r == '.' || r == ':'
	})
	var out []string
	for _, p := range parts {
		if len(p) >= 2 {
			out = append(out, p)
		}
	}
	return out
}

func scoreSeam(s GeneralizedSeam, lowerQ string, tokens []string) int {
	score := 0
	idLower := strings.ToLower(s.ID)
	slugLower := strings.ToLower(s.Slug)
	titleLower := strings.ToLower(s.Title)
	catLower := strings.ToLower(s.Category)
	whenLower := strings.ToLower(s.WhenToReuse)
	symLower := strings.ToLower(strings.Join(s.Symbols, " "))
	anchorLower := strings.ToLower(strings.Join(s.Anchors, " "))

	if strings.Contains(titleLower, lowerQ) || strings.Contains(symLower, lowerQ) {
		score += 40
	}
	for _, tok := range tokens {
		switch {
		case tok == catLower || strings.Contains(slugLower, tok) || tok == idLower:
			score += 20
		case strings.Contains(symLower, tok):
			score += 15
		case strings.Contains(titleLower, tok):
			score += 10
		case strings.Contains(whenLower, tok) || strings.Contains(anchorLower, tok):
			score += 5
		}
	}
	return score
}
