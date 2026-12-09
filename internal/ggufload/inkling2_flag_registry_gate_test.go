package ggufload

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

type inkling2FlagStatus string

const (
	inkling2FlagArchDefault   inkling2FlagStatus = "arch-default"
	inkling2FlagAutoDefault   inkling2FlagStatus = "auto-default"
	inkling2FlagOptInGated    inkling2FlagStatus = "opt-in-gated"
	inkling2FlagDebugOverride inkling2FlagStatus = "debug-override"
)

type inkling2FlagEntry struct {
	status    inkling2FlagStatus
	rationale string
}

var inkling2FlagRegistry = map[string]inkling2FlagEntry{
	"FAK_INKLING2_BATCH_ADMIT": {
		status:    inkling2FlagArchDefault,
		rationale: "Checks free device memory before allocating a batch; =0 skips admission check.",
	},
	"FAK_INKLING2_BATCH_GRAPH": {
		status:    inkling2FlagArchDefault,
		rationale: "Captures and replays batched decode steps as a device graph; =0 runs steps eagerly.",
	},
	"FAK_INKLING2_BATCH_GROUPED_MIN": {
		status:    inkling2FlagAutoDefault,
		rationale: "Minimum cohort size C for grouped MoE execution, defaulting to inkling2BatchGroupedMin.",
	},
	"FAK_INKLING2_BATCH_KV": {
		status:    inkling2FlagAutoDefault,
		rationale: "Selects batch global KV cache dtype (f32/f16); unset follows session and envelope defaults.",
	},
	"FAK_INKLING2_BATCH_PREFIX_CACHE_MIB": {
		status:    inkling2FlagOptInGated,
		rationale: "Configures cross-request host prefix cache budget in MiB; disabled (0) unless explicitly set.",
	},
	"FAK_INKLING2_BATCH_PREFIX_DISK_DIR": {
		status:    inkling2FlagOptInGated,
		rationale: "Enables optional disk-backed cross-request prefix cache directory when explicitly set.",
	},
	"FAK_INKLING2_BATCH_PREFIX_DISK_MIB": {
		status:    inkling2FlagOptInGated,
		rationale: "Sets disk prefix cache size cap in MiB when disk prefix caching is enabled.",
	},
	"FAK_INKLING2_BATCH_PREFIX_MIN": {
		status:    inkling2FlagOptInGated,
		rationale: "Sets minimum shared prefix token count for cross-request prefix store when enabled.",
	},
	"FAK_INKLING2_BATCH_Q8_ROWTILE": {
		status:    inkling2FlagArchDefault,
		rationale: "Pins 2..127-row Q8_0 matmuls to row-tile panel GEMM; =0 leaves them on small-panel kernel.",
	},
	"FAK_INKLING2_BATCH_ROWS_MAX": {
		status:    inkling2FlagAutoDefault,
		rationale: "Maximum cohort width C routed to few-row verify kernels, defaulting to inkling2BatchFewRowsMax.",
	},
	"FAK_INKLING2_BATCH_SEQOPS": {
		status:    inkling2FlagArchDefault,
		rationale: "Uses sequence-batched state ops on capable backends; =0 falls back to per-sequence loop for A/B.",
	},
	"FAK_INKLING2_BATCH_SPEC": {
		status:    inkling2FlagOptInGated,
		rationale: "Sets batched speculative decode draft depth; unset stays off (opt-in), 0 disables, on/1/N sets explicit depth.",
	},
	"FAK_INKLING2_BATCHED_PREFILL": {
		status:    inkling2FlagArchDefault,
		rationale: "Runs prefill as token-axis batches; =0 keeps the per-token decode step.",
	},
	"FAK_INKLING2_COHORT_PREFILL": {
		status:    inkling2FlagArchDefault,
		rationale: "Runs cohort prefill forward as one ragged token stream; =0 feeds one position per lockstep step.",
	},
	"FAK_INKLING2_COHORT_PREFILL_KV": {
		status:    inkling2FlagAutoDefault,
		rationale: "Auto-enables f16 cohort prefill when f16 caches and backend ops are ready; off/0 disables.",
	},
	"FAK_INKLING2_COHORT_SHARED_PREFIX": {
		status:    inkling2FlagAutoDefault,
		rationale: "Minimum common prompt prefix computed once per cohort prefill, using default threshold when unset.",
	},
	"FAK_INKLING2_CTX": {
		status:    inkling2FlagAutoDefault,
		rationale: "Sets resident session context length; unset/blank auto-sizes from post-weight free device memory.",
	},
	"FAK_INKLING2_DFLASH2_DEPTH_FIXED": {
		status:    inkling2FlagDebugOverride,
		rationale: "Forces a fixed DFlash2 draft depth every step for A/B benchmarking against the chooser.",
	},
	"FAK_INKLING2_DSPARK_SHORTLIST": {
		status:    inkling2FlagDebugOverride,
		rationale: "Overrides DSpark Markov head shortlist count (0 full head, <0 drops, >0 shortlists logits).",
	},
	"FAK_INKLING2_EXPERT_LRU": {
		status:    inkling2FlagAutoDefault,
		rationale: "Enables per-layer VRAM LRU expert slot pool automatically when mapped-host experts are needed.",
	},
	"FAK_INKLING2_EXPERT_LRU_ADMIT": {
		status:    inkling2FlagAutoDefault,
		rationale: "Sets hit-count threshold before admitting a cold expert into VRAM LRU pool, defaulting to 1.",
	},
	"FAK_INKLING2_GRAPH": {
		status:    inkling2FlagAutoDefault,
		rationale: "Enables device graph capture/replay via inkling2DefaultOn for capable backends; =0 disables.",
	},
	"FAK_INKLING2_INITIAL_DECODE_HEADROOM": {
		status:    inkling2FlagAutoDefault,
		rationale: "Reserves initial decode token headroom in streaming batch scheduling, defaulting to 512.",
	},
	"FAK_INKLING2_KEEP_PREFILL_ARENAS": {
		status:    inkling2FlagOptInGated,
		rationale: "Keeps transient prefill arenas pinned across pure decode only when explicitly set to 1.",
	},
	"FAK_INKLING2_KV": {
		status:    inkling2FlagAutoDefault,
		rationale: "Selects resident global-slot KV dtype; unset auto-selects f16/fp8 from free memory and backend.",
	},
	"FAK_INKLING2_LOCAL_SWA_KV": {
		status:    inkling2FlagAutoDefault,
		rationale: "Selects local sliding-window ring KV dtype (f32|f16|fp8), defaulting to f32 when unset.",
	},
	"FAK_INKLING2_LRU_DEMAND_HOST": {
		status:    inkling2FlagAutoDefault,
		rationale: "Enables host-memory demand-paged MoE expert fallback when Expert LRU is active; =0 disables.",
	},
	"FAK_INKLING2_LRU_FULL_LAYERS": {
		status:    inkling2FlagAutoDefault,
		rationale: "Sets MoE layers kept fully resident under Expert LRU; auto-sized from VRAM and host RAM when unset.",
	},
	"FAK_INKLING2_LRU_RESERVE_BYTES": {
		status:    inkling2FlagAutoDefault,
		rationale: "Reserves VRAM headroom for KV cache and graphs under Expert LRU, auto-capped when unset.",
	},
	"FAK_INKLING2_MAPPED_EXPERT_BYTES": {
		status:    inkling2FlagAutoDefault,
		rationale: "Sets host-mapped pinned expert memory budget; auto-probed from available host memory when unset.",
	},
	"FAK_INKLING2_MAX_BATCH": {
		status:    inkling2FlagAutoDefault,
		rationale: "Caps batch cohort width C; unset or invalid falls back to Inkling2LoopMaxBatch.",
	},
	"FAK_INKLING2_MTP_DIR": {
		status:    inkling2FlagOptInGated,
		rationale: "Specifies HF snapshot directory holding mtp.safetensors required by DSpark speculative drafting.",
	},
	"FAK_INKLING2_PAR_UPLOAD_SLOTS": {
		status:    inkling2FlagAutoDefault,
		rationale: "Sets parallel upload ring slot count for cold-load weight transfers; defaults to 4 when unset.",
	},
	"FAK_INKLING2_PAR_UPLOAD_WORKERS": {
		status:    inkling2FlagAutoDefault,
		rationale: "Sets parallel upload worker goroutine count for cold-load weight transfers; defaults to 16 when unset.",
	},
	"FAK_INKLING2_PREFILL_ARENA": {
		status:    inkling2FlagDebugOverride,
		rationale: "Overrides session prefillFP8 arena precision (f32/fp8) for testing or A/B comparison.",
	},
	"FAK_INKLING2_PREFILL_CHUNK": {
		status:    inkling2FlagAutoDefault,
		rationale: "Sets prefill token chunk size; auto-selected by backend and VRAM budget when unset.",
	},
	"FAK_INKLING2_PREFILL_CTRL_BATCH": {
		status:    inkling2FlagOptInGated,
		rationale: "Batches prefill controllers as one grid per stage only when explicitly set to 1.",
	},
	"FAK_INKLING2_PREFILL_FP8": {
		status:    inkling2FlagAutoDefault,
		rationale: "Auto-enables FP8 E4M3FN prefill arenas when backend is ready; =0 disables.",
	},
	"FAK_INKLING2_PREFILL_GROUPED": {
		status:    inkling2FlagArchDefault,
		rationale: "Uses grouped MoE dispatch for prefill/batch when threshold is met; =0 forces sorted path.",
	},
	"FAK_INKLING2_PREFILL_EXPERT_MASS": {
		status:    inkling2FlagOptInGated,
		rationale: "Opt-in prefill expert-mass pruning helper (accessor not yet wired into the forward): a (0,1) cumulative routing-weight mass threshold; unset, invalid or >=1 means no pruning.",
	},
	"FAK_INKLING2_PREFILL_LOOP_KEEP": {
		status:    inkling2FlagOptInGated,
		rationale: "Opt-in prefill loop-keep token-masking helper (accessor not yet wired into the forward): a (0,1) kept-token fraction; unset, invalid or >=1 keeps every token.",
	},
	"FAK_INKLING2_PREFILL_LRU_STAGE": {
		status:    inkling2FlagAutoDefault,
		rationale: "Bulk-DMA wave staging of LRU MoE experts during prefill: automatic for demand-paged experts (the unstaged paths cannot run them); =1 forces it for any LRU pool, =0 opts out.",
	},
	"FAK_INKLING2_RAM_BUDGET_BYTES": {
		status:    inkling2FlagAutoDefault,
		rationale: "Overrides host RAM tier budget; auto-probed from available memory when unset (0 disables).",
	},
	"FAK_INKLING2_RAM_MLOCK": {
		status:    inkling2FlagOptInGated,
		rationale: "Requests best-effort mlock for host RAM tier weights only when explicitly enabled.",
	},
	"FAK_INKLING2_RESIDENT": {
		status:    inkling2FlagAutoDefault,
		rationale: "Routes device-bound models through resident forward via inkling2DefaultOn; =0 uses host path.",
	},
	"FAK_INKLING2_SERVE_BATCH": {
		status:    inkling2FlagArchDefault,
		rationale: "Enables continuous/cohort batching in serve envelope; =0/off opts out.",
	},
	"FAK_INKLING2_SERVE_BATCH_ROWS": {
		status:    inkling2FlagAutoDefault,
		rationale: "Overrides maximum serve batch row width in envelope; unset uses backend/model defaults.",
	},
	"FAK_INKLING2_SPEC": {
		status:    inkling2FlagAutoDefault,
		rationale: "Sets speculative decode depth; unset uses model SpecDefault, 0 disables, 1 selects depth 4.",
	},
	"FAK_INKLING2_SPEC_DRAFT": {
		status:    inkling2FlagAutoDefault,
		rationale: "Selects speculative draft source (lookup/dspark/dflash2/auto); unset uses model default or auto.",
	},
	"FAK_INKLING2_SWARM_CASCADE": {
		status:    inkling2FlagOptInGated,
		rationale: "=1 enables zero-copy shared-prefix cascade attention for F16 KV cohort prefill; not bit-identical to baseline (N=104 parity 82-98% rows).",
	},
	"FAK_INKLING2_UPLOAD_READAHEAD_MB": {
		status:    inkling2FlagAutoDefault,
		rationale: "Sets cold-load upload readahead window in MiB; auto-sized from backend and MemAvailable when unset.",
	},
	"FAK_INKLING2_VERIFY_GROUPED": {
		status:    inkling2FlagOptInGated,
		rationale: "Selects grouped verify kernel path only when explicitly set to 1.",
	},
	"FAK_INKLING2_VERIFY_MMA": {
		status:    inkling2FlagOptInGated,
		rationale: "Selects Metal MMA verify cost table and width-1 verify path only when explicitly set to 1.",
	},
	"FAK_INKLING2_VRAM_BUDGET_BYTES": {
		status:    inkling2FlagDebugOverride,
		rationale: "Overrides live device free-memory probe with an explicit VRAM byte budget.",
	},
}

var inkling2EnvFlagPattern = regexp.MustCompile(`FAK_INKLING2_[A-Z0-9_]+`)

func scanInkling2EnvFlagsInDir(dir string) (map[string][]string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("read dir %s: %w", dir, err)
	}
	found := make(map[string][]string)
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		name := entry.Name()
		if !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		data, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			return nil, fmt.Errorf("read %s: %w", name, err)
		}
		seenInFile := make(map[string]struct{})
		for _, match := range inkling2EnvFlagPattern.FindAllString(string(data), -1) {
			if _, ok := seenInFile[match]; ok {
				continue
			}
			seenInFile[match] = struct{}{}
			found[match] = append(found[match], name)
		}
	}
	for flag := range found {
		slices.Sort(found[flag])
	}
	return found, nil
}

func validateInkling2FlagRegistry(discovered map[string][]string, registry map[string]inkling2FlagEntry) error {
	var errs []string

	var regNames []string
	for name := range registry {
		regNames = append(regNames, name)
	}
	slices.Sort(regNames)

	for _, name := range regNames {
		entry := registry[name]
		switch entry.status {
		case inkling2FlagArchDefault, inkling2FlagAutoDefault, inkling2FlagOptInGated, inkling2FlagDebugOverride:
		default:
			errs = append(errs, fmt.Sprintf("flag %s has invalid status %q", name, entry.status))
		}
		if strings.TrimSpace(entry.rationale) == "" {
			errs = append(errs, fmt.Sprintf("flag %s has empty rationale", name))
		}
		if _, ok := discovered[name]; !ok {
			errs = append(errs, fmt.Sprintf("registry contains stale flag %s not found in internal/ggufload/*.go", name))
		}
	}

	var discNames []string
	for name := range discovered {
		discNames = append(discNames, name)
	}
	slices.Sort(discNames)

	for _, name := range discNames {
		if _, ok := registry[name]; !ok {
			errs = append(errs, fmt.Sprintf("unregistered flag %s found in %s", name, strings.Join(discovered[name], ", ")))
		}
	}

	if len(errs) > 0 {
		return fmt.Errorf("inkling2 flag registry gate failed:\n  %s", strings.Join(errs, "\n  "))
	}
	return nil
}

func TestInkling2FlagRegistryGate(t *testing.T) {
	discovered, err := scanInkling2EnvFlagsInDir(".")
	if err != nil {
		t.Fatalf("scan non-test go files: %v", err)
	}
	if len(discovered) == 0 {
		t.Fatal("expected at least one FAK_INKLING2_* flag in internal/ggufload/*.go")
	}

	t.Run("all_flags_registered", func(t *testing.T) {
		if err := validateInkling2FlagRegistry(discovered, inkling2FlagRegistry); err != nil {
			t.Fatal(err)
		}
	})

	t.Run("negative_unregistered_lever_fails", func(t *testing.T) {
		withUntracked := make(map[string][]string, len(discovered)+1)
		for k, v := range discovered {
			withUntracked[k] = v
		}
		withUntracked["FAK_INKLING2_UNTRACKED_LEVER"] = []string{"synthetic_untracked.go"}

		err := validateInkling2FlagRegistry(withUntracked, inkling2FlagRegistry)
		if err == nil {
			t.Fatal("expected unregistered FAK_INKLING2_UNTRACKED_LEVER to fail the registry gate, got nil")
		}
		if !strings.Contains(err.Error(), "FAK_INKLING2_UNTRACKED_LEVER") {
			t.Fatalf("expected error to name FAK_INKLING2_UNTRACKED_LEVER, got: %v", err)
		}
	})
}
