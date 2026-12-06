package sassaudit

import (
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute/sasscorpus"
)

func TestBaselinesFromEmbeddedCorpus(t *testing.T) {
	corpus, err := sasscorpus.LoadEmbedded()
	if err != nil {
		t.Fatalf("LoadEmbedded failed: %v", err)
	}

	verifiedCUDA := 0
	for _, rec := range corpus.Kernels {
		if rec.Backend == "cuda" && rec.SASSDisasmStatus == "verified_nvdisasm" {
			verifiedCUDA++
		}
	}
	if verifiedCUDA != 287 {
		t.Fatalf("verified CUDA corpus rows = %d, want 287", verifiedCUDA)
	}

	if got := BaselinesFromCorpus(nil, "sm_120"); len(got) != 0 {
		t.Fatalf("BaselinesFromCorpus(nil) len = %d, want 0", len(got))
	}

	baselines, err := BaselinesFromEmbeddedCorpus("sm_120")
	if err != nil {
		t.Fatalf("BaselinesFromEmbeddedCorpus(sm_120) failed: %v", err)
	}
	if len(baselines) == 0 {
		t.Fatalf("expected non-empty baselines from embedded corpus")
	}

	for key, b := range baselines {
		if b.Kernel != key {
			t.Fatalf("baseline key %q has Kernel=%q", key, b.Kernel)
		}
		if b.MaxRegs <= 0 {
			t.Fatalf("baseline %q has MaxRegs=%d, want > 0", key, b.MaxRegs)
		}
		if b.MaxInsns <= 0 {
			t.Fatalf("baseline %q has MaxInsns=%d, want > 0", key, b.MaxInsns)
		}
	}

	if _, exists := baselines["v41c_compressor_store_kernel"]; exists {
		t.Fatalf("hw_pending_nvdisasm kernel must not be included in baselines")
	}

	baselines120f, err := BaselinesFromEmbeddedCorpus("sm_120f")
	if err != nil {
		t.Fatalf("BaselinesFromEmbeddedCorpus(sm_120f) failed: %v", err)
	}
	if !reflect.DeepEqual(baselines, baselines120f) {
		t.Fatalf("normalized sm_120f baselines diverged from sm_120 (got %d vs %d)", len(baselines120f), len(baselines))
	}

	baselinesAll := BaselinesFromCorpus(corpus, "")
	if !reflect.DeepEqual(baselines, baselinesAll) {
		t.Fatalf("expected all verified CUDA rows to match sm_120 (got %d vs %d)", len(baselines), len(baselinesAll))
	}

	if none := BaselinesFromCorpus(corpus, "sm_50"); len(none) != 0 {
		t.Fatalf("expected 0 baselines for unsupported arch sm_50, got %d", len(none))
	}

	mmq, ok := baselines["ink2d::k_ink2d_mmq"]
	if !ok {
		t.Fatalf("missing baseline for ink2d::k_ink2d_mmq")
	}
	mangledKey := "_ZN5ink2d11k_ink2d_mmqILi0ELi64EEEvPKhPKfPKaPK6float2Pfiii"
	mmqExact, ok := baselines[mangledKey]
	if !ok {
		t.Fatalf("missing exact mangled baseline for %s", mangledKey)
	}
	if mmq.MaxRegs < mmqExact.MaxRegs || mmq.MaxInsns < mmqExact.MaxInsns {
		t.Fatalf("merged kernel baseline %+v must be >= instantiation %+v", mmq, mmqExact)
	}
	if mmq.MaxInsns <= mmqExact.MaxInsns {
		t.Fatalf("expected merged ink2d::k_ink2d_mmq MaxInsns (%d) > small instantiation (%d)", mmq.MaxInsns, mmqExact.MaxInsns)
	}
}

func TestAuditConfigFromCorpusStaticRejectionAndPass(t *testing.T) {
	corpus, err := sasscorpus.LoadEmbedded()
	if err != nil {
		t.Fatalf("LoadEmbedded failed: %v", err)
	}
	cfg := AuditConfigFromCorpus(corpus, "sm_120")

	base, ok := cfg.Baselines["k_add"]
	if !ok {
		t.Fatalf("expected baseline for k_add")
	}
	if base.MaxRegs <= 0 || base.MaxInsns <= 0 {
		t.Fatalf("unexpected k_add baseline: %+v", base)
	}

	buildDisasm := func(kernelName string, regs int, insns int, localBytes int) string {
		var b strings.Builder
		fmt.Fprintf(&b, "// arch = sm_120\n")
		fmt.Fprintf(&b, "//--------------------- .text.%s --------------------------\n", kernelName)
		fmt.Fprintf(&b, "// REGCOUNT = %d\n", regs)
		fmt.Fprintf(&b, "// LOCAL_SIZE_BYTES = %d\n", localBytes)
		for i := 0; i < insns-1; i++ {
			fmt.Fprintf(&b, "/*%04x*/                   FFMA R4, R2, R3, R4 ;\n", i*16)
		}
		fmt.Fprintf(&b, "/*%04x*/                   EXIT ;\n", (insns-1)*16)
		return b.String()
	}

	t.Run("compliant_kernel_passes", func(t *testing.T) {
		disasm := buildDisasm("k_add", base.MaxRegs, base.MaxInsns, base.MaxLocalBytes)
		rep, err := AuditDisasm(disasm, cfg)
		if err != nil {
			t.Fatalf("AuditDisasm failed: %v", err)
		}
		if !rep.Passed || rep.ErrorCount != 0 || len(rep.Findings) != 0 {
			t.Fatalf("expected compliant kernel to pass, got %+v", rep)
		}
	})

	t.Run("rejects_regcount_mutation", func(t *testing.T) {
		disasm := buildDisasm("k_add", base.MaxRegs+1, base.MaxInsns, base.MaxLocalBytes)
		rep, err := AuditDisasm(disasm, cfg)
		if err != nil {
			t.Fatalf("AuditDisasm failed: %v", err)
		}
		if rep.Passed || rep.ErrorCount != 1 {
			t.Fatalf("expected static regcount rejection, got %+v", rep)
		}
		if rep.Findings[0].RuleID != RuleRegCountBudget {
			t.Fatalf("RuleID = %s, want %s", rep.Findings[0].RuleID, RuleRegCountBudget)
		}
	})

	t.Run("rejects_insncount_mutation", func(t *testing.T) {
		disasm := buildDisasm("k_add", base.MaxRegs, base.MaxInsns+1, base.MaxLocalBytes)
		rep, err := AuditDisasm(disasm, cfg)
		if err != nil {
			t.Fatalf("AuditDisasm failed: %v", err)
		}
		if rep.Passed || rep.ErrorCount != 1 {
			t.Fatalf("expected static insncount rejection, got %+v", rep)
		}
		if rep.Findings[0].RuleID != RuleInsnCountBudget {
			t.Fatalf("RuleID = %s, want %s", rep.Findings[0].RuleID, RuleInsnCountBudget)
		}
	})

	t.Run("rejects_local_bytes_mutation", func(t *testing.T) {
		disasm := buildDisasm("k_add", base.MaxRegs, base.MaxInsns, base.MaxLocalBytes+16)
		rep, err := AuditDisasm(disasm, cfg)
		if err != nil {
			t.Fatalf("AuditDisasm failed: %v", err)
		}
		if rep.Passed || rep.ErrorCount != 1 {
			t.Fatalf("expected static local bytes rejection, got %+v", rep)
		}
		if rep.Findings[0].RuleID != RuleZeroLocalSpill {
			t.Fatalf("RuleID = %s, want %s", rep.Findings[0].RuleID, RuleZeroLocalSpill)
		}
	})

	t.Run("mangled_symbol_exact_lookup", func(t *testing.T) {
		mangled := "_ZN19fak_blockscaled_wkv6repackEPKjPji"
		mb, ok := cfg.Baselines[mangled]
		if !ok {
			t.Fatalf("missing baseline for mangled symbol %s", mangled)
		}
		disasm := buildDisasm(mangled, mb.MaxRegs+4, mb.MaxInsns, mb.MaxLocalBytes)
		rep, err := AuditDisasm(disasm, cfg)
		if err != nil {
			t.Fatalf("AuditDisasm failed: %v", err)
		}
		if rep.Passed || rep.ErrorCount != 1 || rep.Findings[0].RuleID != RuleRegCountBudget {
			t.Fatalf("expected REGCOUNT_BUDGET rejection for mangled symbol, got %+v", rep)
		}
	})
}

func TestBaselinesFromCorpusArchSelectionAndDeterministicMerge(t *testing.T) {
	records := []sasscorpus.KernelRecord{
		{
			Backend:          "cuda",
			KernelName:       "k_multi",
			SymbolMangled:    "_Z7k_multiILi1EEvv",
			ArchFloor:        "sm_89",
			SASSDisasmStatus: "verified_nvdisasm",
			Launch: map[string]any{
				"registers_per_thread":     float64(32),
				"nvdisasm_sm89_instrs":     float64(120),
				"nvdisasm_sm120_instrs":    float64(100),
				"local_bytes":              float64(16),
				"nvdisasm_arches_verified": []any{"sm_89", "sm_120"},
			},
		},
		{
			Backend:          "cuda",
			KernelName:       "k_multi",
			SymbolMangled:    "_Z7k_multiILi2EEvv",
			ArchFloor:        "sm_89",
			SASSDisasmStatus: "verified_nvdisasm",
			Launch: map[string]any{
				"registers_per_thread":     float64(48),
				"nvdisasm_sm89_instrs":     float64(180),
				"nvdisasm_sm120_instrs":    float64(160),
				"local_bytes":              float64(32),
				"nvdisasm_arches_verified": []any{"sm_89", "sm_120"},
			},
		},
		{
			Backend:          "metal",
			KernelName:       "k_metal_only",
			ArchFloor:        "apple_m4",
			SASSDisasmStatus: "verified_nvdisasm",
			Launch: map[string]any{
				"registers_per_thread": float64(16),
				"nvdisasm_sm89_instrs": float64(40),
			},
		},
	}

	c1 := &sasscorpus.Corpus{Kernels: records}
	c2 := &sasscorpus.Corpus{Kernels: []sasscorpus.KernelRecord{records[2], records[1], records[0]}}

	b89 := BaselinesFromCorpus(c1, "sm_89")
	b89Rev := BaselinesFromCorpus(c2, "sm_89")
	if !reflect.DeepEqual(b89, b89Rev) {
		t.Fatalf("merge must be order-independent: %+v vs %+v", b89, b89Rev)
	}
	if _, ok := b89["k_metal_only"]; ok {
		t.Fatalf("non-cuda backend must be excluded")
	}
	got := b89["k_multi"]
	want := KernelBaseline{Kernel: "k_multi", MaxRegs: 48, MaxInsns: 180, MaxLocalBytes: 32}
	if got != want {
		t.Fatalf("sm_89 merged baseline = %+v, want %+v", got, want)
	}
	b120 := BaselinesFromCorpus(c1, "SM120")
	if b120["k_multi"].MaxInsns != 160 {
		t.Fatalf("SM120 MaxInsns = %d, want 160", b120["k_multi"].MaxInsns)
	}

	cfg := AuditConfigFromCorpus(c1, "sm_89")
	disasmOK := "//--------------------- .text.k_multi --------------------------\n// REGCOUNT = 48\n// LOCAL_SIZE_BYTES = 32\n/*0000*/ EXIT ;\n"
	repOK, err := AuditDisasm(disasmOK, cfg)
	if err != nil {
		t.Fatalf("AuditDisasm failed: %v", err)
	}
	if !repOK.Passed {
		t.Fatalf("expected pass within MaxLocalBytes=32, got %+v", repOK)
	}

	disasmBad := "//--------------------- .text.k_multi --------------------------\n// REGCOUNT = 48\n// LOCAL_SIZE_BYTES = 48\n/*0000*/ EXIT ;\n"
	repBad, err := AuditDisasm(disasmBad, cfg)
	if err != nil {
		t.Fatalf("AuditDisasm failed: %v", err)
	}
	if repBad.Passed || repBad.ErrorCount != 1 || repBad.Findings[0].RuleID != RuleZeroLocalSpill {
		t.Fatalf("expected ZERO_LOCAL_SPILL_LDL_STL when exceeding MaxLocalBytes=32, got %+v", repBad)
	}
}
