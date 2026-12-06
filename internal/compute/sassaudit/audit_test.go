package sassaudit

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"
)

func TestParseCtrl(t *testing.T) {
	t.Run("decode_all_fields_bits_105_to_127", func(t *testing.T) {
		want := ControlWord{
			Stall:        11,
			Yield:        true,
			WriteBarrier: 2,
			ReadBarrier:  5,
			WaitMask:     0x2A,
			Reuse:        0x9,
			Reserved:     0x2,
		}
		hi := want.EncodeUpper()
		got := ParseCtrl(hi)
		if got != want {
			t.Fatalf("ParseCtrl(0x%016x) = %+v, want %+v", hi, got, want)
		}
		if got.Delay() != 11 {
			t.Fatalf("Delay() = %d, want 11", got.Delay())
		}
		if got.B109() != 1 {
			t.Fatalf("B109() = %d, want 1", got.B109())
		}
		if !got.HasWriteBarrier() || !got.HasReadBarrier() {
			t.Fatalf("expected both barriers active, got wr=%d rd=%d", got.WriteBarrier, got.ReadBarrier)
		}
		if got128 := ParseCtrl128(0xdeadbeefcafebabe, hi); got128 != want {
			t.Fatalf("ParseCtrl128 mismatch: got %+v, want %+v", got128, want)
		}
		hexGot, err := ParseCtrlHex(fmt.Sprintf("0x%016x", hi))
		if err != nil {
			t.Fatalf("ParseCtrlHex failed: %v", err)
		}
		if hexGot != want {
			t.Fatalf("ParseCtrlHex mismatch: got %+v, want %+v", hexGot, want)
		}
	})

	t.Run("apply_preserves_lower_41_bits_and_barrier_none", func(t *testing.T) {
		const lowerMask = (uint64(1) << 41) - 1
		origHi := uint64(0x00000155aa55aa55) & lowerMask
		ctrl := ControlWord{
			Stall:        5,
			Yield:        false,
			WriteBarrier: BarrierNone,
			ReadBarrier:  BarrierNone,
			WaitMask:     0x01,
			Reuse:        0x3,
		}
		patched := ctrl.ApplyToUpper(origHi)
		if patched&lowerMask != origHi {
			t.Fatalf("lower 41 bits clobbered: got 0x%x, want 0x%x", patched&lowerMask, origHi)
		}
		decoded := ParseCtrl(patched)
		if decoded != ctrl {
			t.Fatalf("round-trip mismatch: got %+v, want %+v", decoded, ctrl)
		}
		if decoded.HasWriteBarrier() || decoded.HasReadBarrier() {
			t.Fatalf("expected BarrierNone to report inactive barriers")
		}
		wantStr := "stall=5 yld=0 wr=- rd=- wait=0x01 reuse=0x3"
		if decoded.String() != wantStr {
			t.Fatalf("String() = %q, want %q", decoded.String(), wantStr)
		}
	})

	t.Run("parse_ctrl_hex_errors", func(t *testing.T) {
		if _, err := ParseCtrlHex(""); err == nil {
			t.Fatalf("expected error for empty hex")
		}
		if _, err := ParseCtrlHex("0xZZZZ"); err == nil {
			t.Fatalf("expected error for invalid hex")
		}
	})
}

func TestParseDisasmNvdisasmCtrlAndSource(t *testing.T) {
	hi0 := ControlWord{Stall: 4, Yield: true, WriteBarrier: 0, ReadBarrier: BarrierNone, WaitMask: 0x00, Reuse: 0x1}.EncodeUpper()
	hi1 := ControlWord{Stall: 8, Yield: false, WriteBarrier: BarrierNone, ReadBarrier: BarrierNone, WaitMask: 0x01, Reuse: 0x0}.EncodeUpper()

	disasm := fmt.Sprintf(`
	.headerflags @"EF_CUDA_TEXMODE_UNIFIED EF_CUDA_64BIT_ADDRESS EF_CUDA_SM120"
	//--------------------- .text.k_sample_decode --------------------------
	// REGCOUNT = 48
	//## File "iq_gemv.cuh", line 142
	/*0000*/                   LDG.E.128 R4, [R2.64] ;                        /* 0x0000000002047981 */
	                                                                          /* 0x%016x */
	/*0010*/         @P0       FFMA R8, R4, R5, R8 ;                          /* 0x0000000504087223 0x%016x */
	/*0020*/                   EXIT ;
`, hi0, hi1)

	kernels, err := ParseDisasm(disasm)
	if err != nil {
		t.Fatalf("ParseDisasm failed: %v", err)
	}
	if len(kernels) != 1 {
		t.Fatalf("got %d kernels, want 1", len(kernels))
	}
	k := kernels[0]
	if k.Name != "k_sample_decode" {
		t.Fatalf("kernel name = %q, want k_sample_decode", k.Name)
	}
	if k.Arch != "sm_120" && k.Arch != "" {
		t.Fatalf("unexpected arch %q", k.Arch)
	}
	if k.RegCount != 48 {
		t.Fatalf("RegCount = %d, want 48", k.RegCount)
	}
	if len(k.Instructions) != 3 {
		t.Fatalf("got %d instructions, want 3", len(k.Instructions))
	}
	if !k.Instructions[0].HasCtrl || k.Instructions[0].Ctrl.Stall != 4 || !k.Instructions[0].Ctrl.Yield || k.Instructions[0].Ctrl.WriteBarrier != 0 {
		t.Fatalf("unexpected ctrl[0]: %+v", k.Instructions[0].Ctrl)
	}
	if k.Instructions[0].SourceFile != "iq_gemv.cuh" || k.Instructions[0].SourceLine != 142 {
		t.Fatalf("unexpected source loc: %s:%d", k.Instructions[0].SourceFile, k.Instructions[0].SourceLine)
	}
	if k.Instructions[1].Predicate != "@P0" || k.Instructions[1].BaseOp != "FFMA" {
		t.Fatalf("unexpected insn[1]: %+v", k.Instructions[1])
	}
	if !k.Instructions[1].HasCtrl || k.Instructions[1].Ctrl.WaitMask != 0x01 {
		t.Fatalf("unexpected ctrl[1]: %+v", k.Instructions[1].Ctrl)
	}
}

func TestAuditCatchesI2FU64InKInk2ExpertIQ(t *testing.T) {
	disasm := `
	//--------------------- .text.k_ink2_expert_iq --------------------------
	// REGCOUNT = 64
	//## File "iq_gemv.cuh", line 218
	/*0000*/                   LDG.E.128 R4, [R2.64] ;
	/*0010*/                   I2F.U64.F32 R8, R4 ;
	/*0020*/                   FFMA R10, R8, R6, R10 ;
	/*0030*/                   EXIT ;
`
	rep, err := AuditDisasm(disasm, AuditConfig{})
	if err != nil {
		t.Fatalf("AuditDisasm failed: %v", err)
	}
	if rep.Passed {
		t.Fatalf("expected audit failure on I2F.U64, got Passed=true")
	}
	if rep.ErrorCount != 1 {
		t.Fatalf("ErrorCount = %d, want 1", rep.ErrorCount)
	}
	if len(rep.Findings) != 1 || rep.Findings[0].RuleID != RuleNoI2FU64 {
		t.Fatalf("unexpected findings: %+v", rep.Findings)
	}
	f := rep.Findings[0]
	if f.Kernel != "k_ink2_expert_iq" || f.PC != 0x10 || f.SourceFile != "iq_gemv.cuh" || f.SourceLine != 218 {
		t.Fatalf("unexpected finding metadata: %+v", f)
	}
	rawJSON, err := rep.JSON()
	if err != nil {
		t.Fatalf("JSON() failed: %v", err)
	}
	var decoded AuditReport
	if err := json.Unmarshal(rawJSON, &decoded); err != nil {
		t.Fatalf("JSON round-trip failed: %v", err)
	}
	if decoded.SchemaVersion != ReportSchemaVersion || decoded.ErrorCount != 1 {
		t.Fatalf("decoded JSON mismatch: %+v", decoded)
	}
}

func TestAuditCatchesFP64PromotionAndWaiver(t *testing.T) {
	disasm := `
	//--------------------- .text.k_fp64_accident --------------------------
	/*0000*/                   DADD R4, R2, R6 ;
	/*0010*/                   DMUL R8, R4, R6 ;
	/*0020*/                   DFMA R10, R8, R4, R2 ;
	/*0030*/                   I2F.F64.S32 R12, R14 ;
	/*0040*/                   EXIT ;
`
	t.Run("fails_without_waiver", func(t *testing.T) {
		rep, err := AuditDisasm(disasm, AuditConfig{})
		if err != nil {
			t.Fatalf("AuditDisasm failed: %v", err)
		}
		if rep.Passed {
			t.Fatalf("expected failure on FP64 promotion")
		}
		if rep.ErrorCount != 4 {
			t.Fatalf("ErrorCount = %d, want 4", rep.ErrorCount)
		}
		for _, f := range rep.Findings {
			if f.RuleID != RuleNoFP64Promotion || f.Severity != SeverityError {
				t.Fatalf("unexpected finding: %+v", f)
			}
		}
	})

	t.Run("passes_with_justified_waiver_and_rejects_empty_justification", func(t *testing.T) {
		repEmpty, err := AuditDisasm(disasm, AuditConfig{
			Waivers: []Waiver{{Kernel: "k_fp64_accident", RuleID: RuleNoFP64Promotion, Justification: "   "}},
		})
		if err != nil {
			t.Fatalf("AuditDisasm failed: %v", err)
		}
		if repEmpty.Passed || repEmpty.ErrorCount != 4 {
			t.Fatalf("empty waiver justification must not waive errors: %+v", repEmpty)
		}

		repWaived, err := AuditDisasm(disasm, AuditConfig{
			Waivers: []Waiver{{Kernel: "k_fp64_accident", RuleID: RuleNoFP64Promotion, Justification: "intentional fp64 reduction accumulator"}},
		})
		if err != nil {
			t.Fatalf("AuditDisasm failed: %v", err)
		}
		if !repWaived.Passed || repWaived.ErrorCount != 0 || repWaived.WaivedCount != 4 {
			t.Fatalf("expected all 4 findings waived, got %+v", repWaived)
		}
	})
}

func TestAuditCatchesLocalSpills(t *testing.T) {
	t.Run("ldl_stl_instructions", func(t *testing.T) {
		disasm := `
	//--------------------- .text.k_spill_kernel --------------------------
	/*0000*/                   STL [R1+0x8], R4 ;
	/*0010*/                   LDL.LU R6, [R1+0x8] ;
	/*0020*/                   EXIT ;
`
		rep, err := AuditDisasm(disasm, AuditConfig{})
		if err != nil {
			t.Fatalf("AuditDisasm failed: %v", err)
		}
		if rep.Passed {
			t.Fatalf("expected failure on LDL/STL spills")
		}
		if rep.ErrorCount != 2 {
			t.Fatalf("ErrorCount = %d, want 2", rep.ErrorCount)
		}
		for _, f := range rep.Findings {
			if f.RuleID != RuleZeroLocalSpill {
				t.Fatalf("unexpected rule %s", f.RuleID)
			}
		}
	})

	t.Run("cu_func_attribute_local_size_bytes", func(t *testing.T) {
		disasm := `
	//--------------------- .text.k_attr_spill --------------------------
	/*0000*/                   FFMA R4, R2, R3, R4 ;
	/*0010*/                   EXIT ;
`
		rep, err := AuditDisasm(disasm, AuditConfig{
			Attributes: map[string]KernelAttributes{
				"k_attr_spill": {LocalSizeBytes: 64, RegCount: 32},
			},
		})
		if err != nil {
			t.Fatalf("AuditDisasm failed: %v", err)
		}
		if rep.Passed || rep.ErrorCount != 1 {
			t.Fatalf("expected spill error from LocalSizeBytes, got %+v", rep)
		}
		if rep.Findings[0].RuleID != RuleZeroLocalSpill || rep.Findings[0].Opcode != "CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES" {
			t.Fatalf("unexpected finding: %+v", rep.Findings[0])
		}
	})
}

func TestAuditNarrowLDGVsLDGE128InVectorLoop(t *testing.T) {
	t.Run("flags_narrow_ldg_inside_loop", func(t *testing.T) {
		disasm := `
	//--------------------- .text.k_vec_narrow --------------------------
	/*0000*/                   LDG.E R2, [R0.64] ;
.L_loop:
	/*0010*/                   LDG.E R4, [R6.64] ;
	/*0020*/                   FFMA R8, R4, R2, R8 ;
	/*0030*/                   IADD3 R6, R6, 0x4, RZ ;
	/*0040*/         @P0       BRA .L_loop ;
	/*0050*/                   EXIT ;
`
		rep, err := AuditDisasm(disasm, AuditConfig{})
		if err != nil {
			t.Fatalf("AuditDisasm failed: %v", err)
		}
		if !rep.Passed {
			t.Fatalf("advisory warning should not fail default pass, got %+v", rep)
		}
		if rep.WarningCount != 1 {
			t.Fatalf("WarningCount = %d, want 1 (only in-loop LDG.E)", rep.WarningCount)
		}
		if rep.Findings[0].RuleID != RuleNarrowLDG || rep.Findings[0].PC != 0x10 {
			t.Fatalf("unexpected finding: %+v", rep.Findings[0])
		}
		if rep.Kernels[0].LoopCount != 1 {
			t.Fatalf("LoopCount = %d, want 1", rep.Kernels[0].LoopCount)
		}
	})

	t.Run("passes_wide_ldg_e_128_and_64_in_loop", func(t *testing.T) {
		disasm := `
	//--------------------- .text.k_vec_wide --------------------------
.L_loop:
	/*0010*/                   LDG.E.128 R4, [R6.64] ;
	/*0020*/                   LDG.E.64 R12, [R10.64] ;
	/*0030*/                   FFMA R8, R4, R12, R8 ;
	/*0040*/         @P0       BRA .L_loop ;
	/*0050*/                   EXIT ;
`
		rep, err := AuditDisasm(disasm, AuditConfig{})
		if err != nil {
			t.Fatalf("AuditDisasm failed: %v", err)
		}
		if !rep.Passed || rep.WarningCount != 0 || rep.ErrorCount != 0 {
			t.Fatalf("expected clean pass for LDG.E.128/LDG.E.64, got %+v", rep)
		}
	})
}

func TestAuditRatchetRegressionDetection(t *testing.T) {
	disasm := `
	//--------------------- .text.k_decode_hot --------------------------
	// REGCOUNT = 72
	/*0000*/                   LDG.E.128 R4, [R2.64] ;
	/*0010*/                   FFMA R8, R4, R5, R8 ;
	/*0020*/                   FFMA R9, R6, R7, R9 ;
	/*0030*/                   STG.E.128 [R10.64], R8 ;
	/*0040*/                   EXIT ;
`
	t.Run("detects_reg_and_insn_ratchet_regressions", func(t *testing.T) {
		rep, err := AuditDisasm(disasm, AuditConfig{
			Baselines: map[string]KernelBaseline{
				"k_decode_hot": {Kernel: "k_decode_hot", MaxRegs: 64, MaxInsns: 4},
			},
		})
		if err != nil {
			t.Fatalf("AuditDisasm failed: %v", err)
		}
		if rep.Passed || rep.ErrorCount != 2 {
			t.Fatalf("expected 2 ratchet errors, got %+v", rep)
		}
		seenReg := false
		seenInsn := false
		for _, f := range rep.Findings {
			if f.RuleID == RuleRegCountBudget {
				seenReg = true
			}
			if f.RuleID == RuleInsnCountBudget {
				seenInsn = true
			}
		}
		if !seenReg || !seenInsn {
			t.Fatalf("expected both REGCOUNT_BUDGET and INSNCOUNT_BUDGET, got %+v", rep.Findings)
		}
	})

	t.Run("passes_within_baseline_budget", func(t *testing.T) {
		rep, err := AuditDisasm(disasm, AuditConfig{
			Baselines: map[string]KernelBaseline{
				"k_decode_hot": {Kernel: "k_decode_hot", MaxRegs: 72, MaxInsns: 5},
			},
		})
		if err != nil {
			t.Fatalf("AuditDisasm failed: %v", err)
		}
		if !rep.Passed || rep.ErrorCount != 0 {
			t.Fatalf("expected pass within baseline, got %+v", rep)
		}
	})
}

func TestAuditVerifySASSFoldWarning(t *testing.T) {
	t.Run("warns_on_folded_microbench_under_50_insns", func(t *testing.T) {
		disasm := `
	//--------------------- .text.s32_add_lat --------------------------
	/*0000*/                   IADD3 R2, R2, R3, RZ ;
	/*0010*/                   STG.E [R4.64], R2 ;
	/*0020*/                   EXIT ;
`
		rep, err := AuditDisasm(disasm, AuditConfig{})
		if err != nil {
			t.Fatalf("AuditDisasm failed: %v", err)
		}
		if rep.WarningCount != 1 || rep.Findings[0].RuleID != RuleVerifySASSFold {
			t.Fatalf("expected VERIFY_SASS_FOLD_WARNING, got %+v", rep)
		}
		repStrict, err := AuditDisasm(disasm, AuditConfig{FailOnWarning: true})
		if err != nil {
			t.Fatalf("AuditDisasm strict failed: %v", err)
		}
		if repStrict.Passed {
			t.Fatalf("expected FailOnWarning=true to fail report")
		}
	})

	t.Run("passes_unfolded_microbench_at_50_insns", func(t *testing.T) {
		var b strings.Builder
		b.WriteString("//--------------------- .text.s32_add_lat --------------------------\n")
		for i := 0; i < 49; i++ {
			fmt.Fprintf(&b, "/*%04x*/                   IADD3 R2, R2, R3, RZ ;\n", i*16)
		}
		fmt.Fprintf(&b, "/*%04x*/                   EXIT ;\n", 49*16)

		rep, err := AuditDisasm(b.String(), AuditConfig{})
		if err != nil {
			t.Fatalf("AuditDisasm failed: %v", err)
		}
		if !rep.Passed || rep.WarningCount != 0 {
			t.Fatalf("expected no fold warning at 50 insns, got %+v", rep)
		}
	})
}

func TestAuditCleanKernelPass(t *testing.T) {
	hiLDG := ControlWord{Stall: 1, Yield: true, WriteBarrier: 0, ReadBarrier: BarrierNone, WaitMask: 0x00, Reuse: 0x0}.EncodeUpper()
	hiFMA := ControlWord{Stall: 4, Yield: false, WriteBarrier: BarrierNone, ReadBarrier: BarrierNone, WaitMask: 0x01, Reuse: 0x1}.EncodeUpper()
	hiSTG := ControlWord{Stall: 2, Yield: false, WriteBarrier: BarrierNone, ReadBarrier: 1, WaitMask: 0x00, Reuse: 0x0}.EncodeUpper()

	disasm := fmt.Sprintf(`
	// arch = sm_120
	//--------------------- .text.k_clean_gemv_q4 --------------------------
	// REGCOUNT = 40
	// LOCAL_SIZE_BYTES = 0
.L_k_loop:
	/*0000*/                   LDG.E.128 R4, [R2.64] ;                        /* 0x0000000002047981 0x%016x */
	/*0010*/                   FFMA R12, R4, R8, R12 ;                        /* 0x00000008040c7223 0x%016x */
	/*0020*/                   IADD3 R2, R2, 0x10, RZ ;
	/*0030*/         @P0       BRA .L_k_loop ;
	/*0040*/                   STG.E.128 [R14.64], R12 ;                      /* 0x000000000c0e7986 0x%016x */
	/*0050*/                   EXIT ;
`, hiLDG, hiFMA, hiSTG)

	rep, err := AuditDisasm(disasm, AuditConfig{
		HotKernels: []string{"k_clean_gemv_q4"},
		Baselines: map[string]KernelBaseline{
			"k_clean_gemv_q4": {Kernel: "k_clean_gemv_q4", MaxRegs: 48, MaxInsns: 16},
		},
	})
	if err != nil {
		t.Fatalf("AuditDisasm failed: %v", err)
	}
	if !rep.Passed || rep.ErrorCount != 0 || rep.WarningCount != 0 || len(rep.Findings) != 0 {
		t.Fatalf("expected clean pass, got %+v", rep)
	}
	if len(rep.Kernels) != 1 {
		t.Fatalf("got %d kernel summaries, want 1", len(rep.Kernels))
	}
	ks := rep.Kernels[0]
	if ks.Arch != "sm_120" || ks.RegCount != 40 || ks.InsnCount != 6 || ks.LoopCount != 1 {
		t.Fatalf("unexpected kernel summary: %+v", ks)
	}
	if ks.Ctrl.DecodedCount != 3 || ks.Ctrl.TotalStallCycles != 7 || ks.Ctrl.MaxStall != 4 || ks.Ctrl.YieldCount != 1 || ks.Ctrl.WriteBarrierCount != 1 || ks.Ctrl.ReadBarrierCount != 1 || ks.Ctrl.WaitBarrierCount != 1 || ks.Ctrl.ReuseCount != 1 {
		t.Fatalf("unexpected ctrl stats: %+v", ks.Ctrl)
	}
	if txt := rep.FormatText(); !strings.Contains(txt, "sassaudit PASS") {
		t.Fatalf("unexpected FormatText: %q", txt)
	}
}
