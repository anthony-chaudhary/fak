package sassmodel

import (
	"fmt"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute/sassaudit"
	"github.com/anthony-chaudhary/fak/internal/compute/sassprobe"
)

func encodeCtrlHi(stall uint8, yield bool, wr, rd, wait uint8) uint64 {
	return sassaudit.ControlWord{
		Stall:        stall,
		Yield:        yield,
		WriteBarrier: wr,
		ReadBarrier:  rd,
		WaitMask:     wait,
	}.EncodeUpper()
}

func TestArchPipeTablesSM100vsSM120(t *testing.T) {
	t.Run("sm100_tmem_tcgen05_vs_sm120_mma_sync", func(t *testing.T) {
		p100, err := LookupArchProfile("sm_100a")
		if err != nil {
			t.Fatalf("LookupArchProfile(sm_100a): %v", err)
		}
		p120, err := LookupArchProfile("sm_120f")
		if err != nil {
			t.Fatalf("LookupArchProfile(sm_120f): %v", err)
		}

		if !p100.HasTMEM || !p100.HasTCGen05 {
			t.Fatalf("sm_100 expected HasTMEM=true HasTCGen05=true, got %v %v", p100.HasTMEM, p100.HasTCGen05)
		}
		if p120.HasTMEM || p120.HasTCGen05 {
			t.Fatalf("sm_120 expected HasTMEM=false HasTCGen05=false, got %v %v", p120.HasTMEM, p120.HasTCGen05)
		}
		if p100.MMAMode != "tcgen05.mma" {
			t.Fatalf("sm_100 MMAMode=%q, want tcgen05.mma", p100.MMAMode)
		}
		if p120.MMAMode != "mma.sync.aligned.kind::f8f6f4" {
			t.Fatalf("sm_120 MMAMode=%q, want mma.sync.aligned.kind::f8f6f4", p120.MMAMode)
		}

		if _, ok := p100.Pipe(PipeTCGen05); !ok {
			t.Fatalf("sm_100 missing PipeTCGen05")
		}
		if _, ok := p100.Pipe(PipeMMASyncF8F6F4); ok {
			t.Fatalf("sm_100 should not expose PipeMMASyncF8F6F4")
		}
		if _, ok := p120.Pipe(PipeMMASyncF8F6F4); !ok {
			t.Fatalf("sm_120 missing PipeMMASyncF8F6F4")
		}
		if _, ok := p120.Pipe(PipeTCGen05); ok {
			t.Fatalf("sm_120 should not expose PipeTCGen05")
		}

		dp100, _ := p100.Pipe(PipeI2FU64)
		dp120, _ := p120.Pipe(PipeI2FU64)
		if dp120.InitiationInterval <= dp100.InitiationInterval*4 {
			t.Fatalf("expected consumer sm_120 I2F.U64 II (%d) >> datacenter sm_100 II (%d)", dp120.InitiationInterval, dp100.InitiationInterval)
		}
	})

	t.Run("all_arches_hfma2_half_ii_and_gmma_nmap", func(t *testing.T) {
		for _, arch := range []string{"sm_89", "sm_90", "sm_100", "sm_120"} {
			p, err := LookupArchProfile(arch)
			if err != nil {
				t.Fatalf("LookupArchProfile(%s): %v", arch, err)
			}
			fp32, ok1 := p.Pipe(PipeFP32)
			hfma2, ok2 := p.Pipe(PipeHFMA2)
			sfu, ok3 := p.Pipe(PipeSFU)
			if !ok1 || !ok2 || !ok3 {
				t.Fatalf("%s missing core pipes", arch)
			}
			if hfma2.InitiationInterval*2 != fp32.InitiationInterval {
				t.Fatalf("%s HFMA2 II=%d expected FP32 II/2=%d", arch, hfma2.InitiationInterval, fp32.InitiationInterval/2)
			}
			wantSFULat := 23
			if arch == "sm_120" {
				wantSFULat = 18
			}
			if sfu.Latency != wantSFULat || sfu.InitiationInterval != 8 {
				t.Fatalf("%s SFU spec=%+v, want {%d 8}", arch, sfu, wantSFULat)
			}
		}

		cases := []struct {
			n    int
			want PipeSpec
		}{
			{256, PipeSpec{Latency: 128, InitiationInterval: 32}},
			{128, PipeSpec{Latency: 64, InitiationInterval: 16}},
			{64, PipeSpec{Latency: 32, InitiationInterval: 8}},
			{32, PipeSpec{Latency: 20, InitiationInterval: 4}},
			{16, PipeSpec{Latency: 18, InitiationInterval: 18}},
		}
		for _, tc := range cases {
			got := LookupGMMA(tc.n)
			if got != tc.want {
				t.Fatalf("LookupGMMA(%d)=%+v, want %+v", tc.n, got, tc.want)
			}
		}
	})

	t.Run("from_sassprobe_microarch_profile", func(t *testing.T) {
		for _, arch := range []string{"sm_100", "sm_120"} {
			mp, err := sassprobe.BuildSimulatedProfile(arch)
			if err != nil {
				t.Fatalf("BuildSimulatedProfile(%s): %v", arch, err)
			}
			ap, err := FromMicroarchProfile(mp)
			if err != nil {
				t.Fatalf("FromMicroarchProfile(%s): %v", arch, err)
			}
			if ap.HasTMEM != mp.Capabilities.HasTMEM || ap.HasTCGen05 != mp.Capabilities.HasTCGen05 {
				t.Fatalf("%s capability mismatch after conversion", arch)
			}
			if ap.BandwidthForWidth(128) <= ap.BandwidthForWidth(32)*3.0 {
				t.Fatalf("%s expected 128-bit BW > 3x 32-bit BW", arch)
			}
		}
	})
}

func TestFourTermDominanceTransitions(t *testing.T) {
	p120, err := LookupArchProfile("sm_120")
	if err != nil {
		t.Fatalf("LookupArchProfile(sm_120): %v", err)
	}

	t.Run("hbm_bound", func(t *testing.T) {
		mix := InstructionMix{
			KernelName: "stream_copy_128",
			LDG128:     4,
			STG128:     4,
			FP32:       4,
			INT32:      4,
			WarpsPerSM: 32,
		}
		pred := PredictKernel(p120, mix)
		if pred.Dominant != BottleneckHBM {
			t.Fatalf("got Dominant=%s, want HBM (HBM=%.1f COMP=%.1f PIPE=%.1f DEP=%.1f)",
				pred.Dominant, pred.THBM, pred.TCompute, pred.TPipe, pred.TDep)
		}
		if pred.Diagnosis != DiagMemHBM {
			t.Fatalf("got Diagnosis=%s, want MEM_HBM", pred.Diagnosis)
		}
	})

	t.Run("compute_bound_and_hfma2_uplift", func(t *testing.T) {
		fp32Mix := InstructionMix{
			KernelName: "dense_ffma",
			FP32:       512,
			WarpsPerSM: 32,
		}
		hfma2Mix := InstructionMix{
			KernelName: "dense_hfma2",
			HFMA2:      512,
			WarpsPerSM: 32,
		}
		predFP32 := PredictKernel(p120, fp32Mix)
		predHFMA2 := PredictKernel(p120, hfma2Mix)
		if predFP32.Dominant != BottleneckCompute || predFP32.Diagnosis != DiagComputeALU {
			t.Fatalf("got %s/%s, want COMPUTE/COMPUTE_ALU", predFP32.Dominant, predFP32.Diagnosis)
		}
		if predHFMA2.Dominant != BottleneckCompute {
			t.Fatalf("got %s, want COMPUTE", predHFMA2.Dominant)
		}
		if predFP32.TCompute != predHFMA2.TCompute*2.0 {
			t.Fatalf("expected FP32 TCompute (%.1f) == 2x HFMA2 TCompute (%.1f)", predFP32.TCompute, predHFMA2.TCompute)
		}
	})

	t.Run("pipe_bound_dp64_i2f_u64_trap", func(t *testing.T) {
		mix := InstructionMix{
			KernelName: "dp64_trap",
			LDG128:     4,
			I2FU64:     96,
			FP32:       32,
			INT32:      16,
			WarpsPerSM: 32,
		}
		pred := PredictKernel(p120, mix)
		if pred.Dominant != BottleneckPipe {
			t.Fatalf("got Dominant=%s, want PIPE (HBM=%.1f COMP=%.1f PIPE=%.1f DEP=%.1f)",
				pred.Dominant, pred.THBM, pred.TCompute, pred.TPipe, pred.TDep)
		}
		if pred.Diagnosis != DiagPipeI2FU64 || pred.DominantPipe != PipeI2FU64 {
			t.Fatalf("got Diagnosis=%s Pipe=%s, want PIPE_I2F_U64 / I2F.U64", pred.Diagnosis, pred.DominantPipe)
		}
		if pred.I2FU64Penalty == nil || !pred.I2FU64Penalty.IsDominant || pred.I2FU64Penalty.PredictedSpeedup < 2.5 {
			t.Fatalf("unexpected I2FU64Penalty: %+v", pred.I2FU64Penalty)
		}
	})

	t.Run("dep_bound_stall_and_barriers", func(t *testing.T) {
		mix := InstructionMix{
			KernelName:       "pointer_chase_dep",
			LDG32:            2,
			INT32:            8,
			TotalInsns:       12,
			TotalStallCycles: 168,
			WaitBarrierCount: 24,
			BarrierSync:      4,
			WarpsPerSM:       4,
		}
		pred := PredictKernel(p120, mix)
		if pred.Dominant != BottleneckDep {
			t.Fatalf("got Dominant=%s, want DEP (HBM=%.1f COMP=%.1f PIPE=%.1f DEP=%.1f)",
				pred.Dominant, pred.THBM, pred.TCompute, pred.TPipe, pred.TDep)
		}
		if pred.Diagnosis != DiagDepStall {
			t.Fatalf("got Diagnosis=%s, want DEP_STALL", pred.Diagnosis)
		}
	})
}

func TestLoadWidthHBMEfficiencyUplift(t *testing.T) {
	p120, err := LookupArchProfile("sm_120")
	if err != nil {
		t.Fatalf("LookupArchProfile(sm_120): %v", err)
	}

	ctrlNormal := encodeCtrlHi(2, false, 7, 7, 0)
	ctrlWait := encodeCtrlHi(4, false, 7, 7, 1)

	scalarSASS := fmt.Sprintf(`
// .text.saxpy_scalar
/*0000*/ LDG.E R2, [R8] ; /* 0x0000000000000000 0x%016x */
/*0010*/ LDG.E R3, [R8+0x4] ; /* 0x0000000000000000 0x%016x */
/*0020*/ LDG.E R4, [R8+0x8] ; /* 0x0000000000000000 0x%016x */
/*0030*/ LDG.E R5, [R8+0xc] ; /* 0x0000000000000000 0x%016x */
/*0040*/ FFMA R2, R2, R10, R11 ; /* 0x0000000000000000 0x%016x */
/*0050*/ FFMA R3, R3, R10, R11 ; /* 0x0000000000000000 0x%016x */
/*0060*/ FFMA R4, R4, R10, R11 ; /* 0x0000000000000000 0x%016x */
/*0070*/ FFMA R5, R5, R10, R11 ; /* 0x0000000000000000 0x%016x */
/*0080*/ STG.E [R12], R2 ; /* 0x0000000000000000 0x%016x */
/*0090*/ STG.E [R12+0x4], R3 ; /* 0x0000000000000000 0x%016x */
/*00a0*/ STG.E [R12+0x8], R4 ; /* 0x0000000000000000 0x%016x */
/*00b0*/ STG.E [R12+0xc], R5 ; /* 0x0000000000000000 0x%016x */
`, ctrlNormal, ctrlNormal, ctrlNormal, ctrlNormal,
		ctrlWait, ctrlNormal, ctrlNormal, ctrlNormal,
		ctrlNormal, ctrlNormal, ctrlNormal, ctrlNormal)

	vecSASS := fmt.Sprintf(`
// .text.saxpy_vec128
/*0000*/ LDG.E.128 R2, [R8] ; /* 0x0000000000000000 0x%016x */
/*0010*/ FFMA R2, R2, R10, R11 ; /* 0x0000000000000000 0x%016x */
/*0020*/ FFMA R3, R3, R10, R11 ; /* 0x0000000000000000 0x%016x */
/*0030*/ FFMA R4, R4, R10, R11 ; /* 0x0000000000000000 0x%016x */
/*0040*/ FFMA R5, R5, R10, R11 ; /* 0x0000000000000000 0x%016x */
/*0050*/ STG.E.128 [R12], R2 ; /* 0x0000000000000000 0x%016x */
`, ctrlNormal, ctrlWait, ctrlNormal, ctrlNormal, ctrlNormal, ctrlNormal)

	predScalar, err := PredictSASS(p120, scalarSASS)
	if err != nil {
		t.Fatalf("PredictSASS(scalar): %v", err)
	}
	predVec, err := PredictSASS(p120, vecSASS)
	if err != nil {
		t.Fatalf("PredictSASS(vec): %v", err)
	}

	if predScalar.HBMBytesPerWarp != predVec.HBMBytesPerWarp {
		t.Fatalf("expected equal HBM bytes/warp: scalar=%d vec=%d", predScalar.HBMBytesPerWarp, predVec.HBMBytesPerWarp)
	}
	if predScalar.Dominant != BottleneckHBM || predScalar.Diagnosis != DiagMemWidthNarrow {
		t.Fatalf("scalar expected HBM/MEM_WIDTH_NARROW, got %s/%s", predScalar.Dominant, predScalar.Diagnosis)
	}
	if predVec.Dominant != BottleneckHBM || predVec.Diagnosis != DiagMemHBM {
		t.Fatalf("vec expected HBM/MEM_HBM, got %s/%s", predVec.Dominant, predVec.Diagnosis)
	}
	uplift := predVec.EffectiveBWGBps / predScalar.EffectiveBWGBps
	if uplift < 3.5 {
		t.Fatalf("expected >=3.5x effective HBM BW uplift from LDG.E -> LDG.E.128, got %.2fx", uplift)
	}
	if predScalar.THBM/predVec.THBM < 3.5 {
		t.Fatalf("expected >=3.5x T_hbm reduction, got %.2fx", predScalar.THBM/predVec.THBM)
	}
}

func buildKInk2ExpertIQFixture(useU64 bool) string {
	var b strings.Builder
	b.WriteString("// .text.k_ink2_expert_iq\n")
	ctrl := encodeCtrlHi(2, false, 7, 7, 0)
	ctrlWait := encodeCtrlHi(4, false, 7, 7, 1)
	pc := 0
	for i := 0; i < 4; i++ {
		fmt.Fprintf(&b, "/*%04x*/ LDG.E.128 R%d, [R20+0x%x] ; /* 0x0 0x%016x */\n", pc, i*4, i*16, ctrl)
		pc += 16
	}
	op := "I2F.U32"
	if useU64 {
		op = "I2F.U64"
	}
	for i := 0; i < 112; i++ {
		c := ctrl
		if i == 0 {
			c = ctrlWait
		}
		fmt.Fprintf(&b, "/*%04x*/ %s R4, R2 ; /* 0x0 0x%016x */\n", pc, op, c)
		pc += 16
		fmt.Fprintf(&b, "/*%04x*/ FFMA R6, R4, R8, R6 ; /* 0x0 0x%016x */\n", pc, ctrl)
		pc += 16
	}
	fmt.Fprintf(&b, "/*%04x*/ STG.E.128 [R24], R6 ; /* 0x0 0x%016x */\n", pc, ctrl)
	return b.String()
}

func TestRetroactiveKInk2ExpertIQ(t *testing.T) {
	p120, err := LookupArchProfile("sm_120")
	if err != nil {
		t.Fatalf("LookupArchProfile(sm_120): %v", err)
	}

	prePred, err := PredictSASS(p120, buildKInk2ExpertIQFixture(true))
	if err != nil {
		t.Fatalf("PredictSASS(pre-fix): %v", err)
	}
	postPred, err := PredictSASS(p120, buildKInk2ExpertIQFixture(false))
	if err != nil {
		t.Fatalf("PredictSASS(post-fix): %v", err)
	}

	if prePred.Dominant != BottleneckPipe || prePred.Diagnosis != DiagPipeI2FU64 {
		t.Fatalf("pre-fix expected PIPE/PIPE_I2F_U64, got %s/%s (HBM=%.1f PIPE=%.1f)",
			prePred.Dominant, prePred.Diagnosis, prePred.THBM, prePred.TPipe)
	}
	if prePred.I2FU64Penalty == nil || !prePred.I2FU64Penalty.IsDominant {
		t.Fatalf("pre-fix expected dominant I2FU64Penalty, got %+v", prePred.I2FU64Penalty)
	}
	if prePred.I2FU64Penalty.PredictedSpeedup < 2.5 {
		t.Fatalf("pre-fix expected PredictedSpeedup >= 2.5x, got %.2fx", prePred.I2FU64Penalty.PredictedSpeedup)
	}

	if postPred.Dominant != BottleneckHBM || postPred.Diagnosis != DiagMemHBM {
		t.Fatalf("post-fix expected HBM/MEM_HBM, got %s/%s", postPred.Dominant, postPred.Diagnosis)
	}
	if postPred.I2FU64Penalty != nil {
		t.Fatalf("post-fix expected nil I2FU64Penalty, got %+v", postPred.I2FU64Penalty)
	}
	ratio := prePred.TotalCycles / postPred.TotalCycles
	if ratio < 2.5 {
		t.Fatalf("expected >=2.5x slowdown on pre-fix k_ink2_expert_iq, got %.2fx", ratio)
	}
}

func TestRetroactiveKInk2ExpertNVFP4(t *testing.T) {
	p120, err := LookupArchProfile("sm_120")
	if err != nil {
		t.Fatalf("LookupArchProfile(sm_120): %v", err)
	}

	ctrlLo := encodeCtrlHi(2, false, 7, 7, 0)
	ctrlWait := encodeCtrlHi(6, false, 7, 7, 1)

	var v1 strings.Builder
	v1.WriteString("// .text.k_ink2_expert_nvfp4_v1\n")
	pc := 0
	for i := 0; i < 16; i++ {
		fmt.Fprintf(&v1, "/*%04x*/ LDG.E R2, [R8+0x%x] ; /* 0x0 0x%016x */\n", pc, i*4, ctrlLo)
		pc += 16
		fmt.Fprintf(&v1, "/*%04x*/ FFMA R4, R2, R6, R4 ; /* 0x0 0x%016x */\n", pc, ctrlWait)
		pc += 16
	}

	var v2 strings.Builder
	v2.WriteString("// .text.k_ink2_expert_nvfp4_v2\n")
	pc = 0
	for i := 0; i < 4; i++ {
		fmt.Fprintf(&v2, "/*%04x*/ LDG.E.128 R2, [R8+0x%x] ; /* 0x0 0x%016x */\n", pc, i*16, ctrlLo)
		pc += 16
	}
	for i := 0; i < 4; i++ {
		c := ctrlLo
		if i == 0 {
			c = ctrlWait
		}
		fmt.Fprintf(&v2, "/*%04x*/ MMA.SYNC.ALIGNED.KIND::F8F6F4 R4, R2, R6, R4 ; /* 0x0 0x%016x */\n", pc, c)
		pc += 16
	}

	predV1, err := PredictSASS(p120, v1.String())
	if err != nil {
		t.Fatalf("PredictSASS(v1): %v", err)
	}
	predV2, err := PredictSASS(p120, v2.String())
	if err != nil {
		t.Fatalf("PredictSASS(v2): %v", err)
	}

	if predV1.Diagnosis != DiagMemWidthNarrow {
		t.Fatalf("v1 expected MEM_WIDTH_NARROW, got %s", predV1.Diagnosis)
	}
	if predV2.Diagnosis != DiagMemHBM {
		t.Fatalf("v2 expected MEM_HBM, got %s", predV2.Diagnosis)
	}
	if predV2.TotalCycles >= predV1.TotalCycles {
		t.Fatalf("expected v2 cycles (%.1f) < v1 cycles (%.1f)", predV2.TotalCycles, predV1.TotalCycles)
	}
	if predV2.EffectiveBWGBps <= predV1.EffectiveBWGBps*3.0 {
		t.Fatalf("expected v2 BW (%.1f) > 3x v1 BW (%.1f)", predV2.EffectiveBWGBps, predV1.EffectiveBWGBps)
	}
}

func TestParseCtrlAndSpillDetection(t *testing.T) {
	hi := encodeCtrlHi(9, true, 2, 3, 0x15)
	cw := ParseCtrl(hi)
	if cw.Stall != 9 || !cw.Yield || cw.WriteBarrier != 2 || cw.ReadBarrier != 3 || cw.WaitMask != 0x15 {
		t.Fatalf("ParseCtrl mismatch: %+v", cw)
	}

	spillSASS := fmt.Sprintf(`
// .text.spilling_kernel
/*0000*/ STL [R1+0x0], R4 ; /* 0x0 0x%016x */
/*0010*/ STL [R1+0x4], R5 ; /* 0x0 0x%016x */
/*0020*/ LDL R4, [R1+0x0] ; /* 0x0 0x%016x */
/*0030*/ LDL R5, [R1+0x4] ; /* 0x0 0x%016x */
`, hi, hi, hi, hi)

	mix, err := ParseSASS(spillSASS)
	if err != nil {
		t.Fatalf("ParseSASS(spill): %v", err)
	}
	if mix.LDL != 2 || mix.STL != 2 || mix.CtrlDecodedCount != 4 || mix.TotalStallCycles != 36 {
		t.Fatalf("unexpected spill mix: %+v", mix)
	}

	p120, _ := LookupArchProfile("sm_120")
	pred := PredictKernel(p120, mix)
	if pred.SpillInsns != 4 || pred.Diagnosis != DiagLocalSpill {
		t.Fatalf("expected SpillInsns=4 DiagLocalSpill, got %d %s", pred.SpillInsns, pred.Diagnosis)
	}
}
