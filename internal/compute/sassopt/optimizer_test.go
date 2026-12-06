package sassopt

import (
	"bytes"
	"context"
	"debug/elf"
	"encoding/binary"
	"errors"
	"math"
	"math/rand"
	"reflect"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute/cubinelf"
	"github.com/anthony-chaudhary/fak/internal/compute/sassaudit"
	"github.com/anthony-chaudhary/fak/internal/compute/sassmodel"
	"github.com/anthony-chaudhary/fak/internal/compute/sassprobe"
)

type testSection struct {
	name      string
	secType   elf.SectionType
	flags     elf.SectionFlag
	addralign uint64
	data      []byte
}

func buildTestCubin(sm uint32, kernelName string, words []InsnWord, extra []testSection) []byte {
	text := make([]byte, len(words)*insnWidthBytes)
	for i, w := range words {
		off := i * insnWidthBytes
		binary.LittleEndian.PutUint64(text[off:off+8], w.Lo)
		binary.LittleEndian.PutUint64(text[off+8:off+16], w.Ctrl.ApplyToUpper(w.Hi))
	}

	sections := make([]testSection, 0, 1+len(extra))
	sections = append(sections, testSection{
		name:      ".text." + kernelName,
		secType:   elf.SHT_PROGBITS,
		flags:     elf.SHF_ALLOC | elf.SHF_EXECINSTR,
		addralign: 128,
		data:      text,
	})
	sections = append(sections, extra...)

	var shstr bytes.Buffer
	shstr.WriteByte(0)
	nameOffs := make([]uint32, len(sections))
	for i, s := range sections {
		nameOffs[i] = uint32(shstr.Len())
		shstr.WriteString(s.name)
		shstr.WriteByte(0)
	}
	shstrNameOff := uint32(shstr.Len())
	shstr.WriteString(".shstrtab")
	shstr.WriteByte(0)

	shnum := uint16(1 + len(sections) + 1)
	shstrndx := shnum - 1

	var body bytes.Buffer
	body.Write(make([]byte, cubinelf.ELF64HeaderSize))

	offsets := make([]uint64, len(sections))
	for i, s := range sections {
		for body.Len()%16 != 0 {
			body.WriteByte(0)
		}
		offsets[i] = uint64(body.Len())
		body.Write(s.data)
	}
	for body.Len()%8 != 0 {
		body.WriteByte(0)
	}
	shstrOff := uint64(body.Len())
	body.Write(shstr.Bytes())
	for body.Len()%8 != 0 {
		body.WriteByte(0)
	}
	shoff := uint64(body.Len())

	writeShdr := func(name uint32, typ elf.SectionType, flags elf.SectionFlag, off, size, align uint64) {
		var sh [cubinelf.ELF64ShdrSize]byte
		binary.LittleEndian.PutUint32(sh[0:4], name)
		binary.LittleEndian.PutUint32(sh[4:8], uint32(typ))
		binary.LittleEndian.PutUint64(sh[8:16], uint64(flags))
		binary.LittleEndian.PutUint64(sh[24:32], off)
		binary.LittleEndian.PutUint64(sh[32:40], size)
		binary.LittleEndian.PutUint64(sh[48:56], align)
		body.Write(sh[:])
	}

	writeShdr(0, elf.SHT_NULL, 0, 0, 0, 0)
	for i, s := range sections {
		align := s.addralign
		if align == 0 {
			align = 8
		}
		writeShdr(nameOffs[i], s.secType, s.flags, offsets[i], uint64(len(s.data)), align)
	}
	writeShdr(shstrNameOff, elf.SHT_STRTAB, 0, shstrOff, uint64(shstr.Len()), 1)

	out := body.Bytes()
	copy(out[0:4], []byte{0x7f, 'E', 'L', 'F'})
	out[4] = byte(elf.ELFCLASS64)
	out[5] = byte(elf.ELFDATA2LSB)
	out[6] = byte(elf.EV_CURRENT)
	out[7] = byte(cubinelf.ELFOSABI_CUDA)
	out[8] = cubinelf.ABIVersionCUDA13
	binary.LittleEndian.PutUint16(out[16:18], uint16(elf.ET_EXEC))
	binary.LittleEndian.PutUint16(out[18:20], uint16(cubinelf.EM_CUDA))
	binary.LittleEndian.PutUint32(out[20:24], uint32(elf.EV_CURRENT))
	binary.LittleEndian.PutUint64(out[40:48], shoff)
	eFlags := cubinelf.EncodeSMArchFlags(cubinelf.ABIVersionCUDA13, sm, sm, true)
	binary.LittleEndian.PutUint32(out[48:52], eFlags)
	binary.LittleEndian.PutUint16(out[52:54], cubinelf.ELF64HeaderSize)
	binary.LittleEndian.PutUint16(out[58:60], cubinelf.ELF64ShdrSize)
	binary.LittleEndian.PutUint16(out[60:62], shnum)
	binary.LittleEndian.PutUint16(out[62:64], shstrndx)
	return out
}

type funcOracle struct {
	fn func(ctx context.Context, base, cand []byte, kernel string) (OracleResult, error)
}

func (f funcOracle) Verify(ctx context.Context, base, cand []byte, kernel string) (OracleResult, error) {
	return f.fn(ctx, base, cand, kernel)
}

type funcHarness struct {
	fn func(ctx context.Context, cubin []byte, kernel string) (TimingSample, error)
}

func (f funcHarness) Measure(ctx context.Context, cubin []byte, kernel string) (TimingSample, error) {
	return f.fn(ctx, cubin, kernel)
}

func makeDecodeKernelFixture() ([]byte, []InsnMeta, sassmodel.InstructionMix) {
	words := []InsnWord{
		{
			Lo: 0x0000000100027381,
			Hi: 0x0000000000045678,
			Ctrl: sassaudit.ControlWord{
				Stall:        10,
				Yield:        true,
				WriteBarrier: 0,
				ReadBarrier:  sassaudit.BarrierNone,
				WaitMask:     0,
				Reuse:        0x1,
			},
		},
		{
			Lo: 0x0000000200047221,
			Hi: 0x0000000000012345,
			Ctrl: sassaudit.ControlWord{
				Stall:        9,
				Yield:        true,
				WriteBarrier: sassaudit.BarrierNone,
				ReadBarrier:  sassaudit.BarrierNone,
				WaitMask:     0,
				Reuse:        0x2,
			},
		},
		{
			Lo: 0x0000000300067223,
			Hi: 0x000000000009abcd,
			Ctrl: sassaudit.ControlWord{
				Stall:        11,
				Yield:        true,
				WriteBarrier: sassaudit.BarrierNone,
				ReadBarrier:  sassaudit.BarrierNone,
				WaitMask:     1 << 0,
				Reuse:        0x0,
			},
		},
		{
			Lo: 0x0000000400087225,
			Hi: 0x00000000000fedcb,
			Ctrl: sassaudit.ControlWord{
				Stall:        8,
				Yield:        false,
				WriteBarrier: sassaudit.BarrierNone,
				ReadBarrier:  sassaudit.BarrierNone,
				WaitMask:     0,
				Reuse:        0x4,
			},
		},
	}
	extra := []testSection{
		{
			name:    ".nv.info.k_decode",
			secType: cubinelf.SHT_CUDA_INFO,
			data:    []byte{0x04, 0x2f, 0x04, 0x00, 0x20, 0x00, 0x00, 0x00},
		},
	}
	cubin := buildTestCubin(120, "k_decode", words, extra)
	insns := []InsnMeta{
		{Index: 0, BaseOp: "LDG", RawOpcode: "LDG.E.128", Pipe: sassmodel.PipeLDG, IsAsync: true, MinDelay: 2},
		{Index: 1, BaseOp: "FADD", RawOpcode: "FADD", Pipe: sassmodel.PipeFP32, MinDelay: 1},
		{Index: 2, BaseOp: "FMUL", RawOpcode: "FMUL", Pipe: sassmodel.PipeFP32, DependsOn: []int{0, 1}, MinDelay: 1},
		{Index: 3, BaseOp: "FFMA", RawOpcode: "FFMA", Pipe: sassmodel.PipeFP32, DependsOn: []int{2}, MinDelay: 1},
	}
	mix := sassmodel.InstructionMix{
		KernelName:     "k_decode",
		Arch:           "sm_120",
		TotalInsns:     4,
		LDG128:         1,
		FP32:           3,
		WarpsPerSM:     8,
		LoopIterations: 64,
		L2HitRate:      0.90,
	}
	return cubin, insns, mix
}

func TestControlWordELFRoundTripPreservesOpcodesAndHeaders(t *testing.T) {
	cubin, _, _ := makeDecodeKernelFixture()
	kt, err := ExtractKernelText(cubin, "k_decode")
	if err != nil {
		t.Fatalf("ExtractKernelText failed: %v", err)
	}
	if kt.KernelName != "k_decode" || kt.SMArch != 120 || len(kt.Words) != 4 {
		t.Fatalf("unexpected KernelText: name=%q sm=%d words=%d", kt.KernelName, kt.SMArch, len(kt.Words))
	}

	controls := kt.Controls()
	controls[0].Stall = 4
	controls[1].Stall = 4
	controls[1].Yield = false
	controls[2].Stall = 3

	patched, err := PatchKernelControls(cubin, "k_decode", controls)
	if err != nil {
		t.Fatalf("PatchKernelControls failed: %v", err)
	}
	if err := VerifyControlOnlyPatch(cubin, patched, "k_decode"); err != nil {
		t.Fatalf("VerifyControlOnlyPatch failed: %v", err)
	}

	kt2, err := ExtractKernelText(patched, "k_decode")
	if err != nil {
		t.Fatalf("ExtractKernelText(patched) failed: %v", err)
	}
	if !reflect.DeepEqual(kt2.Controls(), controls) {
		t.Fatalf("round-trip controls mismatch:\ngot  %+v\nwant %+v", kt2.Controls(), controls)
	}
	for i := range kt.Words {
		if kt2.Words[i].Lo != kt.Words[i].Lo {
			t.Fatalf("insn %d Lo corrupted: got 0x%x want 0x%x", i, kt2.Words[i].Lo, kt.Words[i].Lo)
		}
		if (kt2.Words[i].Hi & ctrlLower41Mask) != (kt.Words[i].Hi & ctrlLower41Mask) {
			t.Fatalf("insn %d lower 41 bits of Hi corrupted", i)
		}
	}

	corruptedOpcode := append([]byte(nil), patched...)
	corruptedOpcode[kt.Offset] ^= 0x01
	if err := VerifyControlOnlyPatch(cubin, corruptedOpcode, "k_decode"); !errors.Is(err, ErrOpcodeCorrupted) {
		t.Fatalf("expected ErrOpcodeCorrupted on opcode bit flip, got %v", err)
	}

	corruptedHeader := append([]byte(nil), patched...)
	corruptedHeader[16] ^= 0x01
	if err := VerifyControlOnlyPatch(cubin, corruptedHeader, "k_decode"); !errors.Is(err, ErrOpcodeCorrupted) {
		t.Fatalf("expected ErrOpcodeCorrupted on ELF header mutation, got %v", err)
	}
}

func TestComputeMinDelayFloorsFromMicroarchProfile(t *testing.T) {
	prof, err := sassprobe.BuildSimulatedProfile("sm_120")
	if err != nil {
		t.Fatalf("BuildSimulatedProfile failed: %v", err)
	}
	insns := []InsnMeta{
		{Index: 0, BaseOp: "FADD", MinDelay: 1},
		{Index: 1, BaseOp: "FMUL", DependsOn: []int{0}, MinDelay: 1},
		{Index: 2, BaseOp: "ISETP", MinDelay: 1},
		{Index: 3, BaseOp: "BRA", DependsOn: []int{2}, MinDelay: 1},
	}
	floors := ComputeMinDelayFloors(prof, insns)
	if floors[0] != 4 {
		t.Fatalf("FADD->FMUL floor = %d, want 4", floors[0])
	}
	if floors[2] != 13 {
		t.Fatalf("ISETP->BRA floor = %d, want 13", floors[2])
	}

	distInsns := []InsnMeta{
		{Index: 0, BaseOp: "FADD", MinDelay: 1},
		{Index: 1, BaseOp: "IADD3", MinDelay: 1},
		{Index: 2, BaseOp: "FMUL", DependsOn: []int{0}, MinDelay: 1},
	}
	distFloors := ComputeMinDelayFloors(prof, distInsns)
	if distFloors[0] != 3 {
		t.Fatalf("distance-2 FADD->FMUL floor = %d, want 3", distFloors[0])
	}
}

func TestValidateScheduleDependencySlotSafetyInvariants(t *testing.T) {
	baseline := []sassaudit.ControlWord{
		{Stall: 8, WriteBarrier: 0, ReadBarrier: sassaudit.BarrierNone, Reuse: 0x1},
		{Stall: 6, WriteBarrier: sassaudit.BarrierNone, ReadBarrier: sassaudit.BarrierNone, Reuse: 0x2},
		{Stall: 5, WriteBarrier: sassaudit.BarrierNone, ReadBarrier: sassaudit.BarrierNone, WaitMask: 1 << 0},
	}
	constraints := ScheduleConstraints{
		MinDelayFloors: []uint8{2, 4, 1},
	}

	if err := ValidateSchedule(baseline, baseline, constraints); err != nil {
		t.Fatalf("baseline should validate: %v", err)
	}

	belowFloor := cloneControls(baseline)
	belowFloor[1].Stall = 3
	if err := ValidateSchedule(baseline, belowFloor, constraints); !errors.Is(err, ErrIllegalSchedule) {
		t.Fatalf("expected ErrIllegalSchedule for stall below floor, got %v", err)
	}

	danglingWait := cloneControls(baseline)
	danglingWait[1].WaitMask = 1 << 3
	if err := ValidateSchedule(baseline, danglingWait, constraints); !errors.Is(err, ErrIllegalSchedule) {
		t.Fatalf("expected ErrIllegalSchedule for wait on unproduced barrier, got %v", err)
	}

	droppedWait := cloneControls(baseline)
	droppedWait[2].WaitMask = 0
	if err := ValidateSchedule(baseline, droppedWait, constraints); !errors.Is(err, ErrIllegalSchedule) {
		t.Fatalf("expected ErrIllegalSchedule for dropped barrier wait, got %v", err)
	}

	clobberSlot := cloneControls(baseline)
	clobberSlot[1].WriteBarrier = 0
	if err := ValidateSchedule(baseline, clobberSlot, constraints); !errors.Is(err, ErrIllegalSchedule) {
		t.Fatalf("expected ErrIllegalSchedule for barrier slot clobber, got %v", err)
	}

	invalidSlot := cloneControls(baseline)
	invalidSlot[1].WriteBarrier = 6
	if err := ValidateSchedule(baseline, invalidSlot, constraints); !errors.Is(err, ErrIllegalSchedule) {
		t.Fatalf("expected ErrIllegalSchedule for barrier slot 6, got %v", err)
	}

	reuseMutated := cloneControls(baseline)
	reuseMutated[0].Reuse = 0x3
	if err := ValidateSchedule(baseline, reuseMutated, constraints); !errors.Is(err, ErrIllegalSchedule) {
		t.Fatalf("expected ErrIllegalSchedule for mutated reuse mask, got %v", err)
	}

	validRemap := cloneControls(baseline)
	validRemap[0].WriteBarrier = 2
	validRemap[2].WaitMask = 1 << 2
	if err := ValidateSchedule(baseline, validRemap, constraints); err != nil {
		t.Fatalf("valid barrier remap should pass: %v", err)
	}
}

func TestGenerateCandidatesDeterministicAndLegalityFiltered(t *testing.T) {
	cubin, insns, mix := makeDecodeKernelFixture()
	kt, err := ExtractKernelText(cubin, "k_decode")
	if err != nil {
		t.Fatalf("ExtractKernelText failed: %v", err)
	}
	prof, err := sassprobe.BuildSimulatedProfile("sm_120")
	if err != nil {
		t.Fatalf("BuildSimulatedProfile failed: %v", err)
	}
	arch, err := sassmodel.FromMicroarchProfile(prof)
	if err != nil {
		t.Fatalf("FromMicroarchProfile failed: %v", err)
	}
	constraints := ScheduleConstraints{
		MinDelayFloors: ComputeMinDelayFloors(prof, insns),
		Insns:          insns,
	}
	cfg := DefaultSearchConfig()
	base := kt.Controls()

	c1 := GenerateCandidates(base, base, constraints, arch, mix, cfg)
	c2 := GenerateCandidates(base, base, constraints, arch, mix, cfg)
	if len(c1) == 0 {
		t.Fatal("expected non-empty candidate set")
	}
	if !reflect.DeepEqual(c1, c2) {
		t.Fatal("GenerateCandidates is not deterministic")
	}
	for i, c := range c1 {
		if err := ValidateSchedule(base, c.Controls, constraints); err != nil {
			t.Fatalf("candidate %d (%s) failed ValidateSchedule: %v", i, c.ID, err)
		}
		if i > 0 && c.PredictedCycles < c1[i-1].PredictedCycles {
			t.Fatalf("candidates not sorted by PredictedCycles at %d: %v < %v", i, c.PredictedCycles, c1[i-1].PredictedCycles)
		}
	}
}

func TestOptimizeConvergesWithModelHarnessAndSignsReceipt(t *testing.T) {
	cubin, insns, mix := makeDecodeKernelFixture()
	prof, err := sassprobe.BuildSimulatedProfile("sm_120")
	if err != nil {
		t.Fatalf("BuildSimulatedProfile failed: %v", err)
	}
	arch, err := sassmodel.FromMicroarchProfile(prof)
	if err != nil {
		t.Fatalf("FromMicroarchProfile failed: %v", err)
	}

	oracle := funcOracle{
		fn: func(_ context.Context, _, _ []byte, _ string) (OracleResult, error) {
			return OracleResult{BitExact: true, VectorsChecked: 64}, nil
		},
	}
	harness := &ModelTimingHarness{
		Arch:       arch,
		BaseMix:    mix,
		KernelName: "k_decode",
	}
	cfg := DefaultSearchConfig()
	cfg.MinSpeedupRatio = 1.005

	req := OptimizeRequest{
		Cubin:            cubin,
		KernelName:       "k_decode",
		MicroarchProfile: prof,
		BaseMix:          &mix,
		Insns:            insns,
		Config:           cfg,
		Oracle:           oracle,
		Harness:          harness,
	}

	res1, err := Optimize(context.Background(), req)
	if err != nil {
		t.Fatalf("Optimize run 1 failed: %v", err)
	}
	res2, err := Optimize(context.Background(), req)
	if err != nil {
		t.Fatalf("Optimize run 2 failed: %v", err)
	}

	if !res1.Improved {
		t.Fatalf("expected Improved=true, got false (speedup=%.4f)", res1.Receipt.Speedup)
	}
	if res1.Receipt.Speedup <= 1.05 {
		t.Fatalf("expected >5%% speedup on stall-heavy fixture, got %.4fx", res1.Receipt.Speedup)
	}
	if err := VerifyControlOnlyPatch(cubin, res1.PatchedCubin, "k_decode"); err != nil {
		t.Fatalf("patched cubin failed VerifyControlOnlyPatch: %v", err)
	}
	if !reflect.DeepEqual(res1.Controls, res2.Controls) || res1.Receipt.PatchedTextSHA256 != res2.Receipt.PatchedTextSHA256 {
		t.Fatal("Optimize is not deterministic across runs")
	}

	floors := ComputeMinDelayFloors(prof, insns)
	for i, c := range res1.Controls {
		if c.Stall < floors[i] {
			t.Fatalf("final insn %d stall %d below floor %d", i, c.Stall, floors[i])
		}
	}

	if err := res1.Receipt.Verify(nil); err != nil {
		t.Fatalf("receipt verification failed: %v", err)
	}
	tampered := res1.Receipt
	tampered.Speedup += 0.5
	if err := tampered.Verify(nil); err == nil {
		t.Fatal("expected tampered receipt to fail Verify")
	}
}

func TestOptimizeRollbackOnSingleBitOracleMismatch(t *testing.T) {
	cubin, insns, mix := makeDecodeKernelFixture()
	prof, err := sassprobe.BuildSimulatedProfile("sm_120")
	if err != nil {
		t.Fatalf("BuildSimulatedProfile failed: %v", err)
	}
	arch, err := sassmodel.FromMicroarchProfile(prof)
	if err != nil {
		t.Fatalf("FromMicroarchProfile failed: %v", err)
	}

	measureCalls := 0
	harness := funcHarness{
		fn: func(ctx context.Context, c []byte, k string) (TimingSample, error) {
			measureCalls++
			mh := &ModelTimingHarness{Arch: arch, BaseMix: mix, KernelName: k}
			return mh.Measure(ctx, c, k)
		},
	}
	rejectAllOracle := funcOracle{
		fn: func(_ context.Context, _, _ []byte, _ string) (OracleResult, error) {
			return OracleResult{
				BitExact:           false,
				VectorsChecked:     16,
				FirstMismatchIndex: 7,
				ExpectedBits:       0x3f800000,
				ActualBits:         0x3f800001,
			}, nil
		},
	}

	cfg := DefaultSearchConfig()
	cfg.MaxEvaluations = 8
	res, err := Optimize(context.Background(), OptimizeRequest{
		Cubin:            cubin,
		KernelName:       "k_decode",
		MicroarchProfile: prof,
		BaseMix:          &mix,
		Insns:            insns,
		Config:           cfg,
		Oracle:           rejectAllOracle,
		Harness:          harness,
	})
	if err != nil {
		t.Fatalf("Optimize failed: %v", err)
	}
	if res.Improved {
		t.Fatal("expected Improved=false when oracle rejects all candidates")
	}
	if !bytes.Equal(res.PatchedCubin, cubin) {
		t.Fatal("expected rollback to original cubin bytes on oracle mismatch")
	}
	if measureCalls != 1 {
		t.Fatalf("expected exactly 1 baseline Measure call (zero candidate timings after oracle fail), got %d", measureCalls)
	}
	if len(res.Receipt.Evaluations) == 0 {
		t.Fatal("expected recorded rejected evaluations")
	}
	for _, ev := range res.Receipt.Evaluations {
		if ev.Outcome != OutcomeRejectedOracle || !ev.RolledBack || ev.ABBA != nil {
			t.Fatalf("unexpected evaluation record on oracle failure: %+v", ev)
		}
	}
}

func TestRunABBAInterleavingAndInconsistencyRejection(t *testing.T) {
	cubin, _, _ := makeDecodeKernelFixture()
	kt, err := ExtractKernelText(cubin, "k_decode")
	if err != nil {
		t.Fatalf("ExtractKernelText failed: %v", err)
	}
	alt := kt.Controls()
	alt[0].Stall = 4
	candCubin, err := PatchKernelControls(cubin, "k_decode", alt)
	if err != nil {
		t.Fatalf("PatchKernelControls failed: %v", err)
	}

	var order []string
	h := funcHarness{
		fn: func(_ context.Context, c []byte, _ string) (TimingSample, error) {
			if bytes.Equal(c, cubin) {
				order = append(order, "A")
				return TimingSample{DurationNS: 100.0}, nil
			}
			order = append(order, "B")
			return TimingSample{DurationNS: 85.0}, nil
		},
	}

	res, err := RunABBA(context.Background(), h, cubin, candCubin, "k_decode", 2)
	if err != nil {
		t.Fatalf("RunABBA failed: %v", err)
	}
	wantOrder := []string{"A", "B", "B", "A", "A", "B", "B", "A"}
	if !reflect.DeepEqual(order, wantOrder) {
		t.Fatalf("ABBA interleaving order = %v, want %v", order, wantOrder)
	}
	if !res.Consistent || math.Abs(res.Speedup-(100.0/85.0)) > 1e-6 {
		t.Fatalf("unexpected ABBA result: %+v", res)
	}

	callIdx := 0
	noisy := funcHarness{
		fn: func(_ context.Context, c []byte, _ string) (TimingSample, error) {
			callIdx++
			if bytes.Equal(c, cubin) {
				return TimingSample{DurationNS: 100.0}, nil
			}
			if callIdx <= 4 {
				return TimingSample{DurationNS: 90.0}, nil
			}
			return TimingSample{DurationNS: 110.0}, nil
		},
	}
	noisyRes, err := RunABBA(context.Background(), noisy, cubin, candCubin, "k_decode", 3)
	if err != nil {
		t.Fatalf("RunABBA noisy failed: %v", err)
	}
	if noisyRes.Consistent {
		t.Fatalf("expected noisy ABBA result to be marked inconsistent: %+v", noisyRes)
	}
}

func TestPropertyRandomSchedulePatchesPreserveInvariants(t *testing.T) {
	rng := rand.New(rand.NewSource(20261206))
	prof, err := sassprobe.BuildSimulatedProfile("sm_120")
	if err != nil {
		t.Fatalf("BuildSimulatedProfile failed: %v", err)
	}
	arch, err := sassmodel.FromMicroarchProfile(prof)
	if err != nil {
		t.Fatalf("FromMicroarchProfile failed: %v", err)
	}
	cfg := DefaultSearchConfig()
	cfg.MaxCandidatesStep = 12

	for trial := 0; trial < 50; trial++ {
		n := 3 + rng.Intn(6)
		words := make([]InsnWord, n)
		insns := make([]InsnMeta, n)
		barSlot := uint8(rng.Intn(numBarrierSlots))
		for i := 0; i < n; i++ {
			ctrl := sassaudit.ControlWord{
				Stall:        uint8(4 + rng.Intn(12)),
				Yield:        rng.Intn(2) == 1,
				WriteBarrier: sassaudit.BarrierNone,
				ReadBarrier:  sassaudit.BarrierNone,
				Reuse:        uint8(rng.Intn(16)),
				Reserved:     uint8(rng.Intn(4)),
			}
			if i == 0 {
				ctrl.WriteBarrier = barSlot
			}
			if i == n-1 {
				ctrl.WaitMask = 1 << barSlot
			}
			words[i] = InsnWord{
				Lo:   rng.Uint64(),
				Hi:   rng.Uint64() & ctrlLower41Mask,
				Ctrl: ctrl,
			}
			insns[i] = InsnMeta{
				Index:    i,
				BaseOp:   "FFMA",
				MinDelay: uint8(1 + rng.Intn(4)),
			}
		}

		cubin := buildTestCubin(120, "k_prop", words, nil)
		kt, err := ExtractKernelText(cubin, "k_prop")
		if err != nil {
			t.Fatalf("trial %d ExtractKernelText: %v", trial, err)
		}
		base := kt.Controls()
		constraints := ScheduleConstraints{
			MinDelayFloors: ComputeMinDelayFloors(prof, insns),
			Insns:          insns,
		}
		mix := sassmodel.InstructionMix{
			KernelName:     "k_prop",
			Arch:           "sm_120",
			TotalInsns:     n,
			FP32:           n,
			WarpsPerSM:     8,
			LoopIterations: 16,
		}

		cands := GenerateCandidates(base, base, constraints, arch, mix, cfg)
		for _, cand := range cands {
			if err := ValidateSchedule(base, cand.Controls, constraints); err != nil {
				t.Fatalf("trial %d cand %s invalid: %v", trial, cand.ID, err)
			}
			patched, err := PatchKernelControls(cubin, "k_prop", cand.Controls)
			if err != nil {
				t.Fatalf("trial %d cand %s patch failed: %v", trial, cand.ID, err)
			}
			if err := VerifyControlOnlyPatch(cubin, patched, "k_prop"); err != nil {
				t.Fatalf("trial %d cand %s opcode invariance failed: %v", trial, cand.ID, err)
			}
			ktPatched, err := ExtractKernelText(patched, "k_prop")
			if err != nil {
				t.Fatalf("trial %d cand %s re-extract failed: %v", trial, cand.ID, err)
			}
			if !reflect.DeepEqual(ktPatched.Controls(), cand.Controls) {
				t.Fatalf("trial %d cand %s control round-trip mismatch", trial, cand.ID)
			}
			pred := EstimateSchedule(arch, mix, cand.Controls)
			if math.IsNaN(pred.TotalCycles) || math.IsInf(pred.TotalCycles, 0) || pred.TotalCycles < 0 {
				t.Fatalf("trial %d cand %s invalid prediction %v", trial, cand.ID, pred.TotalCycles)
			}
		}
	}
}

func TestGPUABBAHarnessSkipsWithoutCUDAGPU(t *testing.T) {
	h := NewGPUABBAHarness(0, 5, 25)
	if h.Available() {
		t.Skip("CUDA GPU harness available on host; skipping offline unavailability check")
	}
	_, err := h.Measure(context.Background(), nil, "k_decode")
	if !errors.Is(err, ErrNoCUDAGPU) {
		t.Fatalf("expected ErrNoCUDAGPU on non-CUDA build, got %v", err)
	}
}
