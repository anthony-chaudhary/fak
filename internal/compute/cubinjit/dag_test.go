package cubinjit

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func TestCompileCubinELFStructureAndVerify(t *testing.T) {
	k, err := Compile(BuildSAXPY(), CompileOptions{SM: 120, Vectorize128: true})
	if err != nil {
		t.Fatalf("Compile(saxpy): %v", err)
	}
	if len(k.Cubin) == 0 {
		t.Fatal("empty cubin")
	}

	proof, err := VerifyCubin(k.Cubin, "saxpy")
	if err != nil {
		t.Fatalf("VerifyCubin: %v", err)
	}
	if !proof.Proven() {
		t.Fatalf("expected proven CubinProof: %+v", proof)
	}
	if proof.SM != 120 || proof.ParamBase != ParamBaseBlackwell {
		t.Fatalf("unexpected proof: %+v", proof)
	}

	ef, err := elf.NewFile(bytes.NewReader(k.Cubin))
	if err != nil {
		t.Fatalf("elf.NewFile: %v", err)
	}
	defer ef.Close()

	if ef.Class != elf.ELFCLASS64 || ef.Data != elf.ELFDATA2LSB {
		t.Fatalf("unexpected ELF class/data: %v/%v", ef.Class, ef.Data)
	}
	if ef.Type != elf.ET_EXEC || ef.Machine != elf.EM_CUDA {
		t.Fatalf("unexpected ELF type/machine: %v/%v", ef.Type, ef.Machine)
	}
	if len(ef.Sections) != 8 { //boundarylint:ignore CHANGE_DETECTOR_TEST the emitted cubin layout has 8 fixed ELF sections
		t.Fatalf("section count=%d want 8", len(ef.Sections))
	}

	textSec := ef.Section(".text.saxpy")
	if textSec == nil {
		t.Fatal("missing .text.saxpy")
	}
	if textSec.Size == 0 || textSec.Size%16 != 0 {
		t.Fatalf(".text.saxpy size=%d must be non-zero multiple of 16", textSec.Size)
	}

	syms, err := ef.Symbols()
	if err != nil {
		t.Fatalf("ef.Symbols: %v", err)
	}
	foundEntry := false
	for _, s := range syms {
		if s.Name == "saxpy" {
			foundEntry = true
			if elf.ST_TYPE(s.Info) != elf.STT_FUNC || s.Other != STOCUDAEntry || s.Size != textSec.Size {
				t.Fatalf("unexpected entry symbol: %+v", s)
			}
		}
	}
	if !foundEntry {
		t.Fatal("missing global entry symbol saxpy")
	}
}

func TestCompileNVInfoAndParamLayout(t *testing.T) {
	k, err := Compile(BuildSAXPY(), CompileOptions{SM: 120, Vectorize128: false})
	if err != nil {
		t.Fatalf("Compile(saxpy): %v", err)
	}

	wantOffsets := []uint16{0, 8, 16, 20}
	wantSizes := []uint16{8, 8, 4, 4}
	if len(k.Params) != len(wantOffsets) {
		t.Fatalf("param count=%d want %d", len(k.Params), len(wantOffsets))
	}
	for i, p := range k.Params {
		if p.Offset != wantOffsets[i] {
			t.Fatalf("param[%d] (%s) offset=%d want %d", i, p.Name, p.Offset, wantOffsets[i])
		}
		if p.CBankAddr != ParamBaseBlackwell+wantOffsets[i] {
			t.Fatalf("param[%d] cbank=0x%x want 0x%x", i, p.CBankAddr, ParamBaseBlackwell+wantOffsets[i])
		}
		if p.Size != wantSizes[i] {
			t.Fatalf("param[%d] size=%d want %d", i, p.Size, wantSizes[i])
		}
	}

	ef, err := elf.NewFile(bytes.NewReader(k.Cubin))
	if err != nil {
		t.Fatalf("elf.NewFile: %v", err)
	}
	defer ef.Close()

	nvInfoRaw, err := ef.Section(".nv.info").Data()
	if err != nil {
		t.Fatalf(".nv.info read: %v", err)
	}
	nvInfoRecs, err := ParseNVInfo(nvInfoRaw)
	if err != nil {
		t.Fatalf("ParseNVInfo(.nv.info): %v", err)
	}
	foundRegCount := false
	for _, r := range nvInfoRecs {
		if r.Attr == EIATTRRegCount {
			foundRegCount = true
			if len(r.Value) != 8 { //boundarylint:ignore CHANGE_DETECTOR_TEST ELF EIATTR value is an 8-byte record field
				t.Fatalf("EIATTR_REGCOUNT payload len=%d want 8", len(r.Value))
			}
			gotRegs := binary.LittleEndian.Uint32(r.Value[4:8])
			if gotRegs != k.RegCount {
				t.Fatalf("EIATTR_REGCOUNT=%d want %d", gotRegs, k.RegCount)
			}
		}
	}
	if !foundRegCount {
		t.Fatal("missing EIATTR_REGCOUNT (0x2f) in .nv.info")
	}

	nvInfoKRaw, err := ef.Section(".nv.info.saxpy").Data()
	if err != nil {
		t.Fatalf(".nv.info.saxpy read: %v", err)
	}
	nvInfoKRecs, err := ParseNVInfo(nvInfoKRaw)
	if err != nil {
		t.Fatalf("ParseNVInfo(.nv.info.saxpy): %v", err)
	}
	foundCBank := false
	kparamCount := 0
	for _, r := range nvInfoKRecs {
		switch r.Attr {
		case EIATTRParamCBank:
			foundCBank = true
			if len(r.Value) != 8 { //boundarylint:ignore CHANGE_DETECTOR_TEST ELF EIATTR value is an 8-byte record field
				t.Fatalf("EIATTR_PARAM_CBANK len=%d want 8", len(r.Value))
			}
			base := binary.LittleEndian.Uint16(r.Value[4:6])
			size := binary.LittleEndian.Uint16(r.Value[6:8])
			if base != ParamBaseBlackwell || size != 24 {
				t.Fatalf("EIATTR_PARAM_CBANK base=0x%x size=%d want 0x%x/24", base, size, ParamBaseBlackwell)
			}
		case EIATTRKParamInfo:
			if len(r.Value) != 12 { //boundarylint:ignore CHANGE_DETECTOR_TEST ELF EIATTR_KPARAM_INFO value is a 12-byte record field
				t.Fatalf("EIATTR_KPARAM_INFO len=%d want 12", len(r.Value))
			}
			ord := int(binary.LittleEndian.Uint16(r.Value[4:6]))
			off := binary.LittleEndian.Uint16(r.Value[6:8])
			sz := uint16(binary.LittleEndian.Uint32(r.Value[8:12]) >> 18)
			if ord < 0 || ord >= len(wantOffsets) {
				t.Fatalf("unexpected kparam ordinal %d", ord)
			}
			if off != wantOffsets[ord] || sz != wantSizes[ord] {
				t.Fatalf("kparam[%d] off=%d sz=%d want %d/%d", ord, off, sz, wantOffsets[ord], wantSizes[ord])
			}
			kparamCount++
		}
	}
	if !foundCBank {
		t.Fatal("missing EIATTR_PARAM_CBANK (0x0a)")
	}
	if kparamCount != 4 {
		t.Fatalf("EIATTR_KPARAM_INFO count=%d want 4", kparamCount)
	}

	const0Sec := ef.Section(".nv.constant0.saxpy")
	if const0Sec == nil || const0Sec.Size != uint64(ParamBaseBlackwell)+24 {
		t.Fatalf(".nv.constant0.saxpy = %+v want size 0x%x", const0Sec, uint64(ParamBaseBlackwell)+24)
	}
}

func TestBranchLabelPatching(t *testing.T) {
	t.Run("forward_and_backward_relative_offsets", func(t *testing.T) {
		asm := NewAssembler()
		asm.Label("loop_head")
		asm.Emit(Instruction{Op: OpSASSBSSY, Word: EncodeBSSY(0, 0), Target: "done"})
		asm.Emit(Instruction{Op: OpSASSBRA, Word: EncodeBRA(0, false, 0), Pred: 0, Target: "done"})
		asm.Emit(Instruction{Op: OpSASSFADD, Word: EncodeFADD(2, 0, 1), Defs: []uint8{2}, Uses: []uint8{0, 1}})
		asm.Emit(Instruction{Op: OpSASSBRA, Word: EncodeBRA(PredPT, false, 0), Pred: PredPT, Target: "loop_head"})
		asm.Label("done")
		asm.Emit(Instruction{Op: OpSASSBSYNC, Word: EncodeBSYNC(0)})
		asm.Emit(Instruction{Op: OpSASSEXIT, Word: EncodeEXIT()})

		prog, raw, err := asm.Assemble()
		if err != nil {
			t.Fatalf("Assemble: %v", err)
		}
		if len(raw) != len(prog)*16 {
			t.Fatalf("raw len=%d want %d", len(raw), len(prog)*16)
		}
		if got := DecodeRelOffset(prog[0].Word); got != 48 {
			t.Fatalf("BSSY relBytes=%d want 48", got)
		}
		if got := DecodeRelOffset(prog[1].Word); got != 32 {
			t.Fatalf("forward BRA relBytes=%d want 32", got)
		}
		if got := DecodeRelOffset(prog[3].Word); got != -64 {
			t.Fatalf("backward BRA relBytes=%d want -64", got)
		}
	})

	t.Run("unresolved_label_errors", func(t *testing.T) {
		asm := NewAssembler()
		asm.Emit(Instruction{Op: OpSASSBRA, Word: EncodeBRA(0, false, 0), Pred: 0, Target: "missing"})
		if _, _, err := asm.Assemble(); err == nil {
			t.Fatal("expected error for unresolved label")
		}
	})
}

func TestScheduleEncodeDecodeAndForwardScheduler(t *testing.T) {
	t.Run("schedule_bitfield_roundtrip", func(t *testing.T) {
		want := Schedule{
			Delay:        11,
			Yield:        true,
			WriteBarrier: 3,
			ReadBarrier:  5,
			WaitMask:     0x2b,
			Reuse:        0x0a,
		}
		w := ApplySchedule(Word{Lo: 0x123456789abcdef0, Hi: 0x000001ffffffffff}, want)
		got := DecodeSchedule(w)
		if got != want {
			t.Fatalf("DecodeSchedule=%+v want %+v", got, want)
		}
		if w.Lo != 0x123456789abcdef0 {
			t.Fatalf("Lo modified: 0x%x", w.Lo)
		}
		if w.Hi&ctrlPayloadMaskHi != 0x000001ffffffffff {
			t.Fatalf("non-schedule Hi bits modified: 0x%x", w.Hi&ctrlPayloadMaskHi)
		}
	})

	t.Run("varlat_write_barrier_and_consumer_wait_mask", func(t *testing.T) {
		asm := NewAssembler()
		asm.Emit(Instruction{
			Op:     OpSASSLDG128,
			Word:   EncodeLDG(4, 2, true),
			Defs:   []uint8{4, 5, 6, 7},
			Uses:   []uint8{2, 3},
			VarLat: true,
		})
		asm.Emit(Instruction{
			Op:      OpSASSFFMA,
			Word:    EncodeFFMA(8, 4, 5, 6),
			Defs:    []uint8{8},
			Uses:    []uint8{4, 5, 6},
			Latency: 4,
		})
		asm.Emit(Instruction{
			Op:      OpSASSFADD,
			Word:    EncodeFADD(9, 8, 7),
			Defs:    []uint8{9},
			Uses:    []uint8{8, 7},
			Latency: 4,
		})
		asm.Emit(Instruction{Op: OpSASSEXIT, Word: EncodeEXIT()})

		prog, _, err := asm.Assemble()
		if err != nil {
			t.Fatalf("Assemble: %v", err)
		}
		ldgSched := DecodeSchedule(prog[0].Word)
		if ldgSched.WriteBarrier >= 6 {
			t.Fatalf("LDG.E.128 write barrier=%d want 0..5", ldgSched.WriteBarrier)
		}
		ffmaSched := DecodeSchedule(prog[1].Word)
		wantMask := uint8(1 << ldgSched.WriteBarrier)
		if ffmaSched.WaitMask&wantMask == 0 {
			t.Fatalf("FFMA wait_mask=0x%x missing LDG barrier bit 0x%x", ffmaSched.WaitMask, wantMask)
		}
		if ffmaSched.Delay < 3 {
			t.Fatalf("FFMA delay=%d want >=3 for dependent FADD hazard", ffmaSched.Delay)
		}
	})
}

func TestCompilePresetsAndVectorize128(t *testing.T) {
	presets := []struct {
		name  string
		build func() *DAG
	}{
		{name: "saxpy", build: BuildSAXPY},
		{name: "vadd", build: BuildVAdd},
		{name: "silu_mul", build: BuildSiLUMul},
	}

	for _, tc := range presets {
		t.Run(tc.name, func(t *testing.T) {
			scalarK, err := Compile(tc.build(), CompileOptions{SM: 120, Vectorize128: false})
			if err != nil {
				t.Fatalf("scalar Compile(%s): %v", tc.name, err)
			}
			vecK, err := Compile(tc.build(), CompileOptions{SM: 120, Vectorize128: true})
			if err != nil {
				t.Fatalf("vec128 Compile(%s): %v", tc.name, err)
			}

			if scalarK.VectorWidth != 1 || scalarK.LoadWidthBits != 32 {
				t.Fatalf("scalar width=%d bits=%d want 1/32", scalarK.VectorWidth, scalarK.LoadWidthBits)
			}
			if vecK.VectorWidth != 4 || vecK.LoadWidthBits != 128 {
				t.Fatalf("vec128 width=%d bits=%d want 4/128", vecK.VectorWidth, vecK.LoadWidthBits)
			}

			var scLDG32, scSTG32, vecLDG128, vecSTG128, vecLDG32, vecSTG32 int
			for _, ins := range scalarK.Program {
				switch ins.Op {
				case OpSASSLDG32:
					scLDG32++
				case OpSASSSTG32:
					scSTG32++
				}
			}
			for _, ins := range vecK.Program {
				switch ins.Op {
				case OpSASSLDG128:
					vecLDG128++
				case OpSASSSTG128:
					vecSTG128++
				case OpSASSLDG32:
					vecLDG32++
				case OpSASSSTG32:
					vecSTG32++
				}
			}
			if scLDG32 == 0 || scSTG32 == 0 {
				t.Fatalf("scalar %s missing LDG32(%d) or STG32(%d)", tc.name, scLDG32, scSTG32)
			}
			if vecLDG128 != scLDG32 || vecSTG128 != scSTG32 {
				t.Fatalf("vec128 %s LDG128=%d STG128=%d want %d/%d", tc.name, vecLDG128, vecSTG128, scLDG32, scSTG32)
			}
			if vecLDG32 != 0 || vecSTG32 != 0 {
				t.Fatalf("vec128 %s left scalar memory ops LDG32=%d STG32=%d", tc.name, vecLDG32, vecSTG32)
			}
			if vecK.Program[len(vecK.Program)-1].Op != OpSASSEXIT {
				t.Fatalf("%s last opcode=%d want EXIT", tc.name, vecK.Program[len(vecK.Program)-1].Op)
			}

			proof, err := VerifyCubin(vecK.Cubin, tc.name)
			if err != nil {
				t.Fatalf("VerifyCubin(%s): %v", tc.name, err)
			}
			if !proof.Proven() {
				t.Fatalf("unproven cubin for %s: %+v", tc.name, proof)
			}
		})
	}
}

func TestNVDisasmRoundTripIfAvailable(t *testing.T) {
	bin, err := exec.LookPath("nvdisasm")
	if err != nil {
		t.Skip("nvdisasm not installed on host")
	}
	k, err := Compile(BuildSAXPY(), CompileOptions{SM: 120, Vectorize128: true})
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	path := filepath.Join(t.TempDir(), "saxpy.cubin")
	if err := os.WriteFile(path, k.Cubin, 0600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	out, err := exec.Command(bin, path).CombinedOutput()
	if err != nil {
		t.Fatalf("nvdisasm failed: %v\n%s", err, string(out))
	}
	if len(out) == 0 {
		t.Fatal("empty nvdisasm output")
	}
}
