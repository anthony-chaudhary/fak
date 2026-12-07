package cubinjit

import (
	"bytes"
	"crypto/sha256"
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"testing"
)

func TestEmitCubinEightSectionsRoundTrip(t *testing.T) {
	spec := KernelSpec{
		Name:     "saxpy_f32",
		SM:       120,
		RegCount: 24,
		Params: []ParamSpec{
			{Name: "a", Size: 4},
			{Name: "x", Size: 8},
			{Name: "y", Size: 8},
			{Name: "n", Size: 4},
		},
		Instructions: []InstructionWord{
			TemplateLDCU64.WithControl(NewControlWord(5, 0, NoBarrierSlot, 0)),
			TemplateFFMA.WithControl(NewControlWord(5, NoBarrierSlot, NoBarrierSlot, 0x01)),
			TemplateEXIT.WithControl(NewControlWord(1, NoBarrierSlot, NoBarrierSlot, 0)),
		},
	}

	cubin, digest, err := EmitCubinWithDigest(spec)
	if err != nil {
		t.Fatalf("EmitCubinWithDigest: %v", err)
	}

	f, err := elf.NewFile(bytes.NewReader(cubin))
	if err != nil {
		t.Fatalf("elf.NewFile: %v", err)
	}
	defer f.Close()

	if f.Class != elf.ELFCLASS64 || f.Data != elf.ELFDATA2LSB {
		t.Fatalf("unexpected ELF class/data: %v / %v", f.Class, f.Data)
	}
	if f.Type != elf.ET_EXEC || f.Machine != elf.EM_CUDA {
		t.Fatalf("unexpected ELF type/machine: %v / %v", f.Type, f.Machine)
	}
	if f.ABIVersion < ELFABIVerCUDA {
		t.Fatalf("EI_ABIVERSION = %d, want >= %d", f.ABIVersion, ELFABIVerCUDA)
	}

	ePhoff := binary.LittleEndian.Uint64(cubin[32:40])
	eShoff := binary.LittleEndian.Uint64(cubin[40:48])
	if eShoff == 0 || ePhoff == 0 || eShoff >= ePhoff {
		t.Fatalf("expected shdrs before phdrs: shoff=%d phoff=%d", eShoff, ePhoff)
	}

	eFlags := binary.LittleEndian.Uint32(cubin[48:52])
	if gotSM := DecodeSMFlags(f.ABIVersion, eFlags); gotSM != 120 {
		t.Fatalf("DecodeSMFlags = %d, want 120", gotSM)
	}

	wantSections := []struct {
		name  string
		sType elf.SectionType
	}{
		{"", elf.SHT_NULL},
		{".shstrtab", elf.SHT_STRTAB},
		{".strtab", elf.SHT_STRTAB},
		{".symtab", elf.SHT_SYMTAB},
		{".text.saxpy_f32", elf.SHT_PROGBITS},
		{".nv.constant0.saxpy_f32", elf.SHT_NOBITS},
		{".nv.info", SHTCUDAInfo},
		{".nv.info.saxpy_f32", SHTCUDAInfo},
	}

	if len(f.Sections) != len(wantSections) {
		t.Fatalf("section count = %d, want %d", len(f.Sections), len(wantSections))
	}
	for i, want := range wantSections {
		got := f.Sections[i]
		if got.Name != want.name || got.Type != want.sType {
			t.Fatalf("section[%d] = (%q, %v), want (%q, %v)", i, got.Name, got.Type, want.name, want.sType)
		}
	}

	syms, err := f.Symbols()
	if err != nil {
		t.Fatalf("Symbols: %v", err)
	}
	if len(syms) != 2 {
		t.Fatalf("symbol count = %d, want 2", len(syms))
	}
	if syms[0].Name != ".nv.constant0.saxpy_f32" || elf.ST_TYPE(syms[0].Info) != elf.STT_SECTION {
		t.Fatalf("sym[0] = %+v", syms[0])
	}
	if syms[1].Name != "saxpy_f32" ||
		elf.ST_BIND(syms[1].Info) != elf.STB_GLOBAL ||
		elf.ST_TYPE(syms[1].Info) != elf.STT_FUNC ||
		syms[1].Other != STOCUDAEntry ||
		syms[1].Size != 48 {
		t.Fatalf("sym[1] = %+v", syms[1])
	}

	textData, err := f.Section(".text.saxpy_f32").Data()
	if err != nil {
		t.Fatalf("read .text: %v", err)
	}
	wantSum := sha256.Sum256(textData)
	if digest != hex.EncodeToString(wantSum[:]) {
		t.Fatalf("digest mismatch: got %s, want %x", digest, wantSum)
	}

	proof, err := VerifyCubin(cubin, "saxpy_f32")
	if err != nil {
		t.Fatalf("VerifyCubin: %v", err)
	}
	if !proof.Proven() {
		t.Fatalf("expected proven CubinProof: %+v", proof)
	}
	if proof.SM != 120 || proof.ParamBase != ParamBaseBlackwell || proof.TextSHA256 != digest {
		t.Fatalf("unexpected proof: %+v", proof)
	}
	if (CubinProof{}).Proven() {
		t.Fatal("zero CubinProof must be unproven")
	}

	infoData, err := f.Section(".nv.info").Data()
	if err != nil {
		t.Fatalf("read .nv.info: %v", err)
	}
	infoRecs, err := ParseNVInfo(infoData)
	if err != nil {
		t.Fatalf("ParseNVInfo(.nv.info): %v", err)
	}
	if len(infoRecs) != 1 || infoRecs[0].Attr != EIATTRRegCount || infoRecs[0].Format != EIFMTSVal || len(infoRecs[0].Value) != 8 { //boundarylint:ignore CHANGE_DETECTOR_TEST EIATTR_REGCOUNT value is an 8-byte ELF record field
		t.Fatalf("unexpected .nv.info records: %+v", infoRecs)
	}
	if gotSym := binary.LittleEndian.Uint32(infoRecs[0].Value[0:4]); gotSym != 2 {
		t.Fatalf("EIATTR_REGCOUNT symIdx = %d, want 2", gotSym)
	}
	if gotRegs := binary.LittleEndian.Uint32(infoRecs[0].Value[4:8]); gotRegs != 24 {
		t.Fatalf("EIATTR_REGCOUNT regs = %d, want 24", gotRegs)
	}

	infoKData, err := f.Section(".nv.info.saxpy_f32").Data()
	if err != nil {
		t.Fatalf("read .nv.info.saxpy_f32: %v", err)
	}
	infoKRecs, err := ParseNVInfo(infoKData)
	if err != nil {
		t.Fatalf("ParseNVInfo(.nv.info.saxpy_f32): %v", err)
	}
	if len(infoKRecs) != 5 { //boundarylint:ignore CHANGE_DETECTOR_TEST saxpy .nv.info record count is fixed by the emitted cubin layout
		t.Fatalf("kernel .nv.info record count = %d, want 5", len(infoKRecs))
	}

	wantParams := []struct {
		ord  uint16
		off  uint16
		size uint32
	}{
		{3, 24, 4},
		{2, 16, 8},
		{1, 8, 8},
		{0, 0, 4},
	}
	for i, want := range wantParams {
		r := infoKRecs[i]
		if r.Attr != EIATTRKParamInfo || r.Format != EIFMTSVal || len(r.Value) != 12 { //boundarylint:ignore CHANGE_DETECTOR_TEST EIATTR_KPARAM_INFO value is a 12-byte ELF record field
			t.Fatalf("kparam[%d] unexpected record: %+v", i, r)
		}
		ord := binary.LittleEndian.Uint16(r.Value[4:6])
		off := binary.LittleEndian.Uint16(r.Value[6:8])
		sz := binary.LittleEndian.Uint32(r.Value[8:12]) >> 18
		if ord != want.ord || off != want.off || sz != want.size {
			t.Fatalf("kparam[%d] = (ord=%d off=%d sz=%d), want (%d,%d,%d)", i, ord, off, sz, want.ord, want.off, want.size)
		}
	}

	cbank := infoKRecs[4]
	if cbank.Attr != EIATTRParamCBank || cbank.Format != EIFMTSVal || len(cbank.Value) != 8 { //boundarylint:ignore CHANGE_DETECTOR_TEST EIATTR_PARAM_CBANK value is an 8-byte ELF record field
		t.Fatalf("unexpected EIATTR_PARAM_CBANK: %+v", cbank)
	}
	if gotConstSym := binary.LittleEndian.Uint32(cbank.Value[0:4]); gotConstSym != 1 {
		t.Fatalf("cbank constSymIdx = %d, want 1", gotConstSym)
	}
	if gotBase := binary.LittleEndian.Uint16(cbank.Value[4:6]); gotBase != 0x380 {
		t.Fatalf("cbank paramBase = 0x%x, want 0x380", gotBase)
	}
	if gotTotal := binary.LittleEndian.Uint16(cbank.Value[6:8]); gotTotal != 28 {
		t.Fatalf("cbank paramTotal = %d, want 28", gotTotal)
	}

	constSec := f.Section(".nv.constant0.saxpy_f32")
	if constSec.Size != 0x380+28 {
		t.Fatalf(".nv.constant0 size = 0x%x, want 0x%x", constSec.Size, 0x380+28)
	}
}

func TestParamBaseBlackwellVsLegacyAndSharedMem(t *testing.T) {
	cases := []struct {
		name       string
		sm         int
		wantBase   uint16
		wantCBuf0  int
		sharedSize uint32
		wantShared uint64
	}{
		{"ada_sm89", 89, 0x160, 12, 0, 0},
		{"hopper_sm90", 90, 0x160, 12, 0, 0},
		{"blackwell_sm100", 100, 0x380, 224, 0, 0},
		{"blackwell_sm120_smem", 120, 0x380, 224, 512, 0x600},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := ParamBaseForSM(tc.sm); got != tc.wantBase {
				t.Fatalf("ParamBaseForSM(%d) = 0x%x, want 0x%x", tc.sm, got, tc.wantBase)
			}
			if got := MinCBuf0EntriesForSM(tc.sm); got != tc.wantCBuf0 {
				t.Fatalf("MinCBuf0EntriesForSM(%d) = %d, want %d", tc.sm, got, tc.wantCBuf0)
			}

			spec := KernelSpec{
				Name:        "k_" + tc.name,
				SM:          tc.sm,
				RegCount:    16,
				SharedBytes: tc.sharedSize,
				Params:      []ParamSpec{{Name: "ptr", Size: 8}},
				Instructions: []InstructionWord{
					TemplateEXIT.WithControl(NewControlWord(1, NoBarrierSlot, NoBarrierSlot, 0)),
				},
			}
			cubin, err := EmitCubin(spec)
			if err != nil {
				t.Fatalf("EmitCubin: %v", err)
			}
			f, err := elf.NewFile(bytes.NewReader(cubin))
			if err != nil {
				t.Fatalf("elf.NewFile: %v", err)
			}
			defer f.Close()

			constSec := f.Section(".nv.constant0." + spec.Name)
			if constSec == nil || constSec.Size != uint64(tc.wantBase)+8 {
				t.Fatalf(".nv.constant0 = %+v, want size 0x%x", constSec, uint64(tc.wantBase)+8)
			}

			proof, err := VerifyCubin(cubin, spec.Name)
			if err != nil {
				t.Fatalf("VerifyCubin: %v", err)
			}
			if proof.ParamBase != tc.wantBase || proof.SM != tc.sm {
				t.Fatalf("proof = %+v, want SM=%d ParamBase=0x%x", proof, tc.sm, tc.wantBase)
			}

			shSec := f.Section(".nv.shared." + spec.Name)
			if tc.wantShared == 0 {
				if shSec != nil {
					t.Fatalf("unexpected .nv.shared section for SharedBytes=0")
				}
				if len(f.Sections) != 8 { //boundarylint:ignore CHANGE_DETECTOR_TEST the emitted cubin layout has 8 fixed ELF sections
					t.Fatalf("section count = %d, want 8", len(f.Sections))
				}
			} else {
				if shSec == nil || shSec.Size != tc.wantShared {
					t.Fatalf(".nv.shared = %+v, want size 0x%x", shSec, tc.wantShared)
				}
			}
		})
	}
}

func TestControlWordPackingAndBranchPatching(t *testing.T) {
	t.Run("round_trip_fields", func(t *testing.T) {
		ctrl := ControlWord{
			Delay:    9,
			B109:     true,
			OutSlot:  4,
			InSlot:   5,
			WaitMask: 0x2b,
			Reuse:    0x03,
		}
		baseLo := uint64(0x0123456789abcdef)
		baseHi := uint64(0x000001a55a5a5a5a)
		w := PackInstruction(baseLo, baseHi, ctrl)
		if w.Lo != baseLo {
			t.Fatalf("Lo modified: got 0x%x, want 0x%x", w.Lo, baseLo)
		}
		if (w.Hi & ctrlPayloadMaskHi) != (baseHi & ctrlPayloadMaskHi) {
			t.Fatalf("Hi payload modified: got 0x%x, want 0x%x", w.Hi&ctrlPayloadMaskHi, baseHi&ctrlPayloadMaskHi)
		}
		got := w.Control()
		if got != ctrl {
			t.Fatalf("UnpackControlWord = %+v, want %+v", got, ctrl)
		}
	})

	t.Run("b109_threshold", func(t *testing.T) {
		c11 := NewControlWord(11, NoBarrierSlot, NoBarrierSlot, 0)
		c12 := NewControlWord(12, NoBarrierSlot, NoBarrierSlot, 0)
		if !c11.B109 {
			t.Fatal("delay=11 expected B109=true")
		}
		if c12.B109 {
			t.Fatal("delay=12 expected B109=false")
		}
	})

	t.Run("branch_patch_bssy_and_bra", func(t *testing.T) {
		insns := []InstructionWord{
			TemplateBSSY,
			TemplateBRA,
			TemplateFADD,
			TemplateBSYNC,
			TemplateEXIT,
		}
		if err := PatchBranchTarget(insns, 0, 3, true); err != nil {
			t.Fatalf("PatchBranchTarget BSSY: %v", err)
		}
		if err := PatchBranchTarget(insns, 1, 3, false); err != nil {
			t.Fatalf("PatchBranchTarget BRA: %v", err)
		}
		gotBSSYOff := uint32(insns[0].Lo >> 32)
		if gotBSSYOff != 32 {
			t.Fatalf("BSSY delta bytes = %d, want 32", gotBSSYOff)
		}
		gotBRALo := (insns[1].Lo >> 16) & 0xff
		if gotBRALo != 4 {
			t.Fatalf("BRA low byte = %d, want 4", gotBRALo)
		}
	})
}

func TestDeterministicByteExactEmission(t *testing.T) {
	spec := KernelSpec{
		Name:     "silu_mul",
		SM:       100,
		RegCount: 32,
		Params: []ParamSpec{
			{Name: "out", Size: 8},
			{Name: "gate", Size: 8},
			{Name: "up", Size: 8},
			{Name: "count", Size: 4},
		},
		Instructions: []InstructionWord{
			TemplateLDCU64.WithControl(NewControlWord(5, 0, NoBarrierSlot, 0)),
			TemplateLDG.WithControl(NewControlWord(2, 4, 5, 0x01)),
			TemplateFMUL.WithControl(NewControlWord(5, NoBarrierSlot, NoBarrierSlot, 0x10)),
			TemplateSTG.WithControl(NewControlWord(1, NoBarrierSlot, 5, 0)),
			TemplateEXIT.WithControl(NewControlWord(1, NoBarrierSlot, NoBarrierSlot, 0x20)),
		},
	}

	b1, d1, err := EmitCubinWithDigest(spec)
	if err != nil {
		t.Fatalf("first emit: %v", err)
	}
	b2, d2, err := EmitCubinWithDigest(spec)
	if err != nil {
		t.Fatalf("second emit: %v", err)
	}
	if !bytes.Equal(b1, b2) {
		t.Fatal("cubin emission is not byte-exact deterministic")
	}
	if d1 != d2 {
		t.Fatalf("digests differ: %s vs %s", d1, d2)
	}
	gotTextDigest, err := TextSHA256(b1, "silu_mul")
	if err != nil {
		t.Fatalf("TextSHA256: %v", err)
	}
	if gotTextDigest != d1 {
		t.Fatalf("TextSHA256 = %s, want %s", gotTextDigest, d1)
	}
}

func TestEmitCubinValidationErrors(t *testing.T) {
	cases := []struct {
		name string
		spec KernelSpec
	}{
		{"empty_name", KernelSpec{SM: 120, RegCount: 16, Instructions: []InstructionWord{TemplateEXIT}}},
		{"zero_sm", KernelSpec{Name: "k", SM: 0, RegCount: 16, Instructions: []InstructionWord{TemplateEXIT}}},
		{"zero_regs", KernelSpec{Name: "k", SM: 120, RegCount: 0, Instructions: []InstructionWord{TemplateEXIT}}},
		{"empty_body", KernelSpec{Name: "k", SM: 120, RegCount: 16}},
		{"unaligned_text", KernelSpec{Name: "k", SM: 120, RegCount: 16, Text: make([]byte, 12)}},
		{"both_text_and_insns", KernelSpec{Name: "k", SM: 120, RegCount: 16, Text: make([]byte, 16), Instructions: []InstructionWord{TemplateEXIT}}},
		{"zero_size_param", KernelSpec{Name: "k", SM: 120, RegCount: 16, Params: []ParamSpec{{Name: "bad", Size: 0}}, Instructions: []InstructionWord{TemplateEXIT}}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := EmitCubin(tc.spec); !errors.Is(err, ErrInvalidSpec) {
				t.Fatalf("EmitCubin(%s) err = %v, want ErrInvalidSpec", tc.name, err)
			}
		})
	}
}
