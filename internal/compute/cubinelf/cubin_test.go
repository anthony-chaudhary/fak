package cubinelf

import (
	"bytes"
	"crypto/sha256"
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"testing"
)

type synthSection struct {
	name      string
	secType   elf.SectionType
	flags     elf.SectionFlag
	link      uint32
	info      uint32
	addralign uint64
	data      []byte
}

type synthCubinSpec struct {
	abiVersion uint8
	eVersion   uint32
	eFlags     uint32
	machine    elf.Machine
	sections   []synthSection
}

func buildSynthCubin(spec synthCubinSpec) []byte {
	if spec.machine == 0 {
		spec.machine = EM_CUDA
	}
	if spec.eVersion == 0 {
		spec.eVersion = uint32(elf.EV_CURRENT)
	}

	var shstr bytes.Buffer
	shstr.WriteByte(0)
	nameOffs := make([]uint32, len(spec.sections))
	for i, s := range spec.sections {
		nameOffs[i] = uint32(shstr.Len())
		shstr.WriteString(s.name)
		shstr.WriteByte(0)
	}
	shstrNameOff := uint32(shstr.Len())
	shstr.WriteString(".shstrtab")
	shstr.WriteByte(0)

	shnum := uint16(1 + len(spec.sections) + 1)
	shstrndx := shnum - 1

	var body bytes.Buffer
	body.Write(make([]byte, ELF64HeaderSize))

	offsets := make([]uint64, len(spec.sections))
	for i, s := range spec.sections {
		for body.Len()%8 != 0 {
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

	writeShdr := func(name uint32, typ elf.SectionType, flags elf.SectionFlag, off, size uint64, link, info uint32, align uint64) {
		var sh [ELF64ShdrSize]byte
		binary.LittleEndian.PutUint32(sh[0:4], name)
		binary.LittleEndian.PutUint32(sh[4:8], uint32(typ))
		binary.LittleEndian.PutUint64(sh[8:16], uint64(flags))
		binary.LittleEndian.PutUint64(sh[24:32], off)
		binary.LittleEndian.PutUint64(sh[32:40], size)
		binary.LittleEndian.PutUint32(sh[40:44], link)
		binary.LittleEndian.PutUint32(sh[44:48], info)
		binary.LittleEndian.PutUint64(sh[48:56], align)
		body.Write(sh[:])
	}

	writeShdr(0, elf.SHT_NULL, 0, 0, 0, 0, 0, 0)
	for i, s := range spec.sections {
		align := s.addralign
		if align == 0 {
			align = 8
		}
		writeShdr(nameOffs[i], s.secType, s.flags, offsets[i], uint64(len(s.data)), s.link, s.info, align)
	}
	writeShdr(shstrNameOff, elf.SHT_STRTAB, 0, shstrOff, uint64(shstr.Len()), 0, 0, 1)

	out := body.Bytes()
	copy(out[0:4], []byte{0x7f, 'E', 'L', 'F'})
	out[4] = byte(elf.ELFCLASS64)
	out[5] = byte(elf.ELFDATA2LSB)
	out[6] = byte(spec.eVersion)
	out[7] = byte(ELFOSABI_CUDA)
	out[8] = spec.abiVersion
	binary.LittleEndian.PutUint16(out[16:18], uint16(elf.ET_EXEC))
	binary.LittleEndian.PutUint16(out[18:20], uint16(spec.machine))
	binary.LittleEndian.PutUint32(out[20:24], spec.eVersion)
	binary.LittleEndian.PutUint64(out[40:48], shoff)
	binary.LittleEndian.PutUint32(out[48:52], spec.eFlags)
	binary.LittleEndian.PutUint16(out[52:54], ELF64HeaderSize)
	binary.LittleEndian.PutUint16(out[58:60], ELF64ShdrSize)
	binary.LittleEndian.PutUint16(out[60:62], shnum)
	binary.LittleEndian.PutUint16(out[62:64], shstrndx)
	return out
}

func TestOpenCubinNonMutatingAndSMDecoding(t *testing.T) {
	t.Run("CUDA13_ABIVersion8_SM100_NonMutatingVersionSpoof", func(t *testing.T) {
		text := []byte{0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x10}
		raw := buildSynthCubin(synthCubinSpec{
			abiVersion: ABIVersionCUDA13,
			eVersion:   129,
			eFlags:     0x06006402,
			sections: []synthSection{
				{name: ".text.saxpy", secType: elf.SHT_PROGBITS, flags: elf.SHF_ALLOC | elf.SHF_EXECINSTR, data: text},
			},
		})
		origCopy := append([]byte(nil), raw...)

		c, err := OpenCubin(bytes.NewReader(raw), int64(len(raw)))
		if err != nil {
			t.Fatalf("OpenCubin failed: %v", err)
		}
		defer c.Close()

		if !bytes.Equal(raw, origCopy) {
			t.Fatalf("OpenCubin mutated input buffer")
		}
		if c.RawVersion != 129 {
			t.Fatalf("RawVersion = %d, want 129", c.RawVersion)
		}
		if c.ABIVersion != ABIVersionCUDA13 {
			t.Fatalf("ABIVersion = %d, want %d", c.ABIVersion, ABIVersionCUDA13)
		}
		if c.SMArch != 100 {
			t.Fatalf("SMArch = %d, want 100", c.SMArch)
		}
	})

	t.Run("CUDA13_ABIVersion8_SM120", func(t *testing.T) {
		flags := EncodeSMArchFlags(ABIVersionCUDA13, 120, 120, true)
		raw := buildSynthCubin(synthCubinSpec{
			abiVersion: ABIVersionCUDA13,
			eFlags:     flags,
			sections: []synthSection{
				{name: ".text.k", secType: elf.SHT_PROGBITS, data: make([]byte, 16)},
			},
		})
		c, err := OpenCubin(bytes.NewReader(raw), int64(len(raw)))
		if err != nil {
			t.Fatalf("OpenCubin failed: %v", err)
		}
		defer c.Close()

		if c.SMArch != 120 || c.VirtualSM != 120 || !c.Address64 {
			t.Fatalf("got SM=%d VirtualSM=%d Address64=%v, want 120/120/true", c.SMArch, c.VirtualSM, c.Address64)
		}
	})

	t.Run("Legacy_ABIVersion7_SM89", func(t *testing.T) {
		flags := EncodeSMArchFlags(7, 89, 89, true)
		raw := buildSynthCubin(synthCubinSpec{
			abiVersion: 7,
			eFlags:     flags,
			sections: []synthSection{
				{name: ".text.k", secType: elf.SHT_PROGBITS, data: make([]byte, 16)},
			},
		})
		c, err := OpenCubin(bytes.NewReader(raw), int64(len(raw)))
		if err != nil {
			t.Fatalf("OpenCubin failed: %v", err)
		}
		defer c.Close()

		if c.SMArch != 89 || c.VirtualSM != 89 || !c.Address64 {
			t.Fatalf("got SM=%d VirtualSM=%d Address64=%v, want 89/89/true", c.SMArch, c.VirtualSM, c.Address64)
		}
	})
}

func TestOpenCubinBoundedPreflightRejections(t *testing.T) {
	valid := buildSynthCubin(synthCubinSpec{
		abiVersion: ABIVersionCUDA13,
		eFlags:     EncodeSMArchFlags(ABIVersionCUDA13, 120, 120, true),
		sections: []synthSection{
			{name: ".text.k", secType: elf.SHT_PROGBITS, data: make([]byte, 16)},
		},
	})

	t.Run("NilReader", func(t *testing.T) {
		if _, err := OpenCubin(nil, 64); !errors.Is(err, ErrCubinNilReader) {
			t.Fatalf("err = %v, want ErrCubinNilReader", err)
		}
	})

	t.Run("Empty", func(t *testing.T) {
		if _, err := OpenCubin(bytes.NewReader(nil), 0); !errors.Is(err, ErrCubinEmpty) {
			t.Fatalf("err = %v, want ErrCubinEmpty", err)
		}
	})

	t.Run("Truncated", func(t *testing.T) {
		if _, err := OpenCubin(bytes.NewReader(valid[:32]), 32); !errors.Is(err, ErrCubinTruncated) {
			t.Fatalf("err = %v, want ErrCubinTruncated", err)
		}
	})

	t.Run("Oversized", func(t *testing.T) {
		if _, err := OpenCubin(bytes.NewReader(valid), MaxCubinSize+1); !errors.Is(err, ErrCubinOversized) {
			t.Fatalf("err = %v, want ErrCubinOversized", err)
		}
	})

	t.Run("NonELFMagic", func(t *testing.T) {
		bad := append([]byte(nil), valid...)
		bad[0] = 'X'
		if _, err := OpenCubin(bytes.NewReader(bad), int64(len(bad))); !errors.Is(err, ErrCubinNotELF) {
			t.Fatalf("err = %v, want ErrCubinNotELF", err)
		}
	})

	t.Run("WrongMachine", func(t *testing.T) {
		bad := buildSynthCubin(synthCubinSpec{
			machine: elf.EM_X86_64,
		})
		if _, err := OpenCubin(bytes.NewReader(bad), int64(len(bad))); !errors.Is(err, ErrCubinNotCUDA) {
			t.Fatalf("err = %v, want ErrCubinNotCUDA", err)
		}
	})

	t.Run("CorruptShoffOutOfBounds", func(t *testing.T) {
		bad := append([]byte(nil), valid...)
		binary.LittleEndian.PutUint64(bad[40:48], uint64(len(bad)+64))
		if _, err := OpenCubin(bytes.NewReader(bad), int64(len(bad))); !errors.Is(err, ErrCubinCorruptHeader) {
			t.Fatalf("err = %v, want ErrCubinCorruptHeader", err)
		}
	})

	t.Run("CorruptSectionCount", func(t *testing.T) {
		bad := append([]byte(nil), valid...)
		binary.LittleEndian.PutUint16(bad[60:62], MaxSectionCount+1)
		if _, err := OpenCubin(bytes.NewReader(bad), int64(len(bad))); !errors.Is(err, ErrCubinCorruptHeader) {
			t.Fatalf("err = %v, want ErrCubinCorruptHeader", err)
		}
	})

	t.Run("CorruptSectionPayloadOutOfBounds", func(t *testing.T) {
		bad := append([]byte(nil), valid...)
		shoff := binary.LittleEndian.Uint64(bad[40:48])
		sec1 := shoff + ELF64ShdrSize
		binary.LittleEndian.PutUint64(bad[sec1+32:sec1+40], uint64(len(bad)*2))
		if _, err := OpenCubin(bytes.NewReader(bad), int64(len(bad))); !errors.Is(err, ErrCubinCorruptSection) {
			t.Fatalf("err = %v, want ErrCubinCorruptSection", err)
		}
	})
}

func TestNVInfoCodecAndParamBase(t *testing.T) {
	t.Run("AttrCountAtLeast60", func(t *testing.T) {
		if n := KnownNVInfoAttrCount(); n < 60 {
			t.Fatalf("KnownNVInfoAttrCount() = %d, want >= 60", n)
		}
		if EIATTR_KPARAM_INFO.String() != "EIATTR_KPARAM_INFO" {
			t.Fatalf("got %q", EIATTR_KPARAM_INFO.String())
		}
		if EIATTR_PARAM_CBANK.String() != "EIATTR_PARAM_CBANK" {
			t.Fatalf("got %q", EIATTR_PARAM_CBANK.String())
		}
		if EIATTR_REGCOUNT.String() != "EIATTR_REGCOUNT" {
			t.Fatalf("got %q", EIATTR_REGCOUNT.String())
		}
	})

	t.Run("ParamBaseForSM", func(t *testing.T) {
		for _, sm := range []uint32{70, 80, 86, 89, 90} {
			if got := ParamBaseForSM(sm); got != ParamBasePreBlackwell {
				t.Fatalf("ParamBaseForSM(%d) = 0x%x, want 0x%x", sm, got, ParamBasePreBlackwell)
			}
			if IsBlackwellSM(sm) {
				t.Fatalf("IsBlackwellSM(%d) = true, want false", sm)
			}
		}
		for _, sm := range []uint32{100, 103, 120} {
			if got := ParamBaseForSM(sm); got != ParamBaseBlackwell {
				t.Fatalf("ParamBaseForSM(%d) = 0x%x, want 0x%x", sm, got, ParamBaseBlackwell)
			}
			if !IsBlackwellSM(sm) {
				t.Fatalf("IsBlackwellSM(%d) = false, want true", sm)
			}
		}
	})

	t.Run("RoundTripAllFormatsAndTypedRecords", func(t *testing.T) {
		wantKParam := KParamInfo{
			Index:    0,
			Ordinal:  1,
			Offset:   8,
			LogAlign: 3,
			Space:    0,
			CBank:    0x1f,
			IsCBank:  true,
			Size:     8,
		}
		wantCBank := ParamCBank{
			SymbolIndex: 2,
			Offset:      ParamBaseForSM(120),
			Size:        24,
		}
		wantReg := RegCount{
			SymbolIndex: 1,
			RegCount:    32,
		}

		entries := []NVInfoEntry{
			{Format: EIFMT_NVAL, Attr: EIATTR_CTAIDZ_USED},
			{Format: EIFMT_BVAL, Attr: EIATTR_NUM_BARRIERS, Byte: 4},
			{Format: EIFMT_HVAL, Attr: EIATTR_CBANK_PARAM_SIZE, Half: 24},
			EncodeParamCBank(wantCBank),
			EncodeKParamInfo(wantKParam),
			EncodeRegCount(wantReg),
			{Format: EIFMT_SVAL, Attr: EIATTR_STATISTICS, Value: []byte{0xaa, 0xbb, 0xcc}},
		}

		encoded, err := EncodeNVInfo(entries)
		if err != nil {
			t.Fatalf("EncodeNVInfo failed: %v", err)
		}

		rawCubin := buildSynthCubin(synthCubinSpec{
			abiVersion: ABIVersionCUDA13,
			eFlags:     EncodeSMArchFlags(ABIVersionCUDA13, 120, 120, true),
			sections: []synthSection{
				{name: ".text.fused", secType: elf.SHT_PROGBITS, data: make([]byte, 32)},
				{name: ".nv.info.fused", secType: SHT_CUDA_INFO, data: encoded},
			},
		})

		c, err := OpenCubin(bytes.NewReader(rawCubin), int64(len(rawCubin)))
		if err != nil {
			t.Fatalf("OpenCubin failed: %v", err)
		}
		defer c.Close()

		sec := c.File.Section(".nv.info.fused")
		if sec == nil {
			t.Fatalf("missing .nv.info.fused section")
		}
		secBytes, err := c.SectionBytes(sec)
		if err != nil {
			t.Fatalf("SectionBytes failed: %v", err)
		}

		decoded, err := ParseNVInfo(secBytes)
		if err != nil {
			t.Fatalf("ParseNVInfo failed: %v", err)
		}
		if len(decoded) != len(entries) {
			t.Fatalf("len(decoded) = %d, want %d", len(decoded), len(entries))
		}
		if decoded[0].Format != EIFMT_NVAL || decoded[0].Attr != EIATTR_CTAIDZ_USED {
			t.Fatalf("entry[0] = %+v", decoded[0])
		}
		if decoded[1].Format != EIFMT_BVAL || decoded[1].Byte != 4 {
			t.Fatalf("entry[1] = %+v", decoded[1])
		}
		if decoded[2].Format != EIFMT_HVAL || decoded[2].Half != 24 {
			t.Fatalf("entry[2] = %+v", decoded[2])
		}

		gotCBank, err := DecodeParamCBank(decoded[3])
		if err != nil || gotCBank != wantCBank {
			t.Fatalf("DecodeParamCBank = %+v, %v; want %+v", gotCBank, err, wantCBank)
		}
		gotKParam, err := DecodeKParamInfo(decoded[4])
		if err != nil || gotKParam != wantKParam {
			t.Fatalf("DecodeKParamInfo = %+v, %v; want %+v", gotKParam, err, wantKParam)
		}
		gotReg, err := DecodeRegCount(decoded[5])
		if err != nil || gotReg != wantReg {
			t.Fatalf("DecodeRegCount = %+v, %v; want %+v", gotReg, err, wantReg)
		}
		if !bytes.Equal(decoded[6].Value, []byte{0xaa, 0xbb, 0xcc}) {
			t.Fatalf("unaligned SVAL = %x", decoded[6].Value)
		}
	})

	t.Run("ErrorCases", func(t *testing.T) {
		if _, err := ParseNVInfo([]byte{0x01, 0x04}); !errors.Is(err, ErrNVInfoTruncated) {
			t.Fatalf("err = %v, want ErrNVInfoTruncated", err)
		}
		if _, err := ParseNVInfo([]byte{0xff, 0x04, 0x00, 0x00}); !errors.Is(err, ErrNVInfoUnknownFormat) {
			t.Fatalf("err = %v, want ErrNVInfoUnknownFormat", err)
		}
		if _, err := ParseNVInfo([]byte{byte(EIFMT_SVAL), byte(EIATTR_REGCOUNT), 0x10, 0x00, 0x01, 0x02}); !errors.Is(err, ErrNVInfoTruncated) {
			t.Fatalf("err = %v, want ErrNVInfoTruncated", err)
		}
		if _, err := DecodeRegCount(NVInfoEntry{Format: EIFMT_HVAL, Attr: EIATTR_REGCOUNT}); !errors.Is(err, ErrNVInfoInvalidEntry) {
			t.Fatalf("err = %v, want ErrNVInfoInvalidEntry", err)
		}
	})
}

func TestStripCapmercGuardAndSHTNullPreservation(t *testing.T) {
	textBytes := []byte{
		0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
		0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x00,
	}
	nvInfoBytes, err := EncodeNVInfo([]NVInfoEntry{
		EncodeRegCount(RegCount{SymbolIndex: 1, RegCount: 40}),
	})
	if err != nil {
		t.Fatalf("EncodeNVInfo failed: %v", err)
	}
	capmercBytes := bytes.Repeat([]byte{0xde, 0xad, 0xbe, 0xef}, 16)

	cubinWithCapmerc := buildSynthCubin(synthCubinSpec{
		abiVersion: ABIVersionCUDA13,
		eFlags:     EncodeSMArchFlags(ABIVersionCUDA13, 120, 120, true),
		sections: []synthSection{
			{name: ".nv.info", secType: SHT_CUDA_INFO, data: nvInfoBytes},
			{name: ".nv.capmerc.saxpy", secType: elf.SHT_PROGBITS, data: capmercBytes},
			{name: ".text.saxpy", secType: elf.SHT_PROGBITS, flags: elf.SHF_ALLOC | elf.SHF_EXECINSTR, data: textBytes},
		},
	})

	t.Run("RefuseBelowMinDriver13050", func(t *testing.T) {
		for _, drv := range []int{0, 12090, 13040, MinDriverCapmercCompatBug - 1} {
			if _, _, err := StripCapmercForDriver(cubinWithCapmerc, drv); !errors.Is(err, ErrCapmercDriverUnsupported) {
				t.Fatalf("driver=%d: err = %v, want ErrCapmercDriverUnsupported", drv, err)
			}
		}
	})

	t.Run("AllowAtOrAbove13050WithSHTNullPreservation", func(t *testing.T) {
		origCopy := append([]byte(nil), cubinWithCapmerc...)
		beforeProof, err := ValidateCubinBytes(cubinWithCapmerc, "saxpy", 120)
		if err != nil {
			t.Fatalf("before ValidateCubinBytes failed: %v", err)
		}

		stripped, res, err := StripCapmercForDriver(cubinWithCapmerc, MinDriverCapmercCompatBug)
		if err != nil {
			t.Fatalf("StripCapmercForDriver failed: %v", err)
		}
		if !bytes.Equal(cubinWithCapmerc, origCopy) {
			t.Fatalf("StripCapmercForDriver mutated caller slice")
		}
		if len(res.StrippedSections) != 1 || res.StrippedSections[0] != ".nv.capmerc.saxpy" {
			t.Fatalf("StrippedSections = %v", res.StrippedSections)
		}
		if res.StrippedBytes != uint64(len(capmercBytes)) {
			t.Fatalf("StrippedBytes = %d, want %d", res.StrippedBytes, len(capmercBytes))
		}
		if bytes.Contains(stripped, []byte{0xde, 0xad, 0xbe, 0xef}) {
			t.Fatalf("capmerc payload bytes were not zeroed")
		}

		cBefore, err := OpenCubin(bytes.NewReader(cubinWithCapmerc), int64(len(cubinWithCapmerc)))
		if err != nil {
			t.Fatalf("OpenCubin(before) failed: %v", err)
		}
		defer cBefore.Close()

		cAfter, err := OpenCubin(bytes.NewReader(stripped), int64(len(stripped)))
		if err != nil {
			t.Fatalf("OpenCubin(after) failed: %v", err)
		}
		defer cAfter.Close()

		if cAfter.HasCapmerc() {
			t.Fatalf("HasCapmerc() = true after strip")
		}
		if len(cAfter.File.Sections) != len(cBefore.File.Sections) {
			t.Fatalf("section count changed: before=%d after=%d", len(cBefore.File.Sections), len(cAfter.File.Sections))
		}
		if cAfter.File.Sections[2].Type != elf.SHT_NULL || cAfter.File.Sections[2].Size != 0 || cAfter.File.Sections[2].Offset != 0 {
			t.Fatalf("section[2] not neutralized as SHT_NULL: %+v", cAfter.File.Sections[2].SectionHeader)
		}
		if cAfter.File.Sections[3].Name != ".text.saxpy" {
			t.Fatalf("section[3] index shifted: got %q, want .text.saxpy", cAfter.File.Sections[3].Name)
		}
		if cAfter.File.Sections[1].Name != ".nv.info" {
			t.Fatalf("section[1] index shifted: got %q, want .nv.info", cAfter.File.Sections[1].Name)
		}

		afterProof, err := ValidateCubinBytes(stripped, "saxpy", 120)
		if err != nil {
			t.Fatalf("after ValidateCubinBytes failed: %v", err)
		}
		if afterProof.TextSHA256 != beforeProof.TextSHA256 {
			t.Fatalf("TextSHA256 drifted after strip: before=%s after=%s", beforeProof.TextSHA256, afterProof.TextSHA256)
		}
	})

	t.Run("NoCapmercAllowedOnOlderDriver", func(t *testing.T) {
		noCap := buildSynthCubin(synthCubinSpec{
			abiVersion: ABIVersionCUDA13,
			eFlags:     EncodeSMArchFlags(ABIVersionCUDA13, 120, 120, true),
			sections: []synthSection{
				{name: ".text.saxpy", secType: elf.SHT_PROGBITS, data: textBytes},
			},
		})
		out, res, err := StripCapmercForDriver(noCap, 12080)
		if err != nil {
			t.Fatalf("StripCapmercForDriver failed: %v", err)
		}
		if len(res.StrippedSections) != 0 || !bytes.Equal(out, noCap) {
			t.Fatalf("unexpected strip on capmerc-free cubin: %+v", res)
		}
	})
}

func TestCubinLaunchProof(t *testing.T) {
	textBytes := []byte{
		0x01, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70,
		0x80, 0x90, 0xa0, 0xb0, 0xc0, 0xd0, 0xe0, 0xf0,
	}
	wantSum := sha256.Sum256(textBytes)
	wantHex := hex.EncodeToString(wantSum[:])

	raw := buildSynthCubin(synthCubinSpec{
		abiVersion: ABIVersionCUDA13,
		eVersion:   126,
		eFlags:     EncodeSMArchFlags(ABIVersionCUDA13, 120, 120, true),
		sections: []synthSection{
			{name: ".text.silu_mul", secType: elf.SHT_PROGBITS, flags: elf.SHF_ALLOC | elf.SHF_EXECINSTR, data: textBytes},
		},
	})

	t.Run("ZeroValueUnproven", func(t *testing.T) {
		var zero CubinLaunchProof
		if zero.Proven() {
			t.Fatalf("zero CubinLaunchProof reported Proven()=true")
		}
		if zero.String() != "unproven cubin launch path" {
			t.Fatalf("zero.String() = %q", zero.String())
		}
	})

	t.Run("LiteralCannotForgeProof", func(t *testing.T) {
		forged := CubinLaunchProof{
			LaunchPath:  LaunchPathCubin,
			SMArch:      120,
			ABIVersion:  ABIVersionCUDA13,
			KernelName:  "silu_mul",
			TextSection: ".text.silu_mul",
			TextSHA256:  wantHex,
			TextBytes:   len(textBytes),
			CubinBytes:  int64(len(raw)),
		}
		if forged.Proven() {
			t.Fatalf("forged literal reported Proven()=true")
		}
	})

	t.Run("ValidCubinProducesExactTextSHA256", func(t *testing.T) {
		proof, err := ValidateCubinBytes(raw, "silu_mul", 120)
		if err != nil {
			t.Fatalf("ValidateCubinBytes failed: %v", err)
		}
		if !proof.Proven() {
			t.Fatalf("proof.Proven() = false")
		}
		if proof.TextSHA256 != wantHex {
			t.Fatalf("TextSHA256 = %s, want %s", proof.TextSHA256, wantHex)
		}
		if proof.SMArch != 120 || proof.KernelName != "silu_mul" || proof.TextBytes != len(textBytes) {
			t.Fatalf("unexpected proof: %+v", proof)
		}
	})

	t.Run("TextMutationChangesDigest", func(t *testing.T) {
		mutated := append([]byte(nil), raw...)
		idx := bytes.Index(mutated, textBytes)
		if idx < 0 {
			t.Fatalf("textBytes not found in synthetic cubin")
		}
		mutated[idx] ^= 0xff

		proof, err := ValidateCubinBytes(mutated, "silu_mul", 120)
		if err != nil {
			t.Fatalf("ValidateCubinBytes failed: %v", err)
		}
		if proof.TextSHA256 == wantHex {
			t.Fatalf("TextSHA256 did not change after .text mutation")
		}
	})

	t.Run("WrongSMRefusedWithZeroProof", func(t *testing.T) {
		proof, err := ValidateCubinBytes(raw, "silu_mul", 100)
		if !errors.Is(err, ErrCubinWrongSM) {
			t.Fatalf("err = %v, want ErrCubinWrongSM", err)
		}
		if proof.Proven() {
			t.Fatalf("proof.Proven() = true on error")
		}
	})

	t.Run("MissingKernelRefused", func(t *testing.T) {
		proof, err := ValidateCubinBytes(raw, "nonexistent", 120)
		if !errors.Is(err, ErrCubinNoTextSection) {
			t.Fatalf("err = %v, want ErrCubinNoTextSection", err)
		}
		if proof.Proven() {
			t.Fatalf("proof.Proven() = true on error")
		}
	})

	t.Run("EmptyTextRefused", func(t *testing.T) {
		emptyTextCubin := buildSynthCubin(synthCubinSpec{
			abiVersion: ABIVersionCUDA13,
			eFlags:     EncodeSMArchFlags(ABIVersionCUDA13, 120, 120, true),
			sections: []synthSection{
				{name: ".text.empty", secType: elf.SHT_PROGBITS, data: nil},
			},
		})
		proof, err := ValidateCubinBytes(emptyTextCubin, "empty", 120)
		if !errors.Is(err, ErrCubinEmptyText) {
			t.Fatalf("err = %v, want ErrCubinEmptyText", err)
		}
		if proof.Proven() {
			t.Fatalf("proof.Proven() = true on error")
		}
	})
}
