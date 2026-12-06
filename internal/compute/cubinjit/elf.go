package cubinjit

import (
	"bytes"
	"crypto/sha256"
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"strings"
)

const (
	ELFOSABICUDAV2 uint8  = 0x41
	ELFABIVerCUDA  uint8  = 8
	EMCUDA         uint16 = 0x00be

	SHTCUDAInfo elf.SectionType = 0x70000000

	SHFNVShared uint64 = 0x403

	EIFMTNVal uint8 = 0x01
	EIFMTBVal uint8 = 0x02
	EIFMTHVal uint8 = 0x03
	EIFMTSVal uint8 = 0x04

	EIATTRParamCBank uint8 = 0x0a
	EIATTRKParamInfo uint8 = 0x17
	EIATTRRegCount   uint8 = 0x2f

	STOCUDAEntry uint8 = 0x10

	ParamBaseLegacy    uint16 = 0x160
	ParamBaseBlackwell uint16 = 0x380

	MinCBuf0EntriesLegacy    = 12
	MinCBuf0EntriesBlackwell = 224

	SMEMBaseBlackwell uint32 = 0x400

	cudaFlagsBase uint32 = 0x06000002
)

var (
	ErrInvalidSpec   = errors.New("cubinjit: invalid kernel spec")
	ErrMalformedInfo = errors.New("cubinjit: malformed .nv.info")
	ErrInvalidCubin  = errors.New("cubinjit: invalid cubin ELF")
)

type NVInfoRecord struct {
	Format uint8
	Attr   uint8
	Value  []byte
}

type CubinProof struct {
	KernelName string
	SM         int
	ABIVersion uint8
	ParamBase  uint16
	TextSHA256 string
	CubinBytes int
}

func (p CubinProof) Proven() bool {
	return p.KernelName != "" &&
		p.SM > 0 &&
		p.ABIVersion >= ELFABIVerCUDA &&
		(p.ParamBase == ParamBaseLegacy || p.ParamBase == ParamBaseBlackwell) &&
		len(p.TextSHA256) == 64 &&
		p.CubinBytes >= 64
}

func ParamBaseForSM(sm int) uint16 {
	if sm >= 100 {
		return ParamBaseBlackwell
	}
	return ParamBaseLegacy
}

func MinCBuf0EntriesForSM(sm int) int {
	if sm >= 100 {
		return MinCBuf0EntriesBlackwell
	}
	return MinCBuf0EntriesLegacy
}

func SharedMemSize(userBytes uint32) uint32 {
	if userBytes == 0 {
		return 0
	}
	return alignUpU32(SMEMBaseBlackwell+userBytes, 128)
}

func EncodeSMFlags(sm int) uint32 {
	return cudaFlagsBase | (uint32(sm&0xff) << 8)
}

func DecodeSMFlags(abiVersion uint8, flags uint32) int {
	if abiVersion >= ELFABIVerCUDA {
		return int((flags >> 8) & 0xff)
	}
	return int(flags & 0xff)
}

func EncodeNVInfoSVal(attr uint8, payload []byte) []byte {
	buf := make([]byte, 4+len(payload))
	buf[0] = EIFMTSVal
	buf[1] = attr
	binary.LittleEndian.PutUint16(buf[2:4], uint16(len(payload)))
	copy(buf[4:], payload)
	return buf
}

func EncodeKParamInfo(ordinal, offset, size uint16) []byte {
	var payload [12]byte
	binary.LittleEndian.PutUint32(payload[0:4], 0)
	binary.LittleEndian.PutUint16(payload[4:6], ordinal)
	binary.LittleEndian.PutUint16(payload[6:8], offset)
	binary.LittleEndian.PutUint32(payload[8:12], (uint32(size)<<18)|0x1f000)
	return EncodeNVInfoSVal(EIATTRKParamInfo, payload[:])
}

func EncodeParamCBank(constSymIdx uint32, paramBase, totalSize uint16) []byte {
	var payload [8]byte
	binary.LittleEndian.PutUint32(payload[0:4], constSymIdx)
	binary.LittleEndian.PutUint16(payload[4:6], paramBase)
	binary.LittleEndian.PutUint16(payload[6:8], totalSize)
	return EncodeNVInfoSVal(EIATTRParamCBank, payload[:])
}

func EncodeRegCount(kernelSymIdx, regCount uint32) []byte {
	var payload [8]byte
	binary.LittleEndian.PutUint32(payload[0:4], kernelSymIdx)
	binary.LittleEndian.PutUint32(payload[4:8], regCount)
	return EncodeNVInfoSVal(EIATTRRegCount, payload[:])
}

func ParseNVInfo(data []byte) ([]NVInfoRecord, error) {
	var recs []NVInfoRecord
	for i := 0; i < len(data); {
		if i+4 > len(data) {
			return recs, fmt.Errorf("%w: %d trailing bytes at offset %d", ErrMalformedInfo, len(data)-i, i)
		}
		rec := NVInfoRecord{Format: data[i], Attr: data[i+1]}
		switch rec.Format {
		case EIFMTNVal, EIFMTBVal, EIFMTHVal:
			rec.Value = append([]byte(nil), data[i+2:i+4]...)
			i += 4
		case EIFMTSVal:
			n := int(binary.LittleEndian.Uint16(data[i+2 : i+4]))
			if i+4+n > len(data) {
				return recs, fmt.Errorf("%w: record at offset %d needs %d bytes, has %d", ErrMalformedInfo, i, n, len(data)-i-4)
			}
			rec.Value = append([]byte(nil), data[i+4:i+4+n]...)
			i += 4 + n
		default:
			return recs, fmt.Errorf("%w: unknown format 0x%02x at offset %d", ErrMalformedInfo, rec.Format, i)
		}
		recs = append(recs, rec)
	}
	return recs, nil
}

type strTable struct {
	buf []byte
}

func newStrTable() *strTable {
	return &strTable{buf: []byte{0}}
}

func (st *strTable) add(s string) uint32 {
	if s == "" {
		return 0
	}
	off := uint32(len(st.buf))
	st.buf = append(st.buf, s...)
	st.buf = append(st.buf, 0)
	return off
}

type elfSectionSpec struct {
	name    string
	shType  elf.SectionType
	flags   uint64
	link    uint32
	info    uint32
	align   uint64
	entsize uint64
	data    []byte
	size    uint64
}

type elfSym64 struct {
	name  uint32
	info  uint8
	other uint8
	shndx uint16
	value uint64
	size  uint64
}

func encodeSymtab(syms []elfSym64) []byte {
	buf := make([]byte, len(syms)*24)
	for i, s := range syms {
		off := i * 24
		binary.LittleEndian.PutUint32(buf[off:off+4], s.name)
		buf[off+4] = s.info
		buf[off+5] = s.other
		binary.LittleEndian.PutUint16(buf[off+6:off+8], s.shndx)
		binary.LittleEndian.PutUint64(buf[off+8:off+16], s.value)
		binary.LittleEndian.PutUint64(buf[off+16:off+24], s.size)
	}
	return buf
}

func serializeCubinELF(spec KernelSpec, text []byte, paramOffsets []uint16, paramTotal uint16) []byte {
	const (
		idxNull      = 0
		idxShstrtab  = 1
		idxStrtab    = 2
		idxSymtab    = 3
		idxText      = 4
		idxConstant0 = 5
		idxNVInfo    = 6
		idxNVInfoK   = 7
	)

	textName := ".text." + spec.Name
	constName := ".nv.constant0." + spec.Name
	infoKName := ".nv.info." + spec.Name
	sharedName := ".nv.shared." + spec.Name

	strtab := newStrTable()
	constSymName := strtab.add(constName)
	kernelSymName := strtab.add(spec.Name)

	const (
		symConst0 = 1
		symKernel = 2
	)

	syms := []elfSym64{
		{},
		{
			name:  constSymName,
			info:  elf.ST_INFO(elf.STB_LOCAL, elf.STT_SECTION),
			other: 0,
			shndx: idxConstant0,
		},
		{
			name:  kernelSymName,
			info:  elf.ST_INFO(elf.STB_GLOBAL, elf.STT_FUNC),
			other: STOCUDAEntry,
			shndx: idxText,
			value: 0,
			size:  uint64(len(text)),
		},
	}

	paramBase := ParamBaseForSM(spec.SM)

	var nvInfoK []byte
	for i := len(spec.Params) - 1; i >= 0; i-- {
		nvInfoK = append(nvInfoK, EncodeKParamInfo(uint16(i), paramOffsets[i], spec.Params[i].Size)...)
	}
	nvInfoK = append(nvInfoK, EncodeParamCBank(symConst0, paramBase, paramTotal)...)

	nvInfo := EncodeRegCount(symKernel, spec.RegCount)

	sections := []elfSectionSpec{
		{
			name:   "",
			shType: elf.SHT_NULL,
		},
		{
			name:   ".shstrtab",
			shType: elf.SHT_STRTAB,
			align:  1,
		},
		{
			name:   ".strtab",
			shType: elf.SHT_STRTAB,
			align:  1,
			data:   strtab.buf,
			size:   uint64(len(strtab.buf)),
		},
		{
			name:    ".symtab",
			shType:  elf.SHT_SYMTAB,
			link:    idxStrtab,
			info:    symKernel,
			align:   8,
			entsize: 24,
			data:    encodeSymtab(syms),
			size:    uint64(len(syms) * 24),
		},
		{
			name:   textName,
			shType: elf.SHT_PROGBITS,
			flags:  uint64(elf.SHF_ALLOC | elf.SHF_EXECINSTR),
			link:   idxSymtab,
			info:   symKernel,
			align:  16,
			data:   text,
			size:   uint64(len(text)),
		},
		{
			name:   constName,
			shType: elf.SHT_NOBITS,
			flags:  uint64(elf.SHF_ALLOC | elf.SHF_INFO_LINK),
			info:   idxText,
			align:  4,
			size:   uint64(paramBase) + uint64(paramTotal),
		},
		{
			name:   ".nv.info",
			shType: SHTCUDAInfo,
			link:   idxSymtab,
			align:  4,
			data:   nvInfo,
			size:   uint64(len(nvInfo)),
		},
		{
			name:   infoKName,
			shType: SHTCUDAInfo,
			flags:  uint64(elf.SHF_INFO_LINK),
			link:   idxSymtab,
			info:   idxText,
			align:  4,
			data:   nvInfoK,
			size:   uint64(len(nvInfoK)),
		},
	}

	if spec.SharedBytes > 0 {
		sections = append(sections, elfSectionSpec{
			name:   sharedName,
			shType: elf.SHT_NOBITS,
			flags:  SHFNVShared,
			info:   idxText,
			align:  16,
			size:   uint64(SharedMemSize(spec.SharedBytes)),
		})
	}

	shstrtab := newStrTable()
	nameOffsets := make([]uint32, len(sections))
	for i := 1; i < len(sections); i++ {
		nameOffsets[i] = shstrtab.add(sections[i].name)
	}
	sections[idxShstrtab].data = shstrtab.buf
	sections[idxShstrtab].size = uint64(len(shstrtab.buf))

	var out bytes.Buffer
	out.Write(make([]byte, 64))

	secOffsets := make([]uint64, len(sections))
	for i := 1; i < len(sections); i++ {
		align := sections[i].align
		if align < 1 {
			align = 1
		}
		padTo(&out, align)
		secOffsets[i] = uint64(out.Len())
		if sections[i].shType != elf.SHT_NOBITS && len(sections[i].data) > 0 {
			out.Write(sections[i].data)
		}
	}

	padTo(&out, 8)
	shoff := uint64(out.Len())

	var shdr [64]byte
	for i, sec := range sections {
		clear(shdr[:])
		if i > 0 {
			binary.LittleEndian.PutUint32(shdr[0:4], nameOffsets[i])
			binary.LittleEndian.PutUint32(shdr[4:8], uint32(sec.shType))
			binary.LittleEndian.PutUint64(shdr[8:16], sec.flags)
			binary.LittleEndian.PutUint64(shdr[16:24], 0)
			binary.LittleEndian.PutUint64(shdr[24:32], secOffsets[i])
			binary.LittleEndian.PutUint64(shdr[32:40], sec.size)
			binary.LittleEndian.PutUint32(shdr[40:44], sec.link)
			binary.LittleEndian.PutUint32(shdr[44:48], sec.info)
			binary.LittleEndian.PutUint64(shdr[48:56], sec.align)
			binary.LittleEndian.PutUint64(shdr[56:64], sec.entsize)
		}
		out.Write(shdr[:])
	}

	phoff := uint64(out.Len())
	type phdrSpec struct {
		pType  elf.ProgType
		flags  elf.ProgFlag
		offset uint64
		filesz uint64
		memsz  uint64
	}
	var allocLoads []phdrSpec
	for i := 1; i < len(sections); i++ {
		if sections[i].flags&uint64(elf.SHF_ALLOC) == 0 {
			continue
		}
		pf := elf.PF_R
		if sections[i].flags&uint64(elf.SHF_EXECINSTR) != 0 {
			pf |= elf.PF_X
		}
		if sections[i].flags&uint64(elf.SHF_WRITE) != 0 {
			pf |= elf.PF_W
		}
		filesz := uint64(len(sections[i].data))
		if sections[i].shType == elf.SHT_NOBITS {
			filesz = 0
		}
		allocLoads = append(allocLoads, phdrSpec{
			pType:  elf.PT_LOAD,
			flags:  pf,
			offset: secOffsets[i],
			filesz: filesz,
			memsz:  sections[i].size,
		})
	}

	phTotalBytes := uint64(56 * (len(allocLoads) + 2))
	phdrs := make([]phdrSpec, 0, len(allocLoads)+2)
	phdrs = append(phdrs,
		phdrSpec{pType: elf.PT_PHDR, flags: elf.PF_R, offset: phoff, filesz: phTotalBytes, memsz: phTotalBytes},
		phdrSpec{pType: elf.PT_LOAD, flags: elf.PF_R, offset: phoff, filesz: phTotalBytes, memsz: phTotalBytes},
	)
	phdrs = append(phdrs, allocLoads...)

	var phdr [56]byte
	for _, p := range phdrs {
		binary.LittleEndian.PutUint32(phdr[0:4], uint32(p.pType))
		binary.LittleEndian.PutUint32(phdr[4:8], uint32(p.flags))
		binary.LittleEndian.PutUint64(phdr[8:16], p.offset)
		binary.LittleEndian.PutUint64(phdr[16:24], 0)
		binary.LittleEndian.PutUint64(phdr[24:32], 0)
		binary.LittleEndian.PutUint64(phdr[32:40], p.filesz)
		binary.LittleEndian.PutUint64(phdr[40:48], p.memsz)
		binary.LittleEndian.PutUint64(phdr[48:56], 8)
		out.Write(phdr[:])
	}

	raw := out.Bytes()
	raw[0] = 0x7f
	raw[1] = 'E'
	raw[2] = 'L'
	raw[3] = 'F'
	raw[4] = byte(elf.ELFCLASS64)
	raw[5] = byte(elf.ELFDATA2LSB)
	raw[6] = byte(elf.EV_CURRENT)
	raw[7] = ELFOSABICUDAV2
	raw[8] = ELFABIVerCUDA
	binary.LittleEndian.PutUint16(raw[16:18], uint16(elf.ET_EXEC))
	binary.LittleEndian.PutUint16(raw[18:20], EMCUDA)
	binary.LittleEndian.PutUint32(raw[20:24], uint32(elf.EV_CURRENT))
	binary.LittleEndian.PutUint64(raw[24:32], 0)
	binary.LittleEndian.PutUint64(raw[32:40], phoff)
	binary.LittleEndian.PutUint64(raw[40:48], shoff)
	binary.LittleEndian.PutUint32(raw[48:52], EncodeSMFlags(spec.SM))
	binary.LittleEndian.PutUint16(raw[52:54], 64)
	binary.LittleEndian.PutUint16(raw[54:56], 56)
	binary.LittleEndian.PutUint16(raw[56:58], uint16(len(phdrs)))
	binary.LittleEndian.PutUint16(raw[58:60], 64)
	binary.LittleEndian.PutUint16(raw[60:62], uint16(len(sections)))
	binary.LittleEndian.PutUint16(raw[62:64], idxShstrtab)

	return raw
}

func VerifyCubin(cubin []byte, kernelName string) (CubinProof, error) {
	if len(cubin) < 64 {
		return CubinProof{}, fmt.Errorf("%w: truncated (%d bytes)", ErrInvalidCubin, len(cubin))
	}
	f, err := elf.NewFile(bytes.NewReader(cubin))
	if err != nil {
		return CubinProof{}, fmt.Errorf("%w: %v", ErrInvalidCubin, err)
	}
	defer f.Close()

	if f.Class != elf.ELFCLASS64 || f.Data != elf.ELFDATA2LSB {
		return CubinProof{}, fmt.Errorf("%w: expected ELF64 LSB", ErrInvalidCubin)
	}
	if f.Machine != elf.EM_CUDA {
		return CubinProof{}, fmt.Errorf("%w: unexpected machine %s", ErrInvalidCubin, f.Machine)
	}
	abiVer := f.ABIVersion
	flags := binary.LittleEndian.Uint32(cubin[48:52])
	sm := DecodeSMFlags(abiVer, flags)
	if sm <= 0 {
		return CubinProof{}, fmt.Errorf("%w: missing SM in e_flags 0x%x", ErrInvalidCubin, flags)
	}

	if kernelName == "" {
		for _, s := range f.Sections {
			if name, ok := strings.CutPrefix(s.Name, ".text."); ok && name != "" {
				kernelName = name
				break
			}
		}
	}
	if kernelName == "" {
		return CubinProof{}, fmt.Errorf("%w: no .text.<kernel> section", ErrInvalidCubin)
	}

	textSec := f.Section(".text." + kernelName)
	if textSec == nil {
		return CubinProof{}, fmt.Errorf("%w: missing .text.%s", ErrInvalidCubin, kernelName)
	}
	textData, err := textSec.Data()
	if err != nil {
		return CubinProof{}, fmt.Errorf("%w: read .text.%s: %v", ErrInvalidCubin, kernelName, err)
	}

	var paramBase uint16
	if infoSec := f.Section(".nv.info." + kernelName); infoSec != nil {
		infoData, err := infoSec.Data()
		if err != nil {
			return CubinProof{}, fmt.Errorf("%w: read .nv.info.%s: %v", ErrInvalidCubin, kernelName, err)
		}
		recs, err := ParseNVInfo(infoData)
		if err != nil {
			return CubinProof{}, fmt.Errorf("%w: %v", ErrInvalidCubin, err)
		}
		for _, r := range recs {
			if r.Attr == EIATTRParamCBank && r.Format == EIFMTSVal && len(r.Value) == 8 {
				paramBase = binary.LittleEndian.Uint16(r.Value[4:6])
			}
		}
	}

	sum := sha256.Sum256(textData)
	return CubinProof{
		KernelName: kernelName,
		SM:         sm,
		ABIVersion: abiVer,
		ParamBase:  paramBase,
		TextSHA256: hex.EncodeToString(sum[:]),
		CubinBytes: len(cubin),
	}, nil
}

func TextSHA256(cubin []byte, kernelName string) (string, error) {
	proof, err := VerifyCubin(cubin, kernelName)
	if err != nil {
		return "", err
	}
	return proof.TextSHA256, nil
}

func padTo(buf *bytes.Buffer, align uint64) {
	if align <= 1 {
		return
	}
	rem := uint64(buf.Len()) % align
	if rem == 0 {
		return
	}
	pad := align - rem
	for range pad {
		buf.WriteByte(0)
	}
}

func alignUpU32(v, align uint32) uint32 {
	if align <= 1 {
		return v
	}
	return ((v + align - 1) / align) * align
}
