package cubinelf

import (
	"bytes"
	"crypto/sha256"
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"strings"
)

const (
	EM_CUDA       elf.Machine = 190
	ELFOSABI_CUDA elf.OSABI   = 0x33

	SHT_CUDA_INFO          elf.SectionType = 0x70000000
	SHT_CUDA_CALLGRAPH     elf.SectionType = 0x70000001
	SHT_CUDA_PROTOTYPE     elf.SectionType = 0x70000002
	SHT_CUDA_RESOLVED_RELA elf.SectionType = 0x70000003
	SHT_CUDA_METADATA      elf.SectionType = 0x70000004
	SHT_CUDA_CONSTANT      elf.SectionType = 0x70000064
	SHT_CUDA_GLOBAL        elf.SectionType = 0x70000065
	SHT_CUDA_GLOBAL_INIT   elf.SectionType = 0x70000066
	SHT_CUDA_LOCAL         elf.SectionType = 0x70000067
	SHT_CUDA_SHARED        elf.SectionType = 0x70000068
	SHT_CUDA_RELOCINFO     elf.SectionType = 0x70000069
	SHT_CUDA_UFT           elf.SectionType = 0x7000006a
	SHT_CUDA_UFT_INDEX     elf.SectionType = 0x7000006b
	SHT_CUDA_UFT_ENTRY     elf.SectionType = 0x7000006c
	SHT_CUDA_UDT           elf.SectionType = 0x7000006d
	SHT_CUDA_UDT_ENTRY     elf.SectionType = 0x7000006e

	EF_CUDA_64BIT_ADDRESS      uint32 = 0x400
	EF_CUDA_64BIT_ADDRESS_ABI8 uint32 = 0x02
	EF_CUDA_SM_MASK            uint32 = 0xff

	ABIVersionCUDA13 uint8 = 8

	ELF64HeaderSize       = 64
	ELF64ShdrSize         = 64
	ELF64PhdrSize         = 56
	MaxCubinSize    int64 = 512 << 20
	MaxSectionCount       = 4096
	MaxProgramCount       = 256

	MinDriverCapmercCompatBug = 13050

	LaunchPathCubin = "cubin-elf64"

	capmercSectionPrefix = ".nv.capmerc"
	textSectionPrefix    = ".text."
)

var (
	ErrCubinNilReader           = errors.New("cubinelf: nil reader")
	ErrCubinEmpty               = errors.New("cubinelf: empty cubin")
	ErrCubinTruncated           = errors.New("cubinelf: truncated ELF64 header")
	ErrCubinOversized           = errors.New("cubinelf: cubin exceeds preflight size limit")
	ErrCubinNotELF              = errors.New("cubinelf: not a valid ELF64 little-endian object")
	ErrCubinNotCUDA             = errors.New("cubinelf: ELF machine is not EM_CUDA")
	ErrCubinCorruptHeader       = errors.New("cubinelf: corrupt ELF64 header or table bounds")
	ErrCubinCorruptSection      = errors.New("cubinelf: section bounds exceed cubin size")
	ErrCubinWrongSM             = errors.New("cubinelf: cubin SM architecture mismatch")
	ErrCubinNoTextSection       = errors.New("cubinelf: matching .text section not found")
	ErrCubinEmptyText           = errors.New("cubinelf: .text section is empty")
	ErrCapmercDriverUnsupported = errors.New("cubinelf: refusing .nv.capmerc strip on driver below 13050")
)

type Cubin struct {
	File       *elf.File
	Size       int64
	OSABI      elf.OSABI
	ABIVersion uint8
	RawVersion uint32
	Flags      uint32
	SMArch     uint32
	VirtualSM  uint32
	Address64  bool
	Shoff      uint64
	Shentsize  uint16
	Shnum      uint16
	Shstrndx   uint16
	reader     io.ReaderAt
}

type KernelTextDigest struct {
	KernelName  string `json:"kernel_name"`
	SectionName string `json:"section_name"`
	SHA256      string `json:"sha256"`
	Size        uint64 `json:"size"`
}

type StripResult struct {
	DriverVersion         int      `json:"driver_version"`
	StrippedSections      []string `json:"stripped_sections"`
	StrippedBytes         uint64   `json:"stripped_bytes"`
	PreservedSectionCount int      `json:"preserved_section_count"`
}

type CubinLaunchProof struct {
	proven      bool
	LaunchPath  string `json:"launch_path"`
	SMArch      uint32 `json:"sm_arch"`
	ABIVersion  uint8  `json:"abi_version"`
	KernelName  string `json:"kernel_name"`
	TextSection string `json:"text_section"`
	TextSHA256  string `json:"text_sha256"`
	TextBytes   int    `json:"text_bytes"`
	CubinBytes  int64  `json:"cubin_bytes"`
}

func (p CubinLaunchProof) Proven() bool {
	return p.proven &&
		p.LaunchPath == LaunchPathCubin &&
		p.SMArch > 0 &&
		len(p.TextSHA256) == 64 &&
		p.TextBytes > 0 &&
		p.CubinBytes >= ELF64HeaderSize
}

func (p CubinLaunchProof) String() string {
	if !p.Proven() {
		return "unproven cubin launch path"
	}
	return fmt.Sprintf("%s sm_%d %s sha256:%s (%d text bytes)",
		p.LaunchPath, p.SMArch, p.KernelName, p.TextSHA256[:12], p.TextBytes)
}

func DecodeSMArch(abiVersion uint8, eFlags uint32) uint32 {
	if abiVersion >= ABIVersionCUDA13 {
		return (eFlags >> 8) & EF_CUDA_SM_MASK
	}
	return eFlags & EF_CUDA_SM_MASK
}

func DecodeVirtualSMArch(abiVersion uint8, eFlags uint32) uint32 {
	if abiVersion >= ABIVersionCUDA13 {
		return (eFlags >> 24) & EF_CUDA_SM_MASK
	}
	return (eFlags >> 16) & EF_CUDA_SM_MASK
}

func DecodeAddress64(abiVersion uint8, eFlags uint32) bool {
	if abiVersion >= ABIVersionCUDA13 {
		return eFlags&EF_CUDA_64BIT_ADDRESS_ABI8 != 0
	}
	return eFlags&EF_CUDA_64BIT_ADDRESS != 0
}

func EncodeSMArchFlags(abiVersion uint8, sm uint32, virtualSM uint32, addr64 bool) uint32 {
	var flags uint32
	if abiVersion >= ABIVersionCUDA13 {
		flags = ((sm & EF_CUDA_SM_MASK) << 8) | ((virtualSM & EF_CUDA_SM_MASK) << 24)
		if addr64 {
			flags |= EF_CUDA_64BIT_ADDRESS_ABI8
		}
		return flags
	}
	flags = (sm & EF_CUDA_SM_MASK) | ((virtualSM & EF_CUDA_SM_MASK) << 16)
	if addr64 {
		flags |= EF_CUDA_64BIT_ADDRESS
	}
	return flags
}

type versionSpoofReaderAt struct {
	r io.ReaderAt
}

func (v versionSpoofReaderAt) ReadAt(p []byte, off int64) (int, error) {
	n, err := v.r.ReadAt(p, off)
	if n == 0 {
		return n, err
	}
	spoofHeaderVersion(p[:n], off)
	return n, err
}

func spoofHeaderVersion(buf []byte, off int64) {
	if off <= 6 && off+int64(len(buf)) > 6 {
		buf[6-off] = byte(elf.EV_CURRENT)
	}
	var want [4]byte
	binary.LittleEndian.PutUint32(want[:], uint32(elf.EV_CURRENT))
	for i := int64(0); i < 4; i++ {
		pos := int64(20) + i
		if pos >= off && pos < off+int64(len(buf)) {
			buf[pos-off] = want[i]
		}
	}
}

func OpenCubin(r io.ReaderAt, size int64) (*Cubin, error) {
	if r == nil {
		return nil, ErrCubinNilReader
	}
	if size == 0 {
		return nil, ErrCubinEmpty
	}
	if size < 0 || size < ELF64HeaderSize {
		return nil, fmt.Errorf("%w: size=%d", ErrCubinTruncated, size)
	}
	if size > MaxCubinSize {
		return nil, fmt.Errorf("%w: size=%d max=%d", ErrCubinOversized, size, MaxCubinSize)
	}

	var hdr [ELF64HeaderSize]byte
	if _, err := r.ReadAt(hdr[:], 0); err != nil {
		return nil, fmt.Errorf("%w: %v", ErrCubinTruncated, err)
	}
	if hdr[0] != 0x7f || hdr[1] != 'E' || hdr[2] != 'L' || hdr[3] != 'F' {
		return nil, ErrCubinNotELF
	}
	if elf.Class(hdr[4]) != elf.ELFCLASS64 || elf.Data(hdr[5]) != elf.ELFDATA2LSB {
		return nil, ErrCubinNotELF
	}

	machine := elf.Machine(binary.LittleEndian.Uint16(hdr[18:20]))
	if machine != EM_CUDA {
		return nil, fmt.Errorf("%w: e_machine=%d", ErrCubinNotCUDA, machine)
	}

	rawVersion := binary.LittleEndian.Uint32(hdr[20:24])
	phoff := binary.LittleEndian.Uint64(hdr[32:40])
	shoff := binary.LittleEndian.Uint64(hdr[40:48])
	eFlags := binary.LittleEndian.Uint32(hdr[48:52])
	ehsize := binary.LittleEndian.Uint16(hdr[52:54])
	phentsize := binary.LittleEndian.Uint16(hdr[54:56])
	phnum := binary.LittleEndian.Uint16(hdr[56:58])
	shentsize := binary.LittleEndian.Uint16(hdr[58:60])
	shnum := binary.LittleEndian.Uint16(hdr[60:62])
	shstrndx := binary.LittleEndian.Uint16(hdr[62:64])

	if ehsize < ELF64HeaderSize {
		return nil, fmt.Errorf("%w: e_ehsize=%d", ErrCubinCorruptHeader, ehsize)
	}
	if phnum > MaxProgramCount {
		return nil, fmt.Errorf("%w: e_phnum=%d", ErrCubinCorruptHeader, phnum)
	}
	if shnum > MaxSectionCount {
		return nil, fmt.Errorf("%w: e_shnum=%d", ErrCubinCorruptHeader, shnum)
	}
	if phnum > 0 {
		if phentsize != ELF64PhdrSize {
			return nil, fmt.Errorf("%w: e_phentsize=%d", ErrCubinCorruptHeader, phentsize)
		}
		if !boundsWithin(phoff, uint64(phnum)*uint64(phentsize), uint64(size)) {
			return nil, fmt.Errorf("%w: phdr table out of bounds", ErrCubinCorruptHeader)
		}
	}
	if shnum > 0 {
		if shentsize != ELF64ShdrSize {
			return nil, fmt.Errorf("%w: e_shentsize=%d", ErrCubinCorruptHeader, shentsize)
		}
		if !boundsWithin(shoff, uint64(shnum)*uint64(shentsize), uint64(size)) {
			return nil, fmt.Errorf("%w: shdr table out of bounds", ErrCubinCorruptHeader)
		}
		if shstrndx >= shnum {
			return nil, fmt.Errorf("%w: e_shstrndx=%d >= e_shnum=%d", ErrCubinCorruptHeader, shstrndx, shnum)
		}
	}

	sr := io.NewSectionReader(versionSpoofReaderAt{r: r}, 0, size)
	ef, err := elf.NewFile(sr)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrCubinNotELF, err)
	}

	for _, s := range ef.Sections {
		if s.Type == elf.SHT_NULL || s.Type == elf.SHT_NOBITS {
			continue
		}
		if !boundsWithin(s.Offset, s.Size, uint64(size)) {
			ef.Close()
			return nil, fmt.Errorf("%w: section %q [%d+%d > %d]", ErrCubinCorruptSection, s.Name, s.Offset, s.Size, size)
		}
	}

	abiVersion := hdr[8]
	return &Cubin{
		File:       ef,
		Size:       size,
		OSABI:      elf.OSABI(hdr[7]),
		ABIVersion: abiVersion,
		RawVersion: rawVersion,
		Flags:      eFlags,
		SMArch:     DecodeSMArch(abiVersion, eFlags),
		VirtualSM:  DecodeVirtualSMArch(abiVersion, eFlags),
		Address64:  DecodeAddress64(abiVersion, eFlags),
		Shoff:      shoff,
		Shentsize:  shentsize,
		Shnum:      shnum,
		Shstrndx:   shstrndx,
		reader:     r,
	}, nil
}

func boundsWithin(off, length, limit uint64) bool {
	return off <= limit && length <= limit-off
}

func (c *Cubin) Close() error {
	if c == nil || c.File == nil {
		return nil
	}
	return c.File.Close()
}

func (c *Cubin) SectionBytes(s *elf.Section) ([]byte, error) {
	if s == nil || s.Type == elf.SHT_NULL || s.Type == elf.SHT_NOBITS || s.Size == 0 {
		return nil, nil
	}
	if !boundsWithin(s.Offset, s.Size, uint64(c.Size)) {
		return nil, fmt.Errorf("%w: section %q", ErrCubinCorruptSection, s.Name)
	}
	buf := make([]byte, s.Size)
	if _, err := c.reader.ReadAt(buf, int64(s.Offset)); err != nil {
		return nil, err
	}
	return buf, nil
}

func (c *Cubin) KernelTextDigests() ([]KernelTextDigest, error) {
	var out []KernelTextDigest
	for _, s := range c.File.Sections {
		if !strings.HasPrefix(s.Name, textSectionPrefix) {
			continue
		}
		raw, err := c.SectionBytes(s)
		if err != nil {
			return nil, err
		}
		sum := sha256.Sum256(raw)
		out = append(out, KernelTextDigest{
			KernelName:  strings.TrimPrefix(s.Name, textSectionPrefix),
			SectionName: s.Name,
			SHA256:      hex.EncodeToString(sum[:]),
			Size:        s.Size,
		})
	}
	return out, nil
}

func (c *Cubin) HasCapmerc() bool {
	for _, s := range c.File.Sections {
		if isCapmercSection(s) {
			return true
		}
	}
	return false
}

func isCapmercSection(s *elf.Section) bool {
	return s != nil && s.Type != elf.SHT_NULL && strings.HasPrefix(s.Name, capmercSectionPrefix)
}

func StripCapmercForDriver(raw []byte, driverVersion int) ([]byte, StripResult, error) {
	c, err := OpenCubin(bytes.NewReader(raw), int64(len(raw)))
	if err != nil {
		return nil, StripResult{}, err
	}
	defer c.Close()

	var indices []int
	var names []string
	var strippedBytes uint64
	for idx, s := range c.File.Sections {
		if !isCapmercSection(s) {
			continue
		}
		indices = append(indices, idx)
		names = append(names, s.Name)
		if s.Type != elf.SHT_NOBITS {
			strippedBytes += s.Size
		}
	}

	if len(indices) == 0 {
		out := make([]byte, len(raw))
		copy(out, raw)
		return out, StripResult{
			DriverVersion:         driverVersion,
			PreservedSectionCount: len(c.File.Sections),
		}, nil
	}

	if driverVersion < MinDriverCapmercCompatBug {
		return nil, StripResult{}, fmt.Errorf("%w: driver=%d min=%d sections=%d",
			ErrCapmercDriverUnsupported, driverVersion, MinDriverCapmercCompatBug, len(indices))
	}

	out := make([]byte, len(raw))
	copy(out, raw)

	for _, idx := range indices {
		s := c.File.Sections[idx]
		if s.Type != elf.SHT_NOBITS && s.Size > 0 {
			clear(out[s.Offset : s.Offset+s.Size])
		}
		shdrOff := c.Shoff + uint64(idx)*uint64(c.Shentsize)
		clear(out[shdrOff : shdrOff+ELF64ShdrSize])
	}

	return out, StripResult{
		DriverVersion:         driverVersion,
		StrippedSections:      names,
		StrippedBytes:         strippedBytes,
		PreservedSectionCount: len(c.File.Sections),
	}, nil
}

func ValidateCubinLaunchProof(r io.ReaderAt, size int64, kernelName string, expectedSM uint32) (CubinLaunchProof, error) {
	c, err := OpenCubin(r, size)
	if err != nil {
		return CubinLaunchProof{}, err
	}
	defer c.Close()

	if expectedSM != 0 && c.SMArch != expectedSM {
		return CubinLaunchProof{}, fmt.Errorf("%w: got sm_%d want sm_%d", ErrCubinWrongSM, c.SMArch, expectedSM)
	}

	var matched *elf.Section
	if kernelName != "" {
		wantName := textSectionPrefix + kernelName
		for _, s := range c.File.Sections {
			if s.Name == wantName && s.Type != elf.SHT_NULL {
				matched = s
				break
			}
		}
	} else {
		for _, s := range c.File.Sections {
			if strings.HasPrefix(s.Name, textSectionPrefix) && s.Type != elf.SHT_NULL {
				if matched != nil {
					return CubinLaunchProof{}, fmt.Errorf("%w: multiple .text.* sections require explicit kernelName", ErrCubinNoTextSection)
				}
				matched = s
			}
		}
	}
	if matched == nil {
		return CubinLaunchProof{}, fmt.Errorf("%w: kernel=%q", ErrCubinNoTextSection, kernelName)
	}
	if matched.Size == 0 {
		return CubinLaunchProof{}, fmt.Errorf("%w: section=%q", ErrCubinEmptyText, matched.Name)
	}

	textBytes, err := c.SectionBytes(matched)
	if err != nil {
		return CubinLaunchProof{}, err
	}
	sum := sha256.Sum256(textBytes)
	resolvedKernel := strings.TrimPrefix(matched.Name, textSectionPrefix)

	return CubinLaunchProof{
		proven:      true,
		LaunchPath:  LaunchPathCubin,
		SMArch:      c.SMArch,
		ABIVersion:  c.ABIVersion,
		KernelName:  resolvedKernel,
		TextSection: matched.Name,
		TextSHA256:  hex.EncodeToString(sum[:]),
		TextBytes:   len(textBytes),
		CubinBytes:  size,
	}, nil
}

func ValidateCubinBytes(raw []byte, kernelName string, expectedSM uint32) (CubinLaunchProof, error) {
	return ValidateCubinLaunchProof(bytes.NewReader(raw), int64(len(raw)), kernelName, expectedSM)
}
