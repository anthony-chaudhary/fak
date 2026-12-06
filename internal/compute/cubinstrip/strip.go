package cubinstrip

import (
	"bytes"
	"crypto/sha256"
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"strings"
)

const (
	emCUDA      = elf.Machine(190)
	shtCUDAInfo = elf.SectionType(0x70000000)

	fatbinMagicNew = 0xba55ed50
	fatbinMagicOld = 0x466243b1

	ehdr64Size = 64
	phdr64Size = 56
	shdr64Size = 64
	sym64Size  = 24

	ManifestSchema = "fak.cubinstrip.manifest.v1"

	EIFmtNVal = 0x01
	EIFmtBVal = 0x02
	EIFmtHVal = 0x03
	EIFmtSVal = 0x04

	EIAttrParamCBank = 0x0a
	EIAttrKParamInfo = 0x17
	EIAttrRegCount   = 0x2f
)

var (
	ErrEmptyInput           = errors.New("cubinstrip: empty input")
	ErrFatbinNotSupported   = errors.New("cubinstrip: fatbin containers are not supported; pass target-pinned SASS cubin")
	ErrNotELF64Cubin        = errors.New("cubinstrip: input is not a little-endian ELF-64 binary")
	ErrNotCUDACubin         = errors.New("cubinstrip: ELF machine is not EM_CUDA")
	ErrNoKernelTextSections = errors.New("cubinstrip: cubin contains no .text.* kernel sections")
	ErrInvalidELF           = errors.New("cubinstrip: malformed ELF-64 section or header table")
	ErrVerificationFailed   = errors.New("cubinstrip: stripped cubin failed post-strip verification")
)

type Options struct {
	Strip bool
}

type KernelDigest struct {
	Kernel    string `json:"kernel"`
	Section   string `json:"section"`
	SHA256    string `json:"sha256"`
	SizeBytes uint64 `json:"size_bytes"`
}

type Manifest struct {
	Schema           string         `json:"schema"`
	ArchFlags        uint32         `json:"arch_flags"`
	Stripped         bool           `json:"stripped"`
	OriginalBytes    int            `json:"original_bytes"`
	OutputBytes      int            `json:"output_bytes"`
	SavedBytes       int            `json:"saved_bytes"`
	RemovedSections  []string       `json:"removed_sections"`
	RetainedSections []string       `json:"retained_sections"`
	Kernels          []KernelDigest `json:"kernels"`
}

type Result struct {
	Data     []byte
	Manifest Manifest
}

type NVInfoAttr struct {
	Format  uint8
	Attr    uint8
	Value   uint16
	Payload []byte
}

type rawEhdr64 struct {
	Ident     [16]byte
	Type      uint16
	Machine   uint16
	Version   uint32
	Entry     uint64
	Phoff     uint64
	Shoff     uint64
	Flags     uint32
	Ehsize    uint16
	Phentsize uint16
	Phnum     uint16
	Shentsize uint16
	Shnum     uint16
	Shstrndx  uint16
}

type rawPhdr64 struct {
	Type   uint32
	Flags  uint32
	Off    uint64
	Vaddr  uint64
	Paddr  uint64
	Filesz uint64
	Memsz  uint64
	Align  uint64
}

type rawShdr64 struct {
	Name      uint32
	Type      uint32
	Flags     uint64
	Addr      uint64
	Offset    uint64
	Size      uint64
	Link      uint32
	Info      uint32
	Addralign uint64
	Entsize   uint64
}

type parsedSection struct {
	origIndex int
	name      string
	hdr       rawShdr64
	data      []byte
	strip     bool
}

func Strip(cubin []byte) (*Result, error) {
	return Process(cubin, Options{Strip: true})
}

func Digest(cubin []byte) (*Manifest, error) {
	res, err := Process(cubin, Options{Strip: false})
	if err != nil {
		return nil, err
	}
	return &res.Manifest, nil
}

func MarshalManifestJSON(m *Manifest) ([]byte, error) {
	if m == nil {
		return nil, errors.New("cubinstrip: nil manifest")
	}
	return json.MarshalIndent(m, "", "  ")
}

func ShouldStripSection(name string) bool {
	switch {
	case name == ".nv.merc" || strings.HasPrefix(name, ".nv.merc."):
		return true
	case name == ".nv.capmerc" || strings.HasPrefix(name, ".nv.capmerc."):
		return true
	case name == ".debug_frame" || name == ".rela.debug_frame" || name == ".rel.debug_frame":
		return true
	case name == ".nv.callgraph":
		return true
	default:
		return false
	}
}

func ParseNVInfoAttrs(data []byte) ([]NVInfoAttr, error) {
	var out []NVInfoAttr
	off := 0
	for off < len(data) {
		if off+4 > len(data) {
			return nil, fmt.Errorf("%w: truncated .nv.info record at offset %d", ErrInvalidELF, off)
		}
		format := data[off]
		attr := data[off+1]
		val := binary.LittleEndian.Uint16(data[off+2 : off+4])
		off += 4
		rec := NVInfoAttr{
			Format: format,
			Attr:   attr,
			Value:  val,
		}
		if format == EIFmtSVal {
			size := int(val)
			if off+size > len(data) {
				return nil, fmt.Errorf("%w: truncated .nv.info SVAL payload at offset %d", ErrInvalidELF, off)
			}
			rec.Payload = append([]byte(nil), data[off:off+size]...)
			off += size
		}
		out = append(out, rec)
	}
	return out, nil
}

func Process(cubin []byte, opts Options) (*Result, error) {
	if len(cubin) == 0 {
		return nil, ErrEmptyInput
	}
	if len(cubin) >= 4 {
		magic := binary.LittleEndian.Uint32(cubin[:4])
		if magic == fatbinMagicNew || magic == fatbinMagicOld {
			return nil, ErrFatbinNotSupported
		}
	}
	if len(cubin) < ehdr64Size {
		return nil, ErrNotELF64Cubin
	}
	if !bytes.Equal(cubin[:4], []byte{0x7f, 'E', 'L', 'F'}) {
		return nil, ErrNotELF64Cubin
	}
	if elf.Class(cubin[4]) != elf.ELFCLASS64 || elf.Data(cubin[5]) != elf.ELFDATA2LSB {
		return nil, ErrNotELF64Cubin
	}

	var ehdr rawEhdr64
	if err := binary.Read(bytes.NewReader(cubin[:ehdr64Size]), binary.LittleEndian, &ehdr); err != nil {
		return nil, fmt.Errorf("%w: %v", ErrInvalidELF, err)
	}
	if elf.Machine(ehdr.Machine) != emCUDA {
		return nil, fmt.Errorf("%w: got %d", ErrNotCUDACubin, ehdr.Machine)
	}
	if ehdr.Shentsize != shdr64Size || ehdr.Shnum == 0 || ehdr.Shstrndx >= ehdr.Shnum {
		return nil, ErrInvalidELF
	}
	shTableSize := uint64(ehdr.Shnum) * uint64(ehdr.Shentsize)
	if ehdr.Shoff > uint64(len(cubin)) || shTableSize > uint64(len(cubin))-ehdr.Shoff {
		return nil, ErrInvalidELF
	}

	shdrs := make([]rawShdr64, ehdr.Shnum)
	shReader := bytes.NewReader(cubin[ehdr.Shoff : ehdr.Shoff+shTableSize])
	if err := binary.Read(shReader, binary.LittleEndian, shdrs); err != nil {
		return nil, fmt.Errorf("%w: %v", ErrInvalidELF, err)
	}

	shstrHdr := shdrs[ehdr.Shstrndx]
	if shstrHdr.Offset > uint64(len(cubin)) || shstrHdr.Size > uint64(len(cubin))-shstrHdr.Offset {
		return nil, ErrInvalidELF
	}
	shstrData := cubin[shstrHdr.Offset : shstrHdr.Offset+shstrHdr.Size]

	sections := make([]*parsedSection, len(shdrs))
	for i, sh := range shdrs {
		name, err := readCString(shstrData, sh.Name)
		if err != nil {
			return nil, err
		}
		var data []byte
		if elf.SectionType(sh.Type) != elf.SHT_NOBITS && sh.Size > 0 {
			if sh.Offset > uint64(len(cubin)) || sh.Size > uint64(len(cubin))-sh.Offset {
				return nil, fmt.Errorf("%w: section %q out of bounds", ErrInvalidELF, name)
			}
			data = cubin[sh.Offset : sh.Offset+sh.Size]
		}
		sections[i] = &parsedSection{
			origIndex: i,
			name:      name,
			hdr:       sh,
			data:      data,
		}
	}

	kernels := collectKernelDigests(sections)
	if len(kernels) == 0 {
		return nil, ErrNoKernelTextSections
	}

	if !opts.Strip {
		retained := make([]string, 0, len(sections))
		for _, s := range sections {
			if s.name != "" {
				retained = append(retained, s.name)
			}
		}
		out := append([]byte(nil), cubin...)
		return &Result{
			Data: out,
			Manifest: Manifest{
				Schema:           ManifestSchema,
				ArchFlags:        ehdr.Flags,
				Stripped:         false,
				OriginalBytes:    len(cubin),
				OutputBytes:      len(out),
				SavedBytes:       0,
				RemovedSections:  []string{},
				RetainedSections: retained,
				Kernels:          kernels,
			},
		}, nil
	}

	var phdrs []rawPhdr64
	if ehdr.Phnum > 0 {
		if ehdr.Phentsize != phdr64Size {
			return nil, ErrInvalidELF
		}
		phTableSize := uint64(ehdr.Phnum) * uint64(ehdr.Phentsize)
		if ehdr.Phoff > uint64(len(cubin)) || phTableSize > uint64(len(cubin))-ehdr.Phoff {
			return nil, ErrInvalidELF
		}
		phdrs = make([]rawPhdr64, ehdr.Phnum)
		phReader := bytes.NewReader(cubin[ehdr.Phoff : ehdr.Phoff+phTableSize])
		if err := binary.Read(phReader, binary.LittleEndian, phdrs); err != nil {
			return nil, fmt.Errorf("%w: %v", ErrInvalidELF, err)
		}
	}

	for i, s := range sections {
		if i == 0 || i == int(ehdr.Shstrndx) {
			continue
		}
		if ShouldStripSection(s.name) {
			s.strip = true
		}
	}
	for i, s := range sections {
		if i == 0 || s.strip {
			continue
		}
		st := elf.SectionType(s.hdr.Type)
		if (st == elf.SHT_RELA || st == elf.SHT_REL) && int(s.hdr.Info) < len(sections) && sections[s.hdr.Info].strip {
			s.strip = true
		}
	}

	oldToNew := make([]int, len(sections))
	for i := range oldToNew {
		oldToNew[i] = -1
	}
	kept := make([]*parsedSection, 0, len(sections))
	removedNames := make([]string, 0)
	retainedNames := make([]string, 0, len(sections))
	for i, s := range sections {
		if s.strip {
			removedNames = append(removedNames, s.name)
			continue
		}
		oldToNew[i] = len(kept)
		kept = append(kept, s)
		if s.name != "" {
			retainedNames = append(retainedNames, s.name)
		}
	}

	newShstrndx := oldToNew[ehdr.Shstrndx]
	if newShstrndx < 0 {
		return nil, ErrInvalidELF
	}

	var newShstr bytes.Buffer
	newShstr.WriteByte(0)
	nameOffsets := make([]uint32, len(kept))
	for i, s := range kept {
		if i == 0 {
			nameOffsets[i] = 0
			continue
		}
		nameOffsets[i] = uint32(newShstr.Len())
		newShstr.WriteString(s.name)
		newShstr.WriteByte(0)
	}
	newShstrBytes := newShstr.Bytes()

	rebuiltData := make([][]byte, len(kept))
	for i, s := range kept {
		switch {
		case i == 0:
			rebuiltData[i] = nil
		case i == newShstrndx:
			rebuiltData[i] = newShstrBytes
		case elf.SectionType(s.hdr.Type) == elf.SHT_SYMTAB:
			remapped, err := remapSymtab(s.data, oldToNew)
			if err != nil {
				return nil, err
			}
			rebuiltData[i] = remapped
		case elf.SectionType(s.hdr.Type) == elf.SHT_NOBITS:
			rebuiltData[i] = nil
		default:
			rebuiltData[i] = s.data
		}
	}

	newShdrs := make([]rawShdr64, len(kept))
	for i, s := range kept {
		hdr := s.hdr
		hdr.Name = nameOffsets[i]
		if i == newShstrndx {
			hdr.Size = uint64(len(newShstrBytes))
		}
		if hdr.Link > 0 && int(hdr.Link) < len(oldToNew) {
			if mapped := oldToNew[hdr.Link]; mapped >= 0 {
				hdr.Link = uint32(mapped)
			} else {
				hdr.Link = 0
			}
		}
		if shouldRemapShInfo(s, sections) && hdr.Info > 0 && int(hdr.Info) < len(oldToNew) {
			if mapped := oldToNew[hdr.Info]; mapped >= 0 {
				hdr.Info = uint32(mapped)
			} else {
				hdr.Info = 0
			}
		}
		newShdrs[i] = hdr
	}

	phdrSectionMap := make([][]int, len(phdrs))
	keptPhdrIndices := make([]int, 0, len(phdrs))
	for pi, ph := range phdrs {
		if elf.ProgType(ph.Type) == elf.PT_PHDR {
			keptPhdrIndices = append(keptPhdrIndices, pi)
			continue
		}
		var mapped []int
		for ki, s := range kept {
			if ki == 0 {
				continue
			}
			if sectionInPhdr(s, ph) {
				mapped = append(mapped, ki)
			}
		}
		if len(mapped) > 0 {
			phdrSectionMap[pi] = mapped
			keptPhdrIndices = append(keptPhdrIndices, pi)
		}
	}

	var out bytes.Buffer
	out.Grow(len(cubin))
	out.Write(make([]byte, ehdr64Size))

	newPhoff := uint64(0)
	if len(keptPhdrIndices) > 0 {
		newPhoff = uint64(ehdr64Size)
		out.Write(make([]byte, len(keptPhdrIndices)*phdr64Size))
	}

	for i := 1; i < len(kept); i++ {
		align := newShdrs[i].Addralign
		if align < 1 {
			align = 1
		}
		if elf.SectionType(newShdrs[i].Type) == elf.SHT_NOBITS {
			newShdrs[i].Offset = alignUp(uint64(out.Len()), align)
			continue
		}
		padTo(&out, align)
		newShdrs[i].Offset = uint64(out.Len())
		out.Write(rebuiltData[i])
		newShdrs[i].Size = uint64(len(rebuiltData[i]))
	}

	padTo(&out, 8)
	newShoff := uint64(out.Len())
	for _, sh := range newShdrs {
		if err := binary.Write(&out, binary.LittleEndian, sh); err != nil {
			return nil, err
		}
	}

	newPhdrs := make([]rawPhdr64, 0, len(keptPhdrIndices))
	for _, pi := range keptPhdrIndices {
		ph := phdrs[pi]
		if elf.ProgType(ph.Type) == elf.PT_PHDR {
			ph.Off = newPhoff
			ph.Filesz = uint64(len(keptPhdrIndices) * phdr64Size)
			ph.Memsz = ph.Filesz
			newPhdrs = append(newPhdrs, ph)
			continue
		}
		mapped := phdrSectionMap[pi]
		var minOff, maxFileEnd, maxMemEnd uint64
		first := true
		for _, ki := range mapped {
			sh := newShdrs[ki]
			off := sh.Offset
			fileEnd := off
			if elf.SectionType(sh.Type) != elf.SHT_NOBITS {
				fileEnd = off + sh.Size
			}
			memEnd := off + sh.Size
			if first {
				minOff = off
				maxFileEnd = fileEnd
				maxMemEnd = memEnd
				first = false
			} else {
				if off < minOff {
					minOff = off
				}
				if fileEnd > maxFileEnd {
					maxFileEnd = fileEnd
				}
				if memEnd > maxMemEnd {
					maxMemEnd = memEnd
				}
			}
		}
		ph.Off = minOff
		ph.Filesz = maxFileEnd - minOff
		if maxMemEnd-minOff > ph.Filesz {
			ph.Memsz = maxMemEnd - minOff
		} else {
			ph.Memsz = ph.Filesz
		}
		newPhdrs = append(newPhdrs, ph)
	}

	newEhdr := ehdr
	newEhdr.Phoff = newPhoff
	newEhdr.Phnum = uint16(len(newPhdrs))
	if newEhdr.Phnum == 0 {
		newEhdr.Phentsize = 0
	} else {
		newEhdr.Phentsize = phdr64Size
	}
	newEhdr.Shoff = newShoff
	newEhdr.Shnum = uint16(len(newShdrs))
	newEhdr.Shstrndx = uint16(newShstrndx)

	buf := out.Bytes()
	var ehdrBuf bytes.Buffer
	if err := binary.Write(&ehdrBuf, binary.LittleEndian, newEhdr); err != nil {
		return nil, err
	}
	copy(buf[:ehdr64Size], ehdrBuf.Bytes())

	if len(newPhdrs) > 0 {
		var phdrBuf bytes.Buffer
		for _, ph := range newPhdrs {
			if err := binary.Write(&phdrBuf, binary.LittleEndian, ph); err != nil {
				return nil, err
			}
		}
		copy(buf[newPhoff:newPhoff+uint64(len(newPhdrs)*phdr64Size)], phdrBuf.Bytes())
	}

	if err := verifyStripped(buf, kernels); err != nil {
		return nil, err
	}

	return &Result{
		Data: buf,
		Manifest: Manifest{
			Schema:           ManifestSchema,
			ArchFlags:        ehdr.Flags,
			Stripped:         true,
			OriginalBytes:    len(cubin),
			OutputBytes:      len(buf),
			SavedBytes:       len(cubin) - len(buf),
			RemovedSections:  removedNames,
			RetainedSections: retainedNames,
			Kernels:          kernels,
		},
	}, nil
}

func collectKernelDigests(sections []*parsedSection) []KernelDigest {
	var kernels []KernelDigest
	for _, s := range sections {
		if !strings.HasPrefix(s.name, ".text.") {
			continue
		}
		sum := sha256.Sum256(s.data)
		kernels = append(kernels, KernelDigest{
			Kernel:    strings.TrimPrefix(s.name, ".text."),
			Section:   s.name,
			SHA256:    hex.EncodeToString(sum[:]),
			SizeBytes: uint64(len(s.data)),
		})
	}
	sort.Slice(kernels, func(i, j int) bool {
		return kernels[i].Section < kernels[j].Section
	})
	return kernels
}

func verifyStripped(stripped []byte, expected []KernelDigest) error {
	f, err := elf.NewFile(bytes.NewReader(stripped))
	if err != nil {
		return fmt.Errorf("%w: elf parse: %v", ErrVerificationFailed, err)
	}
	defer f.Close()

	got := make(map[string]KernelDigest, len(expected))
	for _, sec := range f.Sections {
		if !strings.HasPrefix(sec.Name, ".text.") {
			continue
		}
		data, err := sec.Data()
		if err != nil {
			return fmt.Errorf("%w: read %s: %v", ErrVerificationFailed, sec.Name, err)
		}
		sum := sha256.Sum256(data)
		got[sec.Name] = KernelDigest{
			Kernel:    strings.TrimPrefix(sec.Name, ".text."),
			Section:   sec.Name,
			SHA256:    hex.EncodeToString(sum[:]),
			SizeBytes: uint64(len(data)),
		}
	}
	if len(got) != len(expected) {
		return fmt.Errorf("%w: kernel count mismatch (%d != %d)", ErrVerificationFailed, len(got), len(expected))
	}
	for _, exp := range expected {
		actual, ok := got[exp.Section]
		if !ok || actual.SHA256 != exp.SHA256 || actual.SizeBytes != exp.SizeBytes {
			return fmt.Errorf("%w: digest mismatch for %s", ErrVerificationFailed, exp.Section)
		}
	}
	return nil
}

func shouldRemapShInfo(s *parsedSection, all []*parsedSection) bool {
	st := elf.SectionType(s.hdr.Type)
	if st == elf.SHT_RELA || st == elf.SHT_REL || st == shtCUDAInfo {
		return true
	}
	if strings.HasPrefix(s.name, ".nv.constant") ||
		strings.HasPrefix(s.name, ".nv.shared.") ||
		strings.HasPrefix(s.name, ".nv.local.") {
		idx := int(s.hdr.Info)
		if idx > 0 && idx < len(all) && strings.HasPrefix(all[idx].name, ".text.") {
			return true
		}
	}
	return false
}

func remapSymtab(data []byte, oldToNew []int) ([]byte, error) {
	if len(data)%sym64Size != 0 {
		return nil, fmt.Errorf("%w: symtab size %d not a multiple of %d", ErrInvalidELF, len(data), sym64Size)
	}
	out := append([]byte(nil), data...)
	for off := 0; off < len(out); off += sym64Size {
		shndx := binary.LittleEndian.Uint16(out[off+6 : off+8])
		if shndx == uint16(elf.SHN_UNDEF) || shndx >= uint16(elf.SHN_LORESERVE) {
			continue
		}
		if int(shndx) < len(oldToNew) {
			mapped := oldToNew[shndx]
			if mapped >= 0 {
				binary.LittleEndian.PutUint16(out[off+6:off+8], uint16(mapped))
			} else {
				binary.LittleEndian.PutUint16(out[off+6:off+8], uint16(elf.SHN_UNDEF))
			}
		}
	}
	return out, nil
}

func sectionInPhdr(s *parsedSection, ph rawPhdr64) bool {
	if elf.SectionType(s.hdr.Type) == elf.SHT_NOBITS {
		if ph.Memsz == 0 {
			return false
		}
		return s.hdr.Offset >= ph.Off && s.hdr.Offset <= ph.Off+ph.Filesz && (s.hdr.Flags&uint64(elf.SHF_ALLOC)) != 0
	}
	if s.hdr.Size == 0 {
		return false
	}
	return s.hdr.Offset >= ph.Off && s.hdr.Offset+s.hdr.Size <= ph.Off+ph.Filesz
}

func readCString(table []byte, off uint32) (string, error) {
	if int(off) >= len(table) {
		return "", fmt.Errorf("%w: string offset %d out of bounds (%d)", ErrInvalidELF, off, len(table))
	}
	end := bytes.IndexByte(table[off:], 0)
	if end < 0 {
		return "", fmt.Errorf("%w: unterminated string at offset %d", ErrInvalidELF, off)
	}
	return string(table[off : int(off)+end]), nil
}

func alignUp(v, align uint64) uint64 {
	if align <= 1 {
		return v
	}
	rem := v % align
	if rem == 0 {
		return v
	}
	return v + (align - rem)
}

func padTo(buf *bytes.Buffer, align uint64) {
	if align <= 1 {
		return
	}
	cur := uint64(buf.Len())
	next := alignUp(cur, align)
	if next > cur {
		buf.Write(make([]byte, next-cur))
	}
}
