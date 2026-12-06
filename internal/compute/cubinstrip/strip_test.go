package cubinstrip

import (
	"bytes"
	"crypto/sha256"
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"testing"
)

type synthSection struct {
	name      string
	typ       elf.SectionType
	flags     elf.SectionFlag
	addralign uint64
	entsize   uint64
	linkName  string
	infoName  string
	rawInfo   uint32
	data      []byte
}

func encodeNVInfoSVal(attr uint8, payload []byte) []byte {
	var b bytes.Buffer
	b.WriteByte(EIFmtSVal)
	b.WriteByte(attr)
	var sz [2]byte
	binary.LittleEndian.PutUint16(sz[:], uint16(len(payload)))
	b.Write(sz[:])
	b.Write(payload)
	return b.Bytes()
}

func encodeNVInfoHVal(attr uint8, val uint16) []byte {
	var b [4]byte
	b[0] = EIFmtHVal
	b[1] = attr
	binary.LittleEndian.PutUint16(b[2:4], val)
	return b[:]
}

func buildSyntheticCubin(t *testing.T, includeOptional bool) ([]byte, map[string][]byte) {
	t.Helper()

	kernelA := bytes.Repeat([]byte{0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef}, 16)
	kernelB := bytes.Repeat([]byte{0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10}, 24)
	constA := make([]byte, 384)
	constA[0] = 0x42
	noteData := []byte("NVIDIA-CUBIN-NOTE\x00\x00\x00")

	var globalInfo bytes.Buffer
	regCountPayload := make([]byte, 8)
	binary.LittleEndian.PutUint32(regCountPayload[0:4], 1)
	binary.LittleEndian.PutUint32(regCountPayload[4:8], 32)
	globalInfo.Write(encodeNVInfoSVal(EIAttrRegCount, regCountPayload))

	var kernelAInfo bytes.Buffer
	kernelAInfo.Write(encodeNVInfoSVal(EIAttrParamCBank, []byte{0x00, 0x00, 0x00, 0x00, 0x60, 0x01, 0x20, 0x00}))
	kernelAInfo.Write(encodeNVInfoSVal(EIAttrKParamInfo, []byte{0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00}))
	kernelAInfo.Write(encodeNVInfoHVal(EIAttrRegCount, 32))

	var strtab bytes.Buffer
	strtab.WriteByte(0)
	symANameOff := uint32(strtab.Len())
	strtab.WriteString("vec_add")
	strtab.WriteByte(0)
	symBNameOff := uint32(strtab.Len())
	strtab.WriteString("gemm_sm120")
	strtab.WriteByte(0)
	symMercNameOff := uint32(strtab.Len())
	strtab.WriteString(".nv.merc.text.vec_add")
	strtab.WriteByte(0)

	specs := []synthSection{
		{name: ".shstrtab", typ: elf.SHT_STRTAB, addralign: 1},
		{name: ".strtab", typ: elf.SHT_STRTAB, addralign: 1, data: strtab.Bytes()},
		{name: ".symtab", typ: elf.SHT_SYMTAB, addralign: 8, entsize: sym64Size, linkName: ".strtab", rawInfo: 1},
		{name: ".note.nv.cuinfo", typ: elf.SHT_NOTE, addralign: 4, data: noteData},
		{name: ".nv.info", typ: shtCUDAInfo, addralign: 4, linkName: ".symtab", data: globalInfo.Bytes()},
		{name: ".nv.info.vec_add", typ: shtCUDAInfo, addralign: 4, linkName: ".symtab", infoName: ".text.vec_add", data: kernelAInfo.Bytes()},
		{name: ".nv.constant0.vec_add", typ: elf.SHT_PROGBITS, flags: elf.SHF_ALLOC, addralign: 4, infoName: ".text.vec_add", data: constA},
		{name: ".text.vec_add", typ: elf.SHT_PROGBITS, flags: elf.SHF_ALLOC | elf.SHF_EXECINSTR, addralign: 128, linkName: ".symtab", rawInfo: 32 << 24, data: kernelA},
		{name: ".text.gemm_sm120", typ: elf.SHT_PROGBITS, flags: elf.SHF_ALLOC | elf.SHF_EXECINSTR, addralign: 128, linkName: ".symtab", rawInfo: 64 << 24, data: kernelB},
	}

	if includeOptional {
		specs = append(specs,
			synthSection{name: ".nv.merc.text.vec_add", typ: elf.SHT_PROGBITS, addralign: 16, data: bytes.Repeat([]byte{0xaa}, 4096)},
			synthSection{name: ".nv.capmerc.text.vec_add", typ: elf.SHT_PROGBITS, addralign: 16, data: bytes.Repeat([]byte{0xbb}, 2048)},
			synthSection{name: ".debug_frame", typ: elf.SHT_PROGBITS, addralign: 8, data: bytes.Repeat([]byte{0xcc}, 1024)},
			synthSection{name: ".rela.debug_frame", typ: elf.SHT_RELA, addralign: 8, entsize: 24, linkName: ".symtab", infoName: ".debug_frame", data: make([]byte, 48)},
			synthSection{name: ".nv.callgraph", typ: elf.SHT_PROGBITS, addralign: 4, data: bytes.Repeat([]byte{0xdd}, 512)},
		)
	}

	indexByName := make(map[string]int, len(specs))
	for i, sp := range specs {
		indexByName[sp.name] = i + 1
	}

	var symtab bytes.Buffer
	writeSym := func(name uint32, info uint8, shndx uint16, size uint64) {
		var b [sym64Size]byte
		binary.LittleEndian.PutUint32(b[0:4], name)
		b[4] = info
		binary.LittleEndian.PutUint16(b[6:8], shndx)
		binary.LittleEndian.PutUint64(b[16:24], size)
		symtab.Write(b[:])
	}
	writeSym(0, 0, 0, 0)
	writeSym(symANameOff, elf.ST_INFO(elf.STB_GLOBAL, elf.STT_FUNC), uint16(indexByName[".text.vec_add"]), uint64(len(kernelA)))
	writeSym(symBNameOff, elf.ST_INFO(elf.STB_GLOBAL, elf.STT_FUNC), uint16(indexByName[".text.gemm_sm120"]), uint64(len(kernelB)))
	if includeOptional {
		writeSym(symMercNameOff, elf.ST_INFO(elf.STB_LOCAL, elf.STT_SECTION), uint16(indexByName[".nv.merc.text.vec_add"]), 4096)
	}
	for i := range specs {
		if specs[i].name == ".symtab" {
			specs[i].data = symtab.Bytes()
		}
	}

	var shstr bytes.Buffer
	shstr.WriteByte(0)
	nameOffs := make([]uint32, len(specs))
	for i, sp := range specs {
		nameOffs[i] = uint32(shstr.Len())
		shstr.WriteString(sp.name)
		shstr.WriteByte(0)
	}
	specs[0].data = shstr.Bytes()

	shdrs := make([]rawShdr64, len(specs)+1)
	var out bytes.Buffer
	out.Write(make([]byte, ehdr64Size))
	phoff := uint64(ehdr64Size)
	const phCount = 2
	out.Write(make([]byte, phCount*phdr64Size))

	for i, sp := range specs {
		padTo(&out, sp.addralign)
		off := uint64(out.Len())
		out.Write(sp.data)
		sh := rawShdr64{
			Name:      nameOffs[i],
			Type:      uint32(sp.typ),
			Flags:     uint64(sp.flags),
			Offset:    off,
			Size:      uint64(len(sp.data)),
			Addralign: sp.addralign,
			Entsize:   sp.entsize,
			Info:      sp.rawInfo,
		}
		if sp.linkName != "" {
			sh.Link = uint32(indexByName[sp.linkName])
		}
		if sp.infoName != "" {
			sh.Info = uint32(indexByName[sp.infoName])
		}
		shdrs[i+1] = sh
	}

	padTo(&out, 8)
	shoff := uint64(out.Len())
	for _, sh := range shdrs {
		if err := binary.Write(&out, binary.LittleEndian, sh); err != nil {
			t.Fatalf("write shdr: %v", err)
		}
	}

	constSh := shdrs[indexByName[".nv.constant0.vec_add"]]
	lastTextSh := shdrs[indexByName[".text.gemm_sm120"]]
	loadFilesz := (lastTextSh.Offset + lastTextSh.Size) - constSh.Offset

	phdrs := []rawPhdr64{
		{
			Type:   uint32(elf.PT_PHDR),
			Flags:  uint32(elf.PF_R),
			Off:    phoff,
			Filesz: phCount * phdr64Size,
			Memsz:  phCount * phdr64Size,
			Align:  8,
		},
		{
			Type:   uint32(elf.PT_LOAD),
			Flags:  uint32(elf.PF_R | elf.PF_X),
			Off:    constSh.Offset,
			Filesz: loadFilesz,
			Memsz:  loadFilesz,
			Align:  128,
		},
	}

	ehdr := rawEhdr64{
		Ident:     [16]byte{0x7f, 'E', 'L', 'F', byte(elf.ELFCLASS64), byte(elf.ELFDATA2LSB), byte(elf.EV_CURRENT), 0x33},
		Type:      uint16(elf.ET_EXEC),
		Machine:   uint16(emCUDA),
		Version:   uint32(elf.EV_CURRENT),
		Phoff:     phoff,
		Shoff:     shoff,
		Flags:     0x00780078,
		Ehsize:    ehdr64Size,
		Phentsize: phdr64Size,
		Phnum:     phCount,
		Shentsize: shdr64Size,
		Shnum:     uint16(len(shdrs)),
		Shstrndx:  uint16(indexByName[".shstrtab"]),
	}

	buf := out.Bytes()
	var ehdrBuf bytes.Buffer
	if err := binary.Write(&ehdrBuf, binary.LittleEndian, ehdr); err != nil {
		t.Fatalf("write ehdr: %v", err)
	}
	copy(buf[:ehdr64Size], ehdrBuf.Bytes())

	var phdrBuf bytes.Buffer
	for _, ph := range phdrs {
		if err := binary.Write(&phdrBuf, binary.LittleEndian, ph); err != nil {
			t.Fatalf("write phdr: %v", err)
		}
	}
	copy(buf[phoff:phoff+uint64(phCount*phdr64Size)], phdrBuf.Bytes())

	return buf, map[string][]byte{
		".text.vec_add":    kernelA,
		".text.gemm_sm120": kernelB,
	}
}

func TestStripRemovesOptionalSectionsAndPreservesTextBitIdentically(t *testing.T) {
	orig, expectedText := buildSyntheticCubin(t, true)

	res, err := Strip(orig)
	if err != nil {
		t.Fatalf("Strip failed: %v", err)
	}

	if !res.Manifest.Stripped {
		t.Fatalf("expected Stripped=true")
	}
	if res.Manifest.OutputBytes >= res.Manifest.OriginalBytes {
		t.Fatalf("expected size reduction: orig=%d out=%d", res.Manifest.OriginalBytes, res.Manifest.OutputBytes)
	}
	if res.Manifest.SavedBytes != res.Manifest.OriginalBytes-res.Manifest.OutputBytes {
		t.Fatalf("SavedBytes mismatch: %d", res.Manifest.SavedBytes)
	}
	if res.Manifest.SavedBytes < 7000 {
		t.Fatalf("expected at least 7000 bytes saved from mercury/debug/callgraph sections, got %d", res.Manifest.SavedBytes)
	}

	f, err := elf.NewFile(bytes.NewReader(res.Data))
	if err != nil {
		t.Fatalf("stripped cubin is not valid ELF-64: %v", err)
	}
	defer f.Close()

	forbidden := []string{
		".nv.merc.text.vec_add",
		".nv.capmerc.text.vec_add",
		".debug_frame",
		".rela.debug_frame",
		".nv.callgraph",
	}
	for _, name := range forbidden {
		if sec := f.Section(name); sec != nil {
			t.Fatalf("stripped cubin still contains %s", name)
		}
	}

	required := []string{
		".shstrtab",
		".strtab",
		".symtab",
		".note.nv.cuinfo",
		".nv.info",
		".nv.info.vec_add",
		".nv.constant0.vec_add",
		".text.vec_add",
		".text.gemm_sm120",
	}
	for _, name := range required {
		if sec := f.Section(name); sec == nil {
			t.Fatalf("stripped cubin missing required section %s", name)
		}
	}

	for name, wantBytes := range expectedText {
		sec := f.Section(name)
		gotBytes, err := sec.Data()
		if err != nil {
			t.Fatalf("read %s: %v", name, err)
		}
		if !bytes.Equal(gotBytes, wantBytes) {
			t.Fatalf("section %s bytes modified", name)
		}
		if sec.Offset%sec.Addralign != 0 {
			t.Fatalf("section %s offset %d not aligned to %d", name, sec.Offset, sec.Addralign)
		}
	}

	vecSec := f.Section(".text.vec_add")
	if vecSec.Info != 32<<24 {
		t.Fatalf("expected .text.vec_add sh_info register count preserved (0x%x), got 0x%x", 32<<24, vecSec.Info)
	}

	infoSec := f.Section(".nv.info.vec_add")
	if int(infoSec.Info) >= len(f.Sections) || f.Sections[infoSec.Info].Name != ".text.vec_add" {
		t.Fatalf("expected .nv.info.vec_add sh_info to point to .text.vec_add, got index %d", infoSec.Info)
	}
	infoBytes, err := infoSec.Data()
	if err != nil {
		t.Fatalf("read .nv.info.vec_add: %v", err)
	}
	attrs, err := ParseNVInfoAttrs(infoBytes)
	if err != nil {
		t.Fatalf("ParseNVInfoAttrs: %v", err)
	}
	if len(attrs) != 3 || attrs[0].Attr != EIAttrParamCBank || attrs[1].Attr != EIAttrKParamInfo || attrs[2].Attr != EIAttrRegCount {
		t.Fatalf("unexpected .nv.info.vec_add attrs: %+v", attrs)
	}

	syms, err := f.Symbols()
	if err != nil {
		t.Fatalf("read symbols: %v", err)
	}
	foundVec := false
	foundGemm := false
	for _, sym := range syms {
		if sym.Name == "vec_add" {
			foundVec = true
			if f.Sections[sym.Section].Name != ".text.vec_add" {
				t.Fatalf("vec_add symbol points to %s", f.Sections[sym.Section].Name)
			}
		}
		if sym.Name == "gemm_sm120" {
			foundGemm = true
			if f.Sections[sym.Section].Name != ".text.gemm_sm120" {
				t.Fatalf("gemm_sm120 symbol points to %s", f.Sections[sym.Section].Name)
			}
		}
		if sym.Name == ".nv.merc.text.vec_add" && sym.Section != elf.SHN_UNDEF {
			t.Fatalf("stripped section symbol should be SHN_UNDEF, got %d", sym.Section)
		}
	}
	if !foundVec || !foundGemm {
		t.Fatalf("missing kernel symbols: vec=%v gemm=%v", foundVec, foundGemm)
	}

	for _, prog := range f.Progs {
		if prog.Off+prog.Filesz > uint64(len(res.Data)) {
			t.Fatalf("program header out of bounds: off=%d filesz=%d total=%d", prog.Off, prog.Filesz, len(res.Data))
		}
	}
}

func TestDeterministicManifestJSON(t *testing.T) {
	orig, expectedText := buildSyntheticCubin(t, true)

	res1, err := Strip(orig)
	if err != nil {
		t.Fatalf("Strip 1: %v", err)
	}
	res2, err := Strip(orig)
	if err != nil {
		t.Fatalf("Strip 2: %v", err)
	}

	j1, err := MarshalManifestJSON(&res1.Manifest)
	if err != nil {
		t.Fatalf("MarshalManifestJSON 1: %v", err)
	}
	j2, err := MarshalManifestJSON(&res2.Manifest)
	if err != nil {
		t.Fatalf("MarshalManifestJSON 2: %v", err)
	}
	if !bytes.Equal(j1, j2) {
		t.Fatalf("manifest JSON is not deterministic")
	}

	var decoded Manifest
	if err := json.Unmarshal(j1, &decoded); err != nil {
		t.Fatalf("unmarshal manifest: %v", err)
	}
	if len(decoded.Kernels) != 2 {
		t.Fatalf("expected 2 kernels, got %d", len(decoded.Kernels))
	}
	if decoded.Kernels[0].Kernel != "gemm_sm120" || decoded.Kernels[1].Kernel != "vec_add" {
		t.Fatalf("kernels not sorted deterministically: %+v", decoded.Kernels)
	}
	for _, k := range decoded.Kernels {
		sum := sha256.Sum256(expectedText[k.Section])
		wantHex := hex.EncodeToString(sum[:])
		if k.SHA256 != wantHex {
			t.Fatalf("digest mismatch for %s: got %s want %s", k.Section, k.SHA256, wantHex)
		}
		if k.SizeBytes != uint64(len(expectedText[k.Section])) {
			t.Fatalf("size mismatch for %s: got %d want %d", k.Section, k.SizeBytes, len(expectedText[k.Section]))
		}
	}
}

func TestOptInDefaultPreservesBytesAndEmitsManifest(t *testing.T) {
	orig, _ := buildSyntheticCubin(t, true)

	res, err := Process(orig, Options{Strip: false})
	if err != nil {
		t.Fatalf("Process opt-out failed: %v", err)
	}
	if res.Manifest.Stripped {
		t.Fatalf("expected Stripped=false when Strip option is false")
	}
	if res.Manifest.SavedBytes != 0 {
		t.Fatalf("expected SavedBytes=0, got %d", res.Manifest.SavedBytes)
	}
	if !bytes.Equal(res.Data, orig) {
		t.Fatalf("expected original bytes preserved when Strip=false")
	}
	if len(res.Manifest.Kernels) != 2 {
		t.Fatalf("expected 2 kernel digests, got %d", len(res.Manifest.Kernels))
	}
}

func TestRejectsFatbinPTXAndNonCUDA(t *testing.T) {
	t.Run("empty", func(t *testing.T) {
		if _, err := Strip(nil); !errors.Is(err, ErrEmptyInput) {
			t.Fatalf("got %v, want ErrEmptyInput", err)
		}
	})

	t.Run("fatbin", func(t *testing.T) {
		var fatbin [64]byte
		binary.LittleEndian.PutUint32(fatbin[:4], fatbinMagicNew)
		if _, err := Strip(fatbin[:]); !errors.Is(err, ErrFatbinNotSupported) {
			t.Fatalf("got %v, want ErrFatbinNotSupported", err)
		}
	})

	t.Run("ptx_text", func(t *testing.T) {
		ptx := []byte(".version 8.5\n.target sm_120\n.visible .entry noop() { ret; }\n")
		if _, err := Strip(ptx); !errors.Is(err, ErrNotELF64Cubin) {
			t.Fatalf("got %v, want ErrNotELF64Cubin", err)
		}
	})

	t.Run("non_cuda_elf", func(t *testing.T) {
		cubin, _ := buildSyntheticCubin(t, false)
		binary.LittleEndian.PutUint16(cubin[18:20], uint16(elf.EM_X86_64))
		if _, err := Strip(cubin); !errors.Is(err, ErrNotCUDACubin) {
			t.Fatalf("got %v, want ErrNotCUDACubin", err)
		}
	})
}
