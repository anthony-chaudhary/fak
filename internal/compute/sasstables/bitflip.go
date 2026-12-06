package sasstables

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
)

const (
	SchemaVersion = "fak.sasstables/v1"

	ParamBasePreBlackwell uint32 = 0x160
	ParamBaseBlackwell    uint32 = 0x380

	SMemBasePreBlackwell uint32 = 0x0
	SMemBaseBlackwell    uint32 = 0x400

	UniformDescOffsetBlackwell uint32 = 0x358

	ControlLoBit uint8 = 105
	ControlWidth uint8 = 23
)

var (
	ErrNilOracle       = errors.New("sasstables: nil disasm oracle")
	ErrInvalidBitRange = errors.New("sasstables: invalid bit range")
	ErrUnknownArch     = errors.New("sasstables: unknown sm architecture")
)

type FieldKind string

const (
	FieldNone    FieldKind = ""
	FieldOpcode  FieldKind = "opcode"
	FieldDst     FieldKind = "dst"
	FieldSrc0    FieldKind = "src0"
	FieldSrc1    FieldKind = "src1"
	FieldSrc2    FieldKind = "src2"
	FieldPred    FieldKind = "pred"
	FieldPredNeg FieldKind = "pred_neg"
	FieldImm     FieldKind = "imm"
	FieldWidth   FieldKind = "width"
	FieldNeg     FieldKind = "neg"
	FieldAbs     FieldKind = "abs"
	FieldControl FieldKind = "control"
)

type Word128 struct {
	Lo uint64
	Hi uint64
}

func (w Word128) Bit(idx uint) bool {
	if idx >= 128 {
		return false
	}
	if idx < 64 {
		return ((w.Lo >> idx) & 1) != 0
	}
	return ((w.Hi >> (idx - 64)) & 1) != 0
}

func (w Word128) FlipBit(idx uint) Word128 {
	if idx >= 128 {
		return w
	}
	if idx < 64 {
		w.Lo ^= uint64(1) << idx
		return w
	}
	w.Hi ^= uint64(1) << (idx - 64)
	return w
}

func (w Word128) XOR(o Word128) Word128 {
	return Word128{Lo: w.Lo ^ o.Lo, Hi: w.Hi ^ o.Hi}
}

func (w Word128) Bytes() [16]byte {
	var b [16]byte
	binary.LittleEndian.PutUint64(b[0:8], w.Lo)
	binary.LittleEndian.PutUint64(b[8:16], w.Hi)
	return b
}

func (w Word128) GetField(r BitRange) uint64 {
	if r.Width == 0 || r.Width > 64 || uint(r.LoBit)+uint(r.Width) > 128 {
		return 0
	}
	loBit := uint(r.LoBit)
	width := uint(r.Width)
	var mask uint64
	if width == 64 {
		mask = ^uint64(0)
	} else {
		mask = (uint64(1) << width) - 1
	}
	if loBit >= 64 {
		return (w.Hi >> (loBit - 64)) & mask
	}
	loAvail := 64 - loBit
	if width <= loAvail {
		return (w.Lo >> loBit) & mask
	}
	loPart := w.Lo >> loBit
	hiPart := w.Hi << loAvail
	return (loPart | hiPart) & mask
}

func (w Word128) SetField(r BitRange, val uint64) Word128 {
	if r.Width == 0 || r.Width > 64 || uint(r.LoBit)+uint(r.Width) > 128 {
		return w
	}
	loBit := uint(r.LoBit)
	width := uint(r.Width)
	var mask uint64
	if width == 64 {
		mask = ^uint64(0)
	} else {
		mask = (uint64(1) << width) - 1
	}
	v := val & mask
	if loBit >= 64 {
		shift := loBit - 64
		hiMask := mask << shift
		w.Hi = (w.Hi & ^hiMask) | ((v << shift) & hiMask)
		return w
	}
	loWidth := min(width, 64-loBit)
	var loMask uint64
	if loWidth == 64 {
		loMask = ^uint64(0)
	} else {
		loMask = ((uint64(1) << loWidth) - 1) << loBit
	}
	w.Lo = (w.Lo & ^loMask) | ((v << loBit) & loMask)
	if width > loWidth {
		rem := width - loWidth
		hiMask := (uint64(1) << rem) - 1
		w.Hi = (w.Hi & ^hiMask) | ((v >> loWidth) & hiMask)
	}
	return w
}

type BitRange struct {
	Name   string
	Kind   FieldKind
	LoBit  uint8
	Width  uint8
	Signed bool
	Shift  uint8
}

func (r BitRange) Validate() error {
	if r.Width == 0 || r.Width > 64 || uint(r.LoBit)+uint(r.Width) > 128 {
		return fmt.Errorf("%w: %s [%d:+%d]", ErrInvalidBitRange, r.Name, r.LoBit, r.Width)
	}
	return nil
}

func (r BitRange) Mask() Word128 {
	return (Word128{}).SetField(r, ^uint64(0))
}

type OpTemplate struct {
	Name             string
	Mnemonic         string
	PTXSeed          string
	Base             Word128
	Fields           []BitRange
	ProvenanceSHA256 string
}

func (t OpTemplate) FieldByKind(kind FieldKind) (BitRange, bool) {
	for _, f := range t.Fields {
		if f.Kind == kind {
			return f, true
		}
	}
	return BitRange{}, false
}

func (t OpTemplate) ComputeProvenance() string {
	h := sha256.New()
	_, _ = fmt.Fprintf(h, "%s|%s|%016x|%016x|", t.Name, t.Mnemonic, t.Base.Lo, t.Base.Hi)
	for _, f := range t.Fields {
		_, _ = fmt.Fprintf(h, "%s:%s:%d:%d:%t:%d;", f.Name, f.Kind, f.LoBit, f.Width, f.Signed, f.Shift)
	}
	return hex.EncodeToString(h.Sum(nil))
}

type SMArchTable struct {
	SchemaVersion     string
	Arch              string
	Major             int
	Minor             int
	ParamBase         uint32
	SMemBase          uint32
	UniformDescOffset uint32
	HasTMEM           bool
	HasTCGen05        bool
	MMAKind           string
	ControlLoBit      uint8
	ControlWidth      uint8
	Templates         []OpTemplate
	ProvenanceSHA256  string
}

func (t SMArchTable) Lookup(name string) (OpTemplate, bool) {
	for _, tmpl := range t.Templates {
		if tmpl.Name == name {
			return tmpl, true
		}
	}
	return OpTemplate{}, false
}

func (t SMArchTable) ComputeProvenance() string {
	h := sha256.New()
	_, _ = fmt.Fprintf(
		h,
		"%s|%s|%d.%d|param=0x%x|smem=0x%x|udesc=0x%x|tmem=%t|tcgen05=%t|mma=%s|ctrl=%d:%d|",
		t.SchemaVersion,
		t.Arch,
		t.Major,
		t.Minor,
		t.ParamBase,
		t.SMemBase,
		t.UniformDescOffset,
		t.HasTMEM,
		t.HasTCGen05,
		t.MMAKind,
		t.ControlLoBit,
		t.ControlWidth,
	)
	for _, tmpl := range t.Templates {
		_, _ = fmt.Fprintf(h, "%s=%s;", tmpl.Name, tmpl.ComputeProvenance())
	}
	return hex.EncodeToString(h.Sum(nil))
}

type SeedOp struct {
	Name     string
	Mnemonic string
	Category string
	PTXSeed  string
}

var seedVocabulary = []SeedOp{
	{Name: "LDC.32", Mnemonic: "LDC", Category: "const", PTXSeed: "ld.param.u32 %r1, [p0];"},
	{Name: "LDC.64", Mnemonic: "LDC.64", Category: "const", PTXSeed: "ld.param.u64 %rd1, [p0];"},
	{Name: "LDCU.64", Mnemonic: "LDCU.64", Category: "const", PTXSeed: "ld.param.u64 %rd1, [p0];"},
	{Name: "S2R", Mnemonic: "S2R", Category: "special", PTXSeed: "mov.u32 %r1, %tid.x;"},
	{Name: "MOV", Mnemonic: "MOV", Category: "move", PTXSeed: "mov.b32 %r1, %r2;"},
	{Name: "IMAD", Mnemonic: "IMAD", Category: "int", PTXSeed: "mad.lo.s32 %r1, %r2, %r3, %r4;"},
	{Name: "IMAD.WIDE", Mnemonic: "IMAD.WIDE", Category: "int", PTXSeed: "mad.wide.u32 %rd1, %r2, %r3, %rd4;"},
	{Name: "IADD3", Mnemonic: "IADD3", Category: "int", PTXSeed: "add.s32 %r1, %r2, %r3;"},
	{Name: "ISETP", Mnemonic: "ISETP", Category: "pred", PTXSeed: "setp.lt.s32 %p1, %r2, %r3;"},
	{Name: "LOP3", Mnemonic: "LOP3.LUT", Category: "int", PTXSeed: "lop3.b32 %r1, %r2, %r3, %r4, 0x96;"},
	{Name: "SHF", Mnemonic: "SHF", Category: "int", PTXSeed: "shf.l.wrap.b32 %r1, %r2, %r3, %r4;"},
	{Name: "SEL", Mnemonic: "SEL", Category: "pred", PTXSeed: "selp.b32 %r1, %r2, %r3, %p1;"},
	{Name: "FADD", Mnemonic: "FADD", Category: "fp32", PTXSeed: "add.f32 %f1, %f2, %f3;"},
	{Name: "FMUL", Mnemonic: "FMUL", Category: "fp32", PTXSeed: "mul.f32 %f1, %f2, %f3;"},
	{Name: "FFMA", Mnemonic: "FFMA", Category: "fp32", PTXSeed: "fma.rn.f32 %f1, %f2, %f3, %f4;"},
	{Name: "FMNMX", Mnemonic: "FMNMX", Category: "fp32", PTXSeed: "max.f32 %f1, %f2, %f3;"},
	{Name: "FSETP", Mnemonic: "FSETP", Category: "pred", PTXSeed: "setp.gt.f32 %p1, %f2, %f3;"},
	{Name: "MUFU", Mnemonic: "MUFU.RCP", Category: "sfu", PTXSeed: "rcp.approx.f32 %f1, %f2;"},
	{Name: "I2F", Mnemonic: "I2F", Category: "cvt", PTXSeed: "cvt.rn.f32.s32 %f1, %r2;"},
	{Name: "F2I", Mnemonic: "F2I", Category: "cvt", PTXSeed: "cvt.rzi.s32.f32 %r1, %f2;"},
	{Name: "LDG.E", Mnemonic: "LDG.E", Category: "mem", PTXSeed: "ld.global.f32 %f1, [%rd2];"},
	{Name: "LDG.E.128", Mnemonic: "LDG.E.128", Category: "mem", PTXSeed: "ld.global.v4.f32 {%f1,%f2,%f3,%f4}, [%rd2];"},
	{Name: "STG.E", Mnemonic: "STG.E", Category: "mem", PTXSeed: "st.global.f32 [%rd2], %f1;"},
	{Name: "STG.E.128", Mnemonic: "STG.E.128", Category: "mem", PTXSeed: "st.global.v4.f32 [%rd2], {%f1,%f2,%f3,%f4};"},
	{Name: "BSSY", Mnemonic: "BSSY", Category: "ctrl", PTXSeed: "bra L_join;"},
	{Name: "BRA", Mnemonic: "BRA", Category: "ctrl", PTXSeed: "@%p1 bra L_target;"},
	{Name: "BSYNC", Mnemonic: "BSYNC", Category: "ctrl", PTXSeed: "L_join:"},
	{Name: "EXIT", Mnemonic: "EXIT", Category: "ctrl", PTXSeed: "ret;"},
}

func SeedVocabulary() []SeedOp {
	out := make([]SeedOp, len(seedVocabulary))
	copy(out, seedVocabulary)
	return out
}

type DisasmResult struct {
	Text      string
	Mnemonic  string
	Predicate string
	Dst       string
	Srcs      []string
	Modifiers []string
	Imm       string
	Valid     bool
}

type DisasmOracle interface {
	Disassemble(ctx context.Context, arch string, word Word128) (DisasmResult, error)
}

type BitFlipObservation struct {
	BitIndex    uint8
	Word        Word128
	Result      DisasmResult
	ChangedKind FieldKind
}

func ProbeBitFlips(ctx context.Context, oracle DisasmOracle, arch string, base Word128, workers int) ([]BitFlipObservation, error) {
	if oracle == nil {
		return nil, ErrNilOracle
	}
	baseRes, err := oracle.Disassemble(ctx, arch, base)
	if err != nil {
		return nil, fmt.Errorf("sasstables: baseline disasm failed: %w", err)
	}
	if workers <= 0 {
		workers = 1
	}
	if workers > 128 {
		workers = 128
	}

	obs := make([]BitFlipObservation, 128)
	var (
		wg       sync.WaitGroup
		mu       sync.Mutex
		firstErr error
	)

	jobs := make(chan uint8, 128)
	for b := range uint8(128) {
		jobs <- b
	}
	close(jobs)

	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for bit := range jobs {
				if err := ctx.Err(); err != nil {
					mu.Lock()
					if firstErr == nil {
						firstErr = err
					}
					mu.Unlock()
					return
				}
				flipped := base.FlipBit(uint(bit))
				res, derr := oracle.Disassemble(ctx, arch, flipped)
				if derr != nil {
					mu.Lock()
					if firstErr == nil {
						firstErr = fmt.Errorf("sasstables: disasm bit %d: %w", bit, derr)
					}
					mu.Unlock()
					return
				}
				obs[bit] = BitFlipObservation{
					BitIndex:    bit,
					Word:        flipped,
					Result:      res,
					ChangedKind: classifyBitDelta(bit, baseRes, res),
				}
			}
		}()
	}
	wg.Wait()
	if firstErr != nil {
		return nil, firstErr
	}
	return obs, nil
}

func classifyBitDelta(bit uint8, base, flipped DisasmResult) FieldKind {
	if !flipped.Valid || flipped.Mnemonic != base.Mnemonic {
		return FieldOpcode
	}
	if flipped.Predicate != base.Predicate {
		if strings.TrimPrefix(flipped.Predicate, "!") == strings.TrimPrefix(base.Predicate, "!") {
			return FieldPredNeg
		}
		return FieldPred
	}
	if flipped.Dst != base.Dst {
		return FieldDst
	}
	if len(flipped.Srcs) == len(base.Srcs) {
		for i := range base.Srcs {
			if flipped.Srcs[i] != base.Srcs[i] {
				if isNegationToggle(base.Srcs[i], flipped.Srcs[i]) {
					return FieldNeg
				}
				if isAbsToggle(base.Srcs[i], flipped.Srcs[i]) {
					return FieldAbs
				}
				switch i {
				case 0:
					return FieldSrc0
				case 1:
					return FieldSrc1
				default:
					return FieldSrc2
				}
			}
		}
	} else {
		return FieldOpcode
	}
	if flipped.Imm != base.Imm {
		return FieldImm
	}
	if !slices.Equal(flipped.Modifiers, base.Modifiers) {
		return FieldWidth
	}
	if bit >= ControlLoBit {
		return FieldControl
	}
	return FieldNone
}

func isNegationToggle(a, b string) bool {
	return strings.TrimPrefix(a, "-") == strings.TrimPrefix(b, "-") && a != b
}

func isAbsToggle(a, b string) bool {
	strip := func(s string) string {
		s = strings.TrimPrefix(s, "-")
		return strings.Trim(s, "|")
	}
	return strip(a) == strip(b) && (strings.Contains(a, "|") != strings.Contains(b, "|"))
}

func InferBitRanges(obs []BitFlipObservation) []BitRange {
	sorted := make([]BitFlipObservation, len(obs))
	copy(sorted, obs)
	slices.SortFunc(sorted, func(a, b BitFlipObservation) int {
		return int(a.BitIndex) - int(b.BitIndex)
	})

	var ranges []BitRange
	counts := make(map[FieldKind]int)

	for i := 0; i < len(sorted); {
		kind := sorted[i].ChangedKind
		if kind == FieldNone {
			i++
			continue
		}
		start := sorted[i].BitIndex
		end := start
		j := i + 1
		for j < len(sorted) && sorted[j].ChangedKind == kind && sorted[j].BitIndex == end+1 {
			end = sorted[j].BitIndex
			j++
		}
		idx := counts[kind]
		counts[kind] = idx + 1
		name := string(kind)
		if idx > 0 {
			name = fmt.Sprintf("%s_%d", kind, idx)
		}
		ranges = append(ranges, BitRange{
			Name:  name,
			Kind:  kind,
			LoBit: start,
			Width: end - start + 1,
		})
		i = j
	}
	return ranges
}

func ProbeOpTemplate(ctx context.Context, oracle DisasmOracle, arch string, seed SeedOp, base Word128, workers int) (OpTemplate, error) {
	obs, err := ProbeBitFlips(ctx, oracle, arch, base, workers)
	if err != nil {
		return OpTemplate{}, err
	}
	tmpl := OpTemplate{
		Name:     seed.Name,
		Mnemonic: seed.Mnemonic,
		PTXSeed:  seed.PTXSeed,
		Base:     base,
		Fields:   InferBitRanges(obs),
	}
	tmpl.ProvenanceSHA256 = tmpl.ComputeProvenance()
	return tmpl, nil
}

func standardALUFields() []BitRange {
	return []BitRange{
		{Name: "opcode", Kind: FieldOpcode, LoBit: 0, Width: 12},
		{Name: "pred", Kind: FieldPred, LoBit: 12, Width: 3},
		{Name: "pred_neg", Kind: FieldPredNeg, LoBit: 15, Width: 1},
		{Name: "dst", Kind: FieldDst, LoBit: 16, Width: 8},
		{Name: "src0", Kind: FieldSrc0, LoBit: 24, Width: 8},
		{Name: "src1", Kind: FieldSrc1, LoBit: 32, Width: 8},
		{Name: "control", Kind: FieldControl, LoBit: ControlLoBit, Width: ControlWidth},
	}
}

func standardMemFields() []BitRange {
	return []BitRange{
		{Name: "opcode", Kind: FieldOpcode, LoBit: 0, Width: 12},
		{Name: "pred", Kind: FieldPred, LoBit: 12, Width: 3},
		{Name: "pred_neg", Kind: FieldPredNeg, LoBit: 15, Width: 1},
		{Name: "dst", Kind: FieldDst, LoBit: 16, Width: 8},
		{Name: "src0", Kind: FieldSrc0, LoBit: 24, Width: 8},
		{Name: "imm", Kind: FieldImm, LoBit: 40, Width: 24, Signed: true},
		{Name: "control", Kind: FieldControl, LoBit: ControlLoBit, Width: ControlWidth},
	}
}

func standardBranchFields() []BitRange {
	return []BitRange{
		{Name: "opcode", Kind: FieldOpcode, LoBit: 0, Width: 12},
		{Name: "pred", Kind: FieldPred, LoBit: 12, Width: 3},
		{Name: "pred_neg", Kind: FieldPredNeg, LoBit: 15, Width: 1},
		{Name: "imm", Kind: FieldImm, LoBit: 16, Width: 8},
		{Name: "imm_1", Kind: FieldImm, LoBit: 34, Width: 48, Signed: true},
		{Name: "control", Kind: FieldControl, LoBit: ControlLoBit, Width: ControlWidth},
	}
}

func buildCoreTemplates(arch string) []OpTemplate {
	baseWords := map[string]Word128{
		"LDC.32":    {Lo: 0x0000df00ff017b82, Hi: 0x0000000000000800},
		"LDC.64":    {Lo: 0x0000e000ff027b82, Hi: 0x0000000000000a00},
		"LDCU.64":   {Lo: 0x00006b00ff0477ac, Hi: 0x0000000800000a00},
		"S2R":       {Lo: 0x0000000000077919, Hi: 0x0000000000002100},
		"IMAD":      {Lo: 0x0000000607007224, Hi: 0x000000078e02ff00},
		"IADD3":     {Lo: 0x0000000607067210, Hi: 0x00000007ffe0ff00},
		"FADD":      {Lo: 0x0000000908097221, Hi: 0x0000000000000000},
		"FMUL":      {Lo: 0x0000000900087220, Hi: 0x0000000040000000},
		"FFMA":      {Lo: 0x0000000809097223, Hi: 0x0000000000000000},
		"LDG.E":     {Lo: 0x0000000402007981, Hi: 0x0000000c1e190000},
		"STG.E":     {Lo: 0x0000000d02007986, Hi: 0x0000000c10190400},
		"BSSY":      {Lo: 0x0000008000007945, Hi: 0x0000000380020000},
		"BSYNC":     {Lo: 0x0000000000007941, Hi: 0x0000000380020000},
		"BRA":       {Lo: 0xfffffffc00fc7947, Hi: 0x0000000383ffffff},
		"EXIT":      {Lo: 0x000000000000794d, Hi: 0x0000000380000000},
		"LDG.E.128": {Lo: 0x0000000402007981, Hi: 0x0000000c1e190600},
		"STG.E.128": {Lo: 0x0000000d02007986, Hi: 0x0000000c10190600},
	}

	if arch == "sm_120" {
		baseWords["LDCU.64"] = Word128{Lo: 0x00006b00ff0477ac, Hi: 0x0000000800000c00}
	}
	if arch == "sm_89" || arch == "sm_90" {
		baseWords["LDC.32"] = Word128{Lo: 0x00005800ff017b82, Hi: 0x0000000000000800}
		baseWords["LDC.64"] = Word128{Lo: 0x00005900ff027b82, Hi: 0x0000000000000a00}
	}

	var out []OpTemplate
	for _, seed := range seedVocabulary {
		base, ok := baseWords[seed.Name]
		if !ok {
			continue
		}
		var fields []BitRange
		switch seed.Category {
		case "mem":
			fields = standardMemFields()
		case "ctrl":
			if seed.Name == "BRA" {
				fields = standardBranchFields()
			} else {
				fields = []BitRange{
					{Name: "opcode", Kind: FieldOpcode, LoBit: 0, Width: 12},
					{Name: "pred", Kind: FieldPred, LoBit: 12, Width: 3},
					{Name: "pred_neg", Kind: FieldPredNeg, LoBit: 15, Width: 1},
					{Name: "control", Kind: FieldControl, LoBit: ControlLoBit, Width: ControlWidth},
				}
			}
		default:
			fields = standardALUFields()
		}
		tmpl := OpTemplate{
			Name:     seed.Name,
			Mnemonic: seed.Mnemonic,
			PTXSeed:  seed.PTXSeed,
			Base:     base,
			Fields:   fields,
		}
		tmpl.ProvenanceSHA256 = tmpl.ComputeProvenance()
		out = append(out, tmpl)
	}
	return out
}

func makeCommittedArchTable(arch string, major, minor int, paramBase, smemBase, udesc uint32, hasTMEM, hasTCGen05 bool, mmaKind string) SMArchTable {
	t := SMArchTable{
		SchemaVersion:     SchemaVersion,
		Arch:              arch,
		Major:             major,
		Minor:             minor,
		ParamBase:         paramBase,
		SMemBase:          smemBase,
		UniformDescOffset: udesc,
		HasTMEM:           hasTMEM,
		HasTCGen05:        hasTCGen05,
		MMAKind:           mmaKind,
		ControlLoBit:      ControlLoBit,
		ControlWidth:      ControlWidth,
		Templates:         buildCoreTemplates(arch),
	}
	t.ProvenanceSHA256 = t.ComputeProvenance()
	return t
}

var committedArchTables = map[string]SMArchTable{
	"sm_89": makeCommittedArchTable(
		"sm_89", 8, 9,
		ParamBasePreBlackwell, SMemBasePreBlackwell, 0,
		false, false, "mma.sync.aligned",
	),
	"sm_90": makeCommittedArchTable(
		"sm_90", 9, 0,
		ParamBasePreBlackwell, SMemBasePreBlackwell, 0,
		false, false, "wgmma.mma_async",
	),
	"sm_100": makeCommittedArchTable(
		"sm_100", 10, 0,
		ParamBaseBlackwell, SMemBaseBlackwell, UniformDescOffsetBlackwell,
		true, true, "tcgen05.mma",
	),
	"sm_120": makeCommittedArchTable(
		"sm_120", 12, 0,
		ParamBaseBlackwell, SMemBaseBlackwell, UniformDescOffsetBlackwell,
		false, false, "mma.sync.aligned.kind::f8f6f4",
	),
}

func SupportedArches() []string {
	return []string{"sm_89", "sm_90", "sm_100", "sm_120"}
}

func ArchTable(arch string) (SMArchTable, bool) {
	t, ok := committedArchTables[arch]
	if !ok {
		return SMArchTable{}, false
	}
	return cloneArchTable(t), true
}

func CommittedArchTables() map[string]SMArchTable {
	out := make(map[string]SMArchTable, len(committedArchTables))
	for k, v := range committedArchTables {
		out[k] = cloneArchTable(v)
	}
	return out
}

func cloneArchTable(t SMArchTable) SMArchTable {
	cp := t
	cp.Templates = make([]OpTemplate, len(t.Templates))
	for i, tmpl := range t.Templates {
		cpTmpl := tmpl
		cpTmpl.Fields = make([]BitRange, len(tmpl.Fields))
		copy(cpTmpl.Fields, tmpl.Fields)
		cp.Templates[i] = cpTmpl
	}
	return cp
}
