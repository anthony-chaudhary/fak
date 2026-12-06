package cubinjit

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

const (
	DefaultSM uint32 = 120

	RegRZ   uint8 = 255
	PredPT  uint8 = 7
	BarNone uint8 = NoBarrierSlot

	SRTIDx   uint8 = 0x21
	SRCTAIDx uint8 = 0x25
)

type Word = InstructionWord

type Schedule struct {
	Delay        uint8
	Yield        bool
	WriteBarrier uint8
	ReadBarrier  uint8
	WaitMask     uint8
	Reuse        uint8
}

func DefaultSchedule() Schedule {
	return Schedule{
		Delay:        1,
		WriteBarrier: BarNone,
		ReadBarrier:  BarNone,
	}
}

func ApplySchedule(w Word, s Schedule) Word {
	return w.WithControl(ControlWord{
		Delay:    s.Delay,
		B109:     s.Yield,
		OutSlot:  s.WriteBarrier,
		InSlot:   s.ReadBarrier,
		WaitMask: s.WaitMask,
		Reuse:    s.Reuse,
	})
}

func DecodeSchedule(w Word) Schedule {
	c := w.Control()
	return Schedule{
		Delay:        c.Delay,
		Yield:        c.B109,
		WriteBarrier: c.OutSlot,
		ReadBarrier:  c.InSlot,
		WaitMask:     c.WaitMask,
		Reuse:        c.Reuse,
	}
}

type ParamType uint8

const (
	ParamPtr ParamType = iota + 1
	ParamU32
	ParamI32
	ParamF32
	ParamU64
)

func (t ParamType) Size() uint16 {
	switch t {
	case ParamPtr, ParamU64:
		return 8
	case ParamU32, ParamI32, ParamF32:
		return 4
	default:
		return 4
	}
}

func (t ParamType) Align() uint16 {
	return t.Size()
}

type KernelParam struct {
	Name      string
	Type      ParamType
	Size      uint16
	Align     uint16
	Ordinal   uint16
	Offset    uint16
	CBankAddr uint16
}

func LayoutKernelParams(params []KernelParam, sm uint32) ([]KernelParam, uint16, error) {
	if sm == 0 {
		sm = DefaultSM
	}
	specs := make([]ParamSpec, len(params))
	for i, p := range params {
		sz := p.Size
		if sz == 0 {
			sz = p.Type.Size()
		}
		al := p.Align
		if al == 0 {
			al = p.Type.Align()
		}
		specs[i] = ParamSpec{Name: p.Name, Size: sz, Align: al}
	}
	offsets, total, err := LayoutParams(specs)
	if err != nil {
		return nil, 0, err
	}
	base := ParamBaseForSM(int(sm))
	out := make([]KernelParam, len(params))
	for i, p := range params {
		out[i] = KernelParam{
			Name:      p.Name,
			Type:      p.Type,
			Size:      specs[i].Size,
			Align:     specs[i].Align,
			Ordinal:   uint16(i),
			Offset:    offsets[i],
			CBankAddr: base + offsets[i],
		}
	}
	return out, total, nil
}

type Opcode uint16

const (
	OpSASSLDC Opcode = iota + 1
	OpSASSLDC64
	OpSASSLDCU
	OpSASSS2R
	OpSASSIMAD
	OpSASSIMADWide
	OpSASSIADD3
	OpSASSISETP
	OpSASSBSSY
	OpSASSBRA
	OpSASSBSYNC
	OpSASSLDG32
	OpSASSLDG128
	OpSASSSTG32
	OpSASSSTG128
	OpSASSFADD
	OpSASSFMUL
	OpSASSFFMA
	OpSASSMUFUEX2
	OpSASSMUFURCP
	OpSASSFNEG
	OpSASSMOVImm
	OpSASSEXIT
)

type Instruction struct {
	Op      Opcode
	Word    Word
	Sched   Schedule
	Pred    uint8
	PredNeg bool
	Defs    []uint8
	Uses    []uint8
	VarLat  bool
	Latency uint8
	Target  string
	Comment string
}

const (
	encLDC      uint64 = 0x0000000000000b82
	encLDC64    uint64 = 0x0000000000000b82
	encLDCU     uint64 = 0x0000000000000ac2
	encS2R      uint64 = 0x0000000000000919
	encIMAD     uint64 = 0x0000000000000224
	encIMADWide uint64 = 0x0000000000000225
	encIADD3    uint64 = 0x0000000000000210
	encISETP    uint64 = 0x000000000000020c
	encBSSY     uint64 = 0x0000000000000945
	encBRA      uint64 = 0x0000000000000947
	encBSYNC    uint64 = 0x0000000000000941
	encLDG32    uint64 = 0x0000000000000381
	encLDG128   uint64 = 0x0000000000000381
	encSTG32    uint64 = 0x0000000000000386
	encSTG128   uint64 = 0x0000000000000386
	encFADD     uint64 = 0x0000000000000221
	encFMUL     uint64 = 0x0000000000000220
	encFFMA     uint64 = 0x0000000000000223
	encMUFU     uint64 = 0x0000000000000308
	encMOVImm   uint64 = 0x0000000000000802
	encEXIT     uint64 = 0x000000000000094d
)

func encodePred(pred uint8, neg bool) uint64 {
	v := uint64(pred & 0x07)
	if neg {
		v |= 0x08
	}
	return v << 12
}

func EncodeLDC(rd uint8, cbank uint8, offset uint16, wide64 bool) Word {
	lo := encLDC | encodePred(PredPT, false) | (uint64(rd) << 16) | (uint64(RegRZ) << 24) | (uint64(offset&0xffff) << 38) | (uint64(cbank&0x1f) << 54)
	hi := uint64(0x0000000000000800)
	if wide64 {
		hi |= uint64(0x05) << 9
	} else {
		hi |= uint64(0x04) << 9
	}
	return ApplySchedule(Word{Lo: lo, Hi: hi}, DefaultSchedule())
}

func EncodeLDCU(urd uint8, cbank uint8, offset uint16) Word {
	lo := encLDCU | encodePred(PredPT, false) | (uint64(urd&0x3f) << 16) | (uint64(offset&0xffff) << 38) | (uint64(cbank&0x1f) << 54)
	hi := uint64(0x0000000000000800)
	return ApplySchedule(Word{Lo: lo, Hi: hi}, DefaultSchedule())
}

func EncodeS2R(rd uint8, sr uint8) Word {
	lo := encS2R | encodePred(PredPT, false) | (uint64(rd) << 16)
	hi := uint64(sr) << 8
	return ApplySchedule(Word{Lo: lo, Hi: hi}, DefaultSchedule())
}

func EncodeIMAD(rd, ra, rb, rc uint8, wide bool) Word {
	base := encIMAD
	if wide {
		base = encIMADWide
	}
	lo := base | encodePred(PredPT, false) | (uint64(rd) << 16) | (uint64(ra) << 24) | (uint64(rb) << 32)
	hi := uint64(rc)
	return ApplySchedule(Word{Lo: lo, Hi: hi}, DefaultSchedule())
}

func EncodeIADD3(rd, ra, rb, rc uint8) Word {
	lo := encIADD3 | encodePred(PredPT, false) | (uint64(rd) << 16) | (uint64(ra) << 24) | (uint64(rb) << 32)
	hi := uint64(rc)
	return ApplySchedule(Word{Lo: lo, Hi: hi}, DefaultSchedule())
}

func EncodeISETP(pd uint8, ra, rb uint8, cmp uint8) Word {
	lo := encISETP | encodePred(PredPT, false) | (uint64(ra) << 24) | (uint64(rb) << 32)
	hi := (uint64(cmp&0x07) << 12) | (uint64(pd&0x07) << 17) | (uint64(PredPT) << 20)
	return ApplySchedule(Word{Lo: lo, Hi: hi}, DefaultSchedule())
}

func EncodeBSSY(bar uint8, relBytes int32) Word {
	lo := encBSSY | encodePred(PredPT, false) | (uint64(bar&0x0f) << 16)
	hi := encodeRelOffset(relBytes)
	return ApplySchedule(Word{Lo: lo, Hi: hi}, DefaultSchedule())
}

func EncodeBRA(pred uint8, neg bool, relBytes int32) Word {
	lo := encBRA | encodePred(pred, neg)
	hi := encodeRelOffset(relBytes)
	return ApplySchedule(Word{Lo: lo, Hi: hi}, DefaultSchedule())
}

func EncodeBSYNC(bar uint8) Word {
	lo := encBSYNC | encodePred(PredPT, false) | (uint64(bar&0x0f) << 16)
	return ApplySchedule(Word{Lo: lo, Hi: 0}, DefaultSchedule())
}

func EncodeLDG(rd, ra uint8, vec128 bool) Word {
	lo := encLDG32 | encodePred(PredPT, false) | (uint64(rd) << 16) | (uint64(ra) << 24)
	var widthBits uint64 = 0x04
	if vec128 {
		widthBits = 0x06
	}
	hi := (widthBits << 9) | (uint64(1) << 8)
	return ApplySchedule(Word{Lo: lo, Hi: hi}, DefaultSchedule())
}

func EncodeSTG(ra, rb uint8, vec128 bool) Word {
	lo := encSTG32 | encodePred(PredPT, false) | (uint64(ra) << 24) | (uint64(rb) << 32)
	var widthBits uint64 = 0x04
	if vec128 {
		widthBits = 0x06
	}
	hi := (widthBits << 9) | (uint64(1) << 8)
	return ApplySchedule(Word{Lo: lo, Hi: hi}, DefaultSchedule())
}

func EncodeFADD(rd, ra, rb uint8) Word {
	lo := encFADD | encodePred(PredPT, false) | (uint64(rd) << 16) | (uint64(ra) << 24) | (uint64(rb) << 32)
	return ApplySchedule(Word{Lo: lo, Hi: 0}, DefaultSchedule())
}

func EncodeFMUL(rd, ra, rb uint8) Word {
	lo := encFMUL | encodePred(PredPT, false) | (uint64(rd) << 16) | (uint64(ra) << 24) | (uint64(rb) << 32)
	return ApplySchedule(Word{Lo: lo, Hi: 0}, DefaultSchedule())
}

func EncodeFFMA(rd, ra, rb, rc uint8) Word {
	lo := encFFMA | encodePred(PredPT, false) | (uint64(rd) << 16) | (uint64(ra) << 24) | (uint64(rb) << 32)
	hi := uint64(rc)
	return ApplySchedule(Word{Lo: lo, Hi: hi}, DefaultSchedule())
}

func EncodeMUFU(rd, ra uint8, fn uint8) Word {
	lo := encMUFU | encodePred(PredPT, false) | (uint64(rd) << 16) | (uint64(ra) << 24)
	hi := uint64(fn&0x0f) << 10
	return ApplySchedule(Word{Lo: lo, Hi: hi}, DefaultSchedule())
}

func EncodeMOVImm(rd uint8, imm uint32) Word {
	lo := encMOVImm | encodePred(PredPT, false) | (uint64(rd) << 16) | (uint64(imm) << 32)
	return ApplySchedule(Word{Lo: lo, Hi: 0}, DefaultSchedule())
}

func EncodeEXIT() Word {
	lo := encEXIT | encodePred(PredPT, false)
	return ApplySchedule(Word{Lo: lo, Hi: 0}, Schedule{Delay: 5, WriteBarrier: BarNone, ReadBarrier: BarNone})
}

func encodeRelOffset(relBytes int32) uint64 {
	return uint64(uint32(relBytes)) & 0xffffffff
}

func DecodeRelOffset(w Word) int32 {
	return int32(uint32(w.Hi & 0xffffffff))
}

type Assembler struct {
	insns  []Instruction
	labels map[string]int
}

func NewAssembler() *Assembler {
	return &Assembler{
		labels: make(map[string]int),
	}
}

func (a *Assembler) Label(name string) {
	a.labels[name] = len(a.insns)
}

func (a *Assembler) Emit(ins Instruction) {
	if ins.Sched.WriteBarrier == 0 && ins.Sched.ReadBarrier == 0 && ins.Sched.Delay == 0 && !ins.Sched.Yield && ins.Sched.WaitMask == 0 {
		ins.Sched = DefaultSchedule()
	}
	a.insns = append(a.insns, ins)
}

func (a *Assembler) Assemble() ([]Instruction, []byte, error) {
	out := make([]Instruction, len(a.insns))
	copy(out, a.insns)

	for i := range out {
		if out[i].Target == "" {
			continue
		}
		targetIdx, ok := a.labels[out[i].Target]
		if !ok {
			return nil, nil, fmt.Errorf("cubinjit: unresolved branch label %q at pc=%d", out[i].Target, i)
		}
		relBytes := int32((targetIdx - (i + 1)) * 16)
		sched := DecodeSchedule(out[i].Word)
		switch out[i].Op {
		case OpSASSBSSY:
			out[i].Word = ApplySchedule(EncodeBSSY(0, relBytes), sched)
		case OpSASSBRA:
			out[i].Word = ApplySchedule(EncodeBRA(out[i].Pred, out[i].PredNeg, relBytes), sched)
		default:
			return nil, nil, fmt.Errorf("cubinjit: target label %q on non-branch opcode %d", out[i].Target, out[i].Op)
		}
	}

	ScheduleForward(out)

	raw := make([]byte, len(out)*16)
	for i, ins := range out {
		binary.LittleEndian.PutUint64(raw[i*16:i*16+8], ins.Word.Lo)
		binary.LittleEndian.PutUint64(raw[i*16+8:i*16+16], ins.Word.Hi)
	}
	return out, raw, nil
}

func ScheduleForward(insns []Instruction) {
	type defInfo struct {
		pc      int
		varLat  bool
		latency uint8
		barrier uint8
	}
	regDefs := make(map[uint8]defInfo)
	nextBar := uint8(0)

	for i := range insns {
		s := insns[i].Sched
		if s.WriteBarrier == 0 && s.ReadBarrier == 0 && s.Delay == 0 {
			s = DefaultSchedule()
		}
		if s.Delay == 0 {
			s.Delay = 1
		}

		var waitMask uint8
		for _, u := range insns[i].Uses {
			if u == RegRZ {
				continue
			}
			d, ok := regDefs[u]
			if !ok {
				continue
			}
			if d.varLat && d.barrier < 6 {
				waitMask |= 1 << d.barrier
				d.barrier = BarNone
				regDefs[u] = d
			} else if d.latency > 0 {
				dist := i - d.pc
				if dist > 0 && dist < int(d.latency) {
					needed := uint8(int(d.latency) - dist)
					if needed > 15 {
						needed = 15
					}
					if insns[i-1].Sched.Delay < needed {
						insns[i-1].Sched.Delay = needed
						insns[i-1].Word = ApplySchedule(insns[i-1].Word, insns[i-1].Sched)
					}
				}
			}
		}
		s.WaitMask |= waitMask

		if insns[i].VarLat && len(insns[i].Defs) > 0 {
			bar := nextBar % 6
			nextBar++
			s.WriteBarrier = bar
			for _, d := range insns[i].Defs {
				if d == RegRZ {
					continue
				}
				regDefs[d] = defInfo{
					pc:      i,
					varLat:  true,
					barrier: bar,
				}
			}
		} else {
			lat := insns[i].Latency
			if lat == 0 {
				lat = 4
			}
			for _, d := range insns[i].Defs {
				if d == RegRZ {
					continue
				}
				regDefs[d] = defInfo{
					pc:      i,
					varLat:  false,
					latency: lat,
					barrier: BarNone,
				}
			}
		}

		insns[i].Sched = s
		insns[i].Word = ApplySchedule(insns[i].Word, s)
	}
}

type DAGOp uint8

const (
	DAGLoad DAGOp = iota + 1
	DAGScalar
	DAGConstF32
	DAGAdd
	DAGSub
	DAGMul
	DAGFMA
	DAGNeg
	DAGSiLU
	DAGStore
)

type DAGNode struct {
	ID       int
	Op       DAGOp
	ParamIdx int
	Inputs   []int
	ConstF32 float32
	VecWidth int
}

type DAG struct {
	Name   string
	Params []KernelParam
	Nodes  []DAGNode
}

func NewDAG(name string, params []KernelParam) *DAG {
	laid, _, _ := LayoutKernelParams(params, DefaultSM)
	return &DAG{
		Name:   name,
		Params: laid,
	}
}

func (d *DAG) addNode(n DAGNode) int {
	n.ID = len(d.Nodes)
	if n.VecWidth == 0 {
		n.VecWidth = 1
	}
	d.Nodes = append(d.Nodes, n)
	return n.ID
}

func (d *DAG) Load(paramIdx int) int {
	return d.addNode(DAGNode{Op: DAGLoad, ParamIdx: paramIdx})
}

func (d *DAG) Scalar(paramIdx int) int {
	return d.addNode(DAGNode{Op: DAGScalar, ParamIdx: paramIdx})
}

func (d *DAG) ConstF32(v float32) int {
	return d.addNode(DAGNode{Op: DAGConstF32, ConstF32: v})
}

func (d *DAG) Add(a, b int) int {
	return d.addNode(DAGNode{Op: DAGAdd, Inputs: []int{a, b}})
}

func (d *DAG) Sub(a, b int) int {
	return d.addNode(DAGNode{Op: DAGSub, Inputs: []int{a, b}})
}

func (d *DAG) Mul(a, b int) int {
	return d.addNode(DAGNode{Op: DAGMul, Inputs: []int{a, b}})
}

func (d *DAG) FMA(a, b, c int) int {
	return d.addNode(DAGNode{Op: DAGFMA, Inputs: []int{a, b, c}})
}

func (d *DAG) Neg(a int) int {
	return d.addNode(DAGNode{Op: DAGNeg, Inputs: []int{a}})
}

func (d *DAG) SiLU(a int) int {
	return d.addNode(DAGNode{Op: DAGSiLU, Inputs: []int{a}})
}

func (d *DAG) Store(paramIdx int, val int) int {
	return d.addNode(DAGNode{Op: DAGStore, ParamIdx: paramIdx, Inputs: []int{val}})
}

func BuildSAXPY() *DAG {
	d := NewDAG("saxpy", []KernelParam{
		{Name: "x", Type: ParamPtr},
		{Name: "y", Type: ParamPtr},
		{Name: "alpha", Type: ParamF32},
		{Name: "n", Type: ParamU32},
	})
	x := d.Load(0)
	y := d.Load(1)
	a := d.Scalar(2)
	out := d.FMA(a, x, y)
	d.Store(1, out)
	return d
}

func BuildVAdd() *DAG {
	d := NewDAG("vadd", []KernelParam{
		{Name: "x", Type: ParamPtr},
		{Name: "y", Type: ParamPtr},
		{Name: "out", Type: ParamPtr},
		{Name: "n", Type: ParamU32},
	})
	x := d.Load(0)
	y := d.Load(1)
	sum := d.Add(x, y)
	d.Store(2, sum)
	return d
}

func BuildSiLUMul() *DAG {
	d := NewDAG("silu_mul", []KernelParam{
		{Name: "gate", Type: ParamPtr},
		{Name: "up", Type: ParamPtr},
		{Name: "out", Type: ParamPtr},
		{Name: "n", Type: ParamU32},
	})
	g := d.Load(0)
	u := d.Load(1)
	s := d.SiLU(g)
	prod := d.Mul(s, u)
	d.Store(2, prod)
	return d
}

func Vectorize128(src *DAG) (*DAG, bool) {
	if src == nil || len(src.Nodes) == 0 {
		return nil, false
	}
	hasLoad := false
	hasStore := false
	for _, n := range src.Nodes {
		if n.Op == DAGLoad {
			hasLoad = true
		}
		if n.Op == DAGStore {
			hasStore = true
		}
	}
	if !hasLoad || !hasStore {
		return src, false
	}
	out := &DAG{
		Name:   src.Name,
		Params: append([]KernelParam(nil), src.Params...),
		Nodes:  make([]DAGNode, len(src.Nodes)),
	}
	for i, n := range src.Nodes {
		cp := n
		cp.Inputs = append([]int(nil), n.Inputs...)
		if cp.Op != DAGScalar && cp.Op != DAGConstF32 {
			cp.VecWidth = 4
		}
		out.Nodes[i] = cp
	}
	return out, true
}

type CompileOptions struct {
	SM           uint32
	Vectorize128 bool
}

type CompiledKernel struct {
	Name          string
	SM            uint32
	VectorWidth   int
	LoadWidthBits int
	RegCount      uint32
	Params        []KernelParam
	Program       []Instruction
	Code          []byte
	Cubin         []byte
}

func Compile(dag *DAG, opts CompileOptions) (*CompiledKernel, error) {
	if dag == nil {
		return nil, errors.New("cubinjit: nil DAG")
	}
	if dag.Name == "" {
		return nil, errors.New("cubinjit: empty kernel name")
	}
	sm := opts.SM
	if sm == 0 {
		sm = DefaultSM
	}

	activeDAG := dag
	vecWidth := 1
	if opts.Vectorize128 {
		if vdag, ok := Vectorize128(dag); ok {
			activeDAG = vdag
			vecWidth = 4
		}
	}

	params, _, err := LayoutKernelParams(activeDAG.Params, sm)
	if err != nil {
		return nil, err
	}
	nParamIdx := -1
	for i, p := range params {
		if p.Type == ParamU32 || p.Type == ParamI32 {
			nParamIdx = i
		}
	}
	if nParamIdx < 0 {
		return nil, errors.New("cubinjit: DAG requires a u32/i32 length parameter")
	}

	asm := NewAssembler()
	regAlloc := uint8(0)
	allocReg := func() uint8 {
		r := regAlloc
		regAlloc++
		return r
	}
	allocRegQuad := func() uint8 {
		if rem := regAlloc % 4; rem != 0 {
			regAlloc += 4 - rem
		}
		r := regAlloc
		regAlloc += 4
		return r
	}
	allocRegPair := func() uint8 {
		if regAlloc%2 != 0 {
			regAlloc++
		}
		r := regAlloc
		regAlloc += 2
		return r
	}

	rCTA := allocReg()
	rTID := allocReg()
	rBlockDim := allocReg()
	rIdx := allocReg()
	rN := allocReg()

	asm.Emit(Instruction{
		Op:     OpSASSS2R,
		Word:   EncodeS2R(rCTA, SRCTAIDx),
		Defs:   []uint8{rCTA},
		VarLat: true,
	})
	asm.Emit(Instruction{
		Op:     OpSASSS2R,
		Word:   EncodeS2R(rTID, SRTIDx),
		Defs:   []uint8{rTID},
		VarLat: true,
	})
	asm.Emit(Instruction{
		Op:     OpSASSLDC,
		Word:   EncodeLDC(rBlockDim, 0, 0x0, false),
		Defs:   []uint8{rBlockDim},
		VarLat: true,
	})
	asm.Emit(Instruction{
		Op:      OpSASSIMAD,
		Word:    EncodeIMAD(rIdx, rCTA, rBlockDim, rTID, false),
		Defs:    []uint8{rIdx},
		Uses:    []uint8{rCTA, rBlockDim, rTID},
		Latency: 4,
	})
	asm.Emit(Instruction{
		Op:     OpSASSLDC,
		Word:   EncodeLDC(rN, 0, params[nParamIdx].CBankAddr, false),
		Defs:   []uint8{rN},
		VarLat: true,
	})

	if vecWidth == 4 {
		rFour := allocReg()
		asm.Emit(Instruction{
			Op:      OpSASSMOVImm,
			Word:    EncodeMOVImm(rFour, 4),
			Defs:    []uint8{rFour},
			Latency: 2,
		})
		asm.Emit(Instruction{
			Op:      OpSASSIMAD,
			Word:    EncodeIMAD(rIdx, rIdx, rFour, RegRZ, false),
			Defs:    []uint8{rIdx},
			Uses:    []uint8{rIdx, rFour},
			Latency: 4,
		})
	}

	asm.Emit(Instruction{
		Op:      OpSASSISETP,
		Word:    EncodeISETP(0, rIdx, rN, 5),
		Uses:    []uint8{rIdx, rN},
		Latency: 2,
	})
	asm.Emit(Instruction{
		Op:     OpSASSBSSY,
		Word:   EncodeBSSY(0, 0),
		Target: "exit_label",
	})
	asm.Emit(Instruction{
		Op:     OpSASSBRA,
		Word:   EncodeBRA(0, false, 0),
		Pred:   0,
		Target: "exit_label",
	})

	rStride := allocReg()
	asm.Emit(Instruction{
		Op:      OpSASSMOVImm,
		Word:    EncodeMOVImm(rStride, 4),
		Defs:    []uint8{rStride},
		Latency: 2,
	})

	ptrRegs := make(map[int]uint8)
	ensurePtrAddr := func(paramIdx int) uint8 {
		if r, ok := ptrRegs[paramIdx]; ok {
			return r
		}
		base := allocRegPair()
		addr := allocRegPair()
		asm.Emit(Instruction{
			Op:     OpSASSLDC64,
			Word:   EncodeLDC(base, 0, params[paramIdx].CBankAddr, true),
			Defs:   []uint8{base, base + 1},
			VarLat: true,
		})
		asm.Emit(Instruction{
			Op:      OpSASSIMADWide,
			Word:    EncodeIMAD(addr, rIdx, rStride, base, true),
			Defs:    []uint8{addr, addr + 1},
			Uses:    []uint8{rIdx, rStride, base, base + 1},
			Latency: 4,
		})
		ptrRegs[paramIdx] = addr
		return addr
	}

	nodeRegs := make([][]uint8, len(activeDAG.Nodes))
	rNegLog2E := uint8(RegRZ)
	rOne := uint8(RegRZ)
	ensureSiLUConsts := func() (uint8, uint8) {
		if rNegLog2E == RegRZ {
			rNegLog2E = allocReg()
			rOne = allocReg()
			asm.Emit(Instruction{
				Op:      OpSASSMOVImm,
				Word:    EncodeMOVImm(rNegLog2E, math.Float32bits(float32(-math.Log2E))),
				Defs:    []uint8{rNegLog2E},
				Latency: 2,
			})
			asm.Emit(Instruction{
				Op:      OpSASSMOVImm,
				Word:    EncodeMOVImm(rOne, math.Float32bits(1.0)),
				Defs:    []uint8{rOne},
				Latency: 2,
			})
		}
		return rNegLog2E, rOne
	}

	for i, n := range activeDAG.Nodes {
		switch n.Op {
		case DAGLoad:
			if n.ParamIdx < 0 || n.ParamIdx >= len(params) {
				return nil, fmt.Errorf("cubinjit: invalid load param index %d", n.ParamIdx)
			}
			addr := ensurePtrAddr(n.ParamIdx)
			if vecWidth == 4 {
				rd := allocRegQuad()
				defs := []uint8{rd, rd + 1, rd + 2, rd + 3}
				asm.Emit(Instruction{
					Op:     OpSASSLDG128,
					Word:   EncodeLDG(rd, addr, true),
					Defs:   defs,
					Uses:   []uint8{addr, addr + 1},
					VarLat: true,
				})
				nodeRegs[i] = defs
			} else {
				rd := allocReg()
				asm.Emit(Instruction{
					Op:     OpSASSLDG32,
					Word:   EncodeLDG(rd, addr, false),
					Defs:   []uint8{rd},
					Uses:   []uint8{addr, addr + 1},
					VarLat: true,
				})
				nodeRegs[i] = []uint8{rd}
			}

		case DAGScalar:
			if n.ParamIdx < 0 || n.ParamIdx >= len(params) {
				return nil, fmt.Errorf("cubinjit: invalid scalar param index %d", n.ParamIdx)
			}
			rd := allocReg()
			asm.Emit(Instruction{
				Op:     OpSASSLDC,
				Word:   EncodeLDC(rd, 0, params[n.ParamIdx].CBankAddr, false),
				Defs:   []uint8{rd},
				VarLat: true,
			})
			nodeRegs[i] = broadcastReg(rd, vecWidth)

		case DAGConstF32:
			rd := allocReg()
			asm.Emit(Instruction{
				Op:      OpSASSMOVImm,
				Word:    EncodeMOVImm(rd, math.Float32bits(n.ConstF32)),
				Defs:    []uint8{rd},
				Latency: 2,
			})
			nodeRegs[i] = broadcastReg(rd, vecWidth)

		case DAGAdd:
			ra := nodeRegs[n.Inputs[0]]
			rb := nodeRegs[n.Inputs[1]]
			out := make([]uint8, vecWidth)
			for lane := 0; lane < vecWidth; lane++ {
				rd := allocReg()
				asm.Emit(Instruction{
					Op:      OpSASSFADD,
					Word:    EncodeFADD(rd, ra[lane], rb[lane]),
					Defs:    []uint8{rd},
					Uses:    []uint8{ra[lane], rb[lane]},
					Latency: 4,
				})
				out[lane] = rd
			}
			nodeRegs[i] = out

		case DAGMul:
			ra := nodeRegs[n.Inputs[0]]
			rb := nodeRegs[n.Inputs[1]]
			out := make([]uint8, vecWidth)
			for lane := 0; lane < vecWidth; lane++ {
				rd := allocReg()
				asm.Emit(Instruction{
					Op:      OpSASSFMUL,
					Word:    EncodeFMUL(rd, ra[lane], rb[lane]),
					Defs:    []uint8{rd},
					Uses:    []uint8{ra[lane], rb[lane]},
					Latency: 4,
				})
				out[lane] = rd
			}
			nodeRegs[i] = out

		case DAGFMA:
			ra := nodeRegs[n.Inputs[0]]
			rb := nodeRegs[n.Inputs[1]]
			rc := nodeRegs[n.Inputs[2]]
			out := make([]uint8, vecWidth)
			for lane := 0; lane < vecWidth; lane++ {
				rd := allocReg()
				asm.Emit(Instruction{
					Op:      OpSASSFFMA,
					Word:    EncodeFFMA(rd, ra[lane], rb[lane], rc[lane]),
					Defs:    []uint8{rd},
					Uses:    []uint8{ra[lane], rb[lane], rc[lane]},
					Latency: 4,
				})
				out[lane] = rd
			}
			nodeRegs[i] = out

		case DAGSiLU:
			ra := nodeRegs[n.Inputs[0]]
			cNegLog2E, cOne := ensureSiLUConsts()
			out := make([]uint8, vecWidth)
			for lane := 0; lane < vecWidth; lane++ {
				tScaled := allocReg()
				tExp := allocReg()
				tDenom := allocReg()
				tRecip := allocReg()
				tRes := allocReg()
				asm.Emit(Instruction{
					Op:      OpSASSFMUL,
					Word:    EncodeFMUL(tScaled, ra[lane], cNegLog2E),
					Defs:    []uint8{tScaled},
					Uses:    []uint8{ra[lane], cNegLog2E},
					Latency: 4,
				})
				asm.Emit(Instruction{
					Op:     OpSASSMUFUEX2,
					Word:   EncodeMUFU(tExp, tScaled, 2),
					Defs:   []uint8{tExp},
					Uses:   []uint8{tScaled},
					VarLat: true,
				})
				asm.Emit(Instruction{
					Op:      OpSASSFADD,
					Word:    EncodeFADD(tDenom, tExp, cOne),
					Defs:    []uint8{tDenom},
					Uses:    []uint8{tExp, cOne},
					Latency: 4,
				})
				asm.Emit(Instruction{
					Op:     OpSASSMUFURCP,
					Word:   EncodeMUFU(tRecip, tDenom, 4),
					Defs:   []uint8{tRecip},
					Uses:   []uint8{tDenom},
					VarLat: true,
				})
				asm.Emit(Instruction{
					Op:      OpSASSFMUL,
					Word:    EncodeFMUL(tRes, ra[lane], tRecip),
					Defs:    []uint8{tRes},
					Uses:    []uint8{ra[lane], tRecip},
					Latency: 4,
				})
				out[lane] = tRes
			}
			nodeRegs[i] = out

		case DAGStore:
			if n.ParamIdx < 0 || n.ParamIdx >= len(params) {
				return nil, fmt.Errorf("cubinjit: invalid store param index %d", n.ParamIdx)
			}
			addr := ensurePtrAddr(n.ParamIdx)
			val := nodeRegs[n.Inputs[0]]
			if vecWidth == 4 {
				srcQuad := allocRegQuad()
				for lane := 0; lane < 4; lane++ {
					asm.Emit(Instruction{
						Op:      OpSASSFADD,
						Word:    EncodeFADD(srcQuad+uint8(lane), val[lane], RegRZ),
						Defs:    []uint8{srcQuad + uint8(lane)},
						Uses:    []uint8{val[lane]},
						Latency: 4,
					})
				}
				asm.Emit(Instruction{
					Op:   OpSASSSTG128,
					Word: EncodeSTG(addr, srcQuad, true),
					Uses: []uint8{addr, addr + 1, srcQuad, srcQuad + 1, srcQuad + 2, srcQuad + 3},
				})
			} else {
				asm.Emit(Instruction{
					Op:   OpSASSSTG32,
					Word: EncodeSTG(addr, val[0], false),
					Uses: []uint8{addr, addr + 1, val[0]},
				})
			}

		default:
			return nil, fmt.Errorf("cubinjit: unsupported DAG op %d", n.Op)
		}
	}

	asm.Label("exit_label")
	asm.Emit(Instruction{
		Op:   OpSASSBSYNC,
		Word: EncodeBSYNC(0),
	})
	asm.Emit(Instruction{
		Op:   OpSASSEXIT,
		Word: EncodeEXIT(),
	})

	prog, code, err := asm.Assemble()
	if err != nil {
		return nil, err
	}

	regCount := uint32(regAlloc)
	if regCount < 16 {
		regCount = 16
	}
	if rem := regCount % 8; rem != 0 {
		regCount += 8 - rem
	}

	paramSpecs := make([]ParamSpec, len(params))
	for i, p := range params {
		paramSpecs[i] = ParamSpec{Name: p.Name, Size: p.Size, Align: p.Align}
	}

	cubin, err := EmitCubin(KernelSpec{
		Name:     activeDAG.Name,
		SM:       int(sm),
		RegCount: regCount,
		Params:   paramSpecs,
		Text:     code,
	})
	if err != nil {
		return nil, err
	}

	loadBits := 32
	if vecWidth == 4 {
		loadBits = 128
	}
	return &CompiledKernel{
		Name:          activeDAG.Name,
		SM:            sm,
		VectorWidth:   vecWidth,
		LoadWidthBits: loadBits,
		RegCount:      regCount,
		Params:        params,
		Program:       prog,
		Code:          code,
		Cubin:         cubin,
	}, nil
}

func broadcastReg(r uint8, width int) []uint8 {
	out := make([]uint8, width)
	for i := range out {
		out[i] = r
	}
	return out
}
