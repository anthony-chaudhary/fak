package cubinjit

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
)

const (
	ctrlShiftDelay    = 41
	ctrlShiftB109     = 45
	ctrlShiftOutSlot  = 46
	ctrlShiftInSlot   = 49
	ctrlShiftWaitMask = 52
	ctrlShiftReuse    = 58

	ctrlPayloadMaskHi uint64 = (1 << 41) - 1

	NoBarrierSlot uint8 = 7
	AllSlotsMask  uint8 = 0x3f

	OpLDG  uint16 = 0x981
	OpBSSY uint16 = 0x945
)

var (
	TemplateLDC32  = InstructionWord{Lo: 0x0000df00ff017b82, Hi: 0x0000000000000800}
	TemplateLDC64  = InstructionWord{Lo: 0x0000e000ff027b82, Hi: 0x0000000000000a00}
	TemplateLDCU64 = InstructionWord{Lo: 0x00006b00ff0477ac, Hi: 0x0000000800000a00}
	TemplateS2R    = InstructionWord{Lo: 0x0000000000077919, Hi: 0x0000000000002100}
	TemplateIMAD   = InstructionWord{Lo: 0x0000000607007224, Hi: 0x000000078e02ff00}
	TemplateIADD3  = InstructionWord{Lo: 0x0000000607067210, Hi: 0x00000007ffe0ff00}
	TemplateFADD   = InstructionWord{Lo: 0x0000000908097221, Hi: 0x0000000000000000}
	TemplateFMUL   = InstructionWord{Lo: 0x0000000900087220, Hi: 0x0000000040000000}
	TemplateFFMA   = InstructionWord{Lo: 0x0000000809097223, Hi: 0x0000000000000000}
	TemplateLDG    = InstructionWord{Lo: 0x0000000402007981, Hi: 0x0000000c1e190000}
	TemplateSTG    = InstructionWord{Lo: 0x0000000d02007986, Hi: 0x0000000c10190400}
	TemplateBSSY   = InstructionWord{Lo: 0x0000008000007945, Hi: 0x0000000380020000}
	TemplateBSYNC  = InstructionWord{Lo: 0x0000000000007941, Hi: 0x0000000380020000}
	TemplateBRA    = InstructionWord{Lo: 0xfffffffc00fc7947, Hi: 0x0000000383ffffff}
	TemplateEXIT   = InstructionWord{Lo: 0x000000000000794d, Hi: 0x0000000380000000}
)

type ParamSpec struct {
	Name  string
	Size  uint16
	Align uint16
}

type ControlWord struct {
	Delay    uint8
	B109     bool
	OutSlot  uint8
	InSlot   uint8
	WaitMask uint8
	Reuse    uint8
}

func NewControlWord(delay, outSlot, inSlot, waitMask uint8) ControlWord {
	return ControlWord{
		Delay:    delay & 0x0f,
		B109:     (delay & 0x0f) < 12,
		OutSlot:  outSlot & 0x07,
		InSlot:   inSlot & 0x07,
		WaitMask: waitMask & 0x3f,
	}
}

func (c ControlWord) PackHi() uint64 {
	var hi uint64
	hi |= uint64(c.Delay&0x0f) << ctrlShiftDelay
	if c.B109 {
		hi |= 1 << ctrlShiftB109
	}
	hi |= uint64(c.OutSlot&0x07) << ctrlShiftOutSlot
	hi |= uint64(c.InSlot&0x07) << ctrlShiftInSlot
	hi |= uint64(c.WaitMask&0x3f) << ctrlShiftWaitMask
	hi |= uint64(c.Reuse&0x0f) << ctrlShiftReuse
	return hi
}

func UnpackControlWord(hi uint64) ControlWord {
	return ControlWord{
		Delay:    uint8((hi >> ctrlShiftDelay) & 0x0f),
		B109:     ((hi >> ctrlShiftB109) & 1) != 0,
		OutSlot:  uint8((hi >> ctrlShiftOutSlot) & 0x07),
		InSlot:   uint8((hi >> ctrlShiftInSlot) & 0x07),
		WaitMask: uint8((hi >> ctrlShiftWaitMask) & 0x3f),
		Reuse:    uint8((hi >> ctrlShiftReuse) & 0x0f),
	}
}

type InstructionWord struct {
	Lo uint64
	Hi uint64
}

func PackInstruction(lo, hi uint64, ctrl ControlWord) InstructionWord {
	return InstructionWord{
		Lo: lo,
		Hi: (hi & ctrlPayloadMaskHi) | ctrl.PackHi(),
	}
}

func (w InstructionWord) WithControl(ctrl ControlWord) InstructionWord {
	return PackInstruction(w.Lo, w.Hi, ctrl)
}

func (w InstructionWord) Control() ControlWord {
	return UnpackControlWord(w.Hi)
}

func (w InstructionWord) Opcode() uint16 {
	return uint16(w.Lo & 0x0fff)
}

func (w InstructionWord) Bytes() [16]byte {
	var b [16]byte
	binary.LittleEndian.PutUint64(b[0:8], w.Lo)
	binary.LittleEndian.PutUint64(b[8:16], w.Hi)
	return b
}

func PackBitField(w InstructionWord, loBit, width uint, val uint64) InstructionWord {
	if width == 0 || width > 64 || loBit >= 128 {
		return w
	}
	var mask uint64
	if width == 64 {
		mask = ^uint64(0)
	} else {
		mask = (uint64(1) << width) - 1
	}
	v := val & mask
	if loBit < 64 {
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
	hiBit := loBit - 64
	hiWidth := min(width, 64-hiBit)
	var hiMask uint64
	if hiWidth == 64 {
		hiMask = ^uint64(0)
	} else {
		hiMask = ((uint64(1) << hiWidth) - 1) << hiBit
	}
	w.Hi = (w.Hi & ^hiMask) | ((v << hiBit) & hiMask)
	return w
}

func EncodeInstructions(insns []InstructionWord) []byte {
	out := make([]byte, len(insns)*16)
	for i, insn := range insns {
		b := insn.Bytes()
		copy(out[i*16:(i+1)*16], b[:])
	}
	return out
}

func PatchBranchTarget(insns []InstructionWord, insnIdx, targetIdx int, isBSSY bool) error {
	if insnIdx < 0 || insnIdx >= len(insns) {
		return fmt.Errorf("%w: branch index %d out of range [0,%d)", ErrInvalidSpec, insnIdx, len(insns))
	}
	if targetIdx < 0 || targetIdx > len(insns) {
		return fmt.Errorf("%w: branch target %d out of range [0,%d]", ErrInvalidSpec, targetIdx, len(insns))
	}
	delta := int64(targetIdx - (insnIdx + 1))
	w := insns[insnIdx]
	if isBSSY {
		insns[insnIdx] = PackBitField(w, 32, 32, uint64(uint32(int32(delta*16))))
		return nil
	}
	off := uint64(delta * 4)
	w = PackBitField(w, 16, 8, off&0xff)
	w = PackBitField(w, 34, 48, (off>>8)&((uint64(1)<<48)-1))
	insns[insnIdx] = w
	return nil
}

func LayoutParams(params []ParamSpec) ([]uint16, uint16, error) {
	offsets := make([]uint16, len(params))
	var cur uint32
	for i, p := range params {
		if p.Size == 0 {
			return nil, 0, fmt.Errorf("%w: param %d (%q) has zero size", ErrInvalidSpec, i, p.Name)
		}
		align := p.Align
		if align == 0 {
			align = p.Size
		}
		cur = alignUpU32(cur, uint32(align))
		if cur+uint32(p.Size) > 0xffff {
			return nil, 0, fmt.Errorf("%w: param buffer exceeds 64 KiB", ErrInvalidSpec)
		}
		offsets[i] = uint16(cur)
		cur += uint32(p.Size)
	}
	return offsets, uint16(cur), nil
}

type KernelSpec struct {
	Name         string
	SM           int
	RegCount     uint32
	SharedBytes  uint32
	Params       []ParamSpec
	Instructions []InstructionWord
	Text         []byte
}

func EmitCubin(spec KernelSpec) ([]byte, error) {
	cubin, _, err := EmitCubinWithDigest(spec)
	return cubin, err
}

func EmitCubinWithDigest(spec KernelSpec) ([]byte, string, error) {
	if spec.Name == "" {
		return nil, "", fmt.Errorf("%w: empty kernel name", ErrInvalidSpec)
	}
	if spec.SM <= 0 || spec.SM > 255 {
		return nil, "", fmt.Errorf("%w: invalid SM %d", ErrInvalidSpec, spec.SM)
	}
	if spec.RegCount == 0 {
		return nil, "", fmt.Errorf("%w: RegCount must be > 0", ErrInvalidSpec)
	}

	var text []byte
	switch {
	case len(spec.Text) > 0 && len(spec.Instructions) > 0:
		return nil, "", fmt.Errorf("%w: specify either Text or Instructions, not both", ErrInvalidSpec)
	case len(spec.Text) > 0:
		if len(spec.Text)%16 != 0 {
			return nil, "", fmt.Errorf("%w: Text length %d not a multiple of 16", ErrInvalidSpec, len(spec.Text))
		}
		text = append([]byte(nil), spec.Text...)
	case len(spec.Instructions) > 0:
		text = EncodeInstructions(spec.Instructions)
	default:
		return nil, "", fmt.Errorf("%w: empty kernel body", ErrInvalidSpec)
	}

	offsets, total, err := LayoutParams(spec.Params)
	if err != nil {
		return nil, "", err
	}

	cubin := serializeCubinELF(spec, text, offsets, total)
	sum := sha256.Sum256(text)
	return cubin, hex.EncodeToString(sum[:]), nil
}
