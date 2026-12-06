package sassaudit

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
)

const (
	ctrlStallShift    = 41
	ctrlYieldShift    = 45
	ctrlWriteBarShift = 46
	ctrlReadBarShift  = 49
	ctrlWaitMaskShift = 52
	ctrlReuseShift    = 58
	ctrlReservedShift = 62

	ctrlStallMask    = uint64(0xF)
	ctrlYieldMask    = uint64(0x1)
	ctrlBarMask      = uint64(0x7)
	ctrlWaitMask     = uint64(0x3F)
	ctrlReuseMask    = uint64(0xF)
	ctrlReservedMask = uint64(0x3)
	ctrlUpperMask    = ^((uint64(1) << ctrlStallShift) - 1)

	BarrierNone uint8 = 7
)

type ControlWord struct {
	Stall        uint8 `json:"stall"`
	Yield        bool  `json:"yield"`
	WriteBarrier uint8 `json:"write_barrier"`
	ReadBarrier  uint8 `json:"read_barrier"`
	WaitMask     uint8 `json:"wait_mask"`
	Reuse        uint8 `json:"reuse"`
	Reserved     uint8 `json:"reserved,omitempty"`
}

func ParseCtrl(hi uint64) ControlWord {
	return ControlWord{
		Stall:        uint8((hi >> ctrlStallShift) & ctrlStallMask),
		Yield:        ((hi >> ctrlYieldShift) & ctrlYieldMask) != 0,
		WriteBarrier: uint8((hi >> ctrlWriteBarShift) & ctrlBarMask),
		ReadBarrier:  uint8((hi >> ctrlReadBarShift) & ctrlBarMask),
		WaitMask:     uint8((hi >> ctrlWaitMaskShift) & ctrlWaitMask),
		Reuse:        uint8((hi >> ctrlReuseShift) & ctrlReuseMask),
		Reserved:     uint8((hi >> ctrlReservedShift) & ctrlReservedMask),
	}
}

func ParseCtrl128(_ uint64, hi uint64) ControlWord {
	return ParseCtrl(hi)
}

func ParseCtrlHex(raw string) (ControlWord, error) {
	trimmed := strings.TrimSpace(raw)
	trimmed = strings.TrimPrefix(trimmed, "0x")
	trimmed = strings.TrimPrefix(trimmed, "0X")
	if trimmed == "" {
		return ControlWord{}, fmt.Errorf("empty control word hex")
	}
	v, err := strconv.ParseUint(trimmed, 16, 64)
	if err != nil {
		return ControlWord{}, fmt.Errorf("parse control word %q: %w", raw, err)
	}
	return ParseCtrl(v), nil
}

func (c ControlWord) Delay() uint8 {
	return c.Stall
}

func (c ControlWord) B109() uint8 {
	if c.Yield {
		return 1
	}
	return 0
}

func (c ControlWord) HasWriteBarrier() bool {
	return c.WriteBarrier < 6
}

func (c ControlWord) HasReadBarrier() bool {
	return c.ReadBarrier < 6
}

func (c ControlWord) EncodeUpper() uint64 {
	var hi uint64
	hi |= (uint64(c.Stall) & ctrlStallMask) << ctrlStallShift
	if c.Yield {
		hi |= uint64(1) << ctrlYieldShift
	}
	hi |= (uint64(c.WriteBarrier) & ctrlBarMask) << ctrlWriteBarShift
	hi |= (uint64(c.ReadBarrier) & ctrlBarMask) << ctrlReadBarShift
	hi |= (uint64(c.WaitMask) & ctrlWaitMask) << ctrlWaitMaskShift
	hi |= (uint64(c.Reuse) & ctrlReuseMask) << ctrlReuseShift
	hi |= (uint64(c.Reserved) & ctrlReservedMask) << ctrlReservedShift
	return hi
}

func (c ControlWord) ApplyToUpper(hi uint64) uint64 {
	return (hi &^ ctrlUpperMask) | c.EncodeUpper()
}

func (c ControlWord) String() string {
	wr := "-"
	if c.HasWriteBarrier() {
		wr = strconv.Itoa(int(c.WriteBarrier))
	}
	rd := "-"
	if c.HasReadBarrier() {
		rd = strconv.Itoa(int(c.ReadBarrier))
	}
	return fmt.Sprintf("stall=%d yld=%d wr=%s rd=%s wait=0x%02x reuse=0x%x",
		c.Stall, c.B109(), wr, rd, c.WaitMask, c.Reuse)
}

type Instruction struct {
	PC          uint64      `json:"pc"`
	Predicate   string      `json:"predicate,omitempty"`
	RawOpcode   string      `json:"raw_opcode"`
	BaseOp      string      `json:"base_op"`
	Modifiers   []string    `json:"modifiers,omitempty"`
	Operands    string      `json:"operands,omitempty"`
	SourceFile  string      `json:"source_file,omitempty"`
	SourceLine  int         `json:"source_line,omitempty"`
	Label       string      `json:"label,omitempty"`
	EncLo       uint64      `json:"enc_lo,omitempty"`
	EncHi       uint64      `json:"enc_hi,omitempty"`
	HasEncoding bool        `json:"has_encoding,omitempty"`
	Ctrl        ControlWord `json:"ctrl,omitempty"`
	HasCtrl     bool        `json:"has_ctrl,omitempty"`
	LineNum     int         `json:"line_num"`
	RawLine     string      `json:"raw_line,omitempty"`
}

func (ins Instruction) HasModifier(mod string) bool {
	want := strings.ToUpper(strings.TrimSpace(mod))
	for _, m := range ins.Modifiers {
		if strings.EqualFold(m, want) {
			return true
		}
	}
	return false
}

type KernelDisasm struct {
	Name           string            `json:"name"`
	Arch           string            `json:"arch,omitempty"`
	RegCount       int               `json:"reg_count,omitempty"`
	LocalSizeBytes int               `json:"local_size_bytes,omitempty"`
	Labels         map[string]uint64 `json:"labels,omitempty"`
	Instructions   []Instruction     `json:"instructions"`
}

var (
	reTextBanner  = regexp.MustCompile(`//[-=*\s]*\.text\.([^\s-]+)`)
	reFuncHeader  = regexp.MustCompile(`^\s*Function\s*:\s*(\S+)`)
	reTypeFunc    = regexp.MustCompile(`^\s*\.type\s+([^\s,]+)\s*,\s*@function`)
	reArchLine    = regexp.MustCompile(`(?i)\b(sm_\d+[a-z]?)\b`)
	reRegCount    = regexp.MustCompile(`(?i)(?:REGCOUNT|Registers)\s*[:=]\s*(\d+)`)
	reLocalBytes  = regexp.MustCompile(`(?i)(?:CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES|LOCAL_SIZE_BYTES)\s*[:=]\s*(\d+)`)
	reSourceLoc   = regexp.MustCompile(`//##\s*File\s+"([^"]+)"\s*,\s*line\s+(\d+)`)
	reLabelLine   = regexp.MustCompile(`^\s*(\.?[A-Za-z_][A-Za-z0-9_.$]*)\s*:\s*$`)
	reInsnLine    = regexp.MustCompile(`^\s*/\*\s*([0-9a-fA-F]+)\s*\*/\s*(.+?)\s*;(?:\s*/\*\s*(.*?)\s*\*/)?\s*$`)
	reContHexLine = regexp.MustCompile(`^\s*/\*\s*(0[xX][0-9a-fA-F]+)\s*\*/\s*$`)
	reHexWord     = regexp.MustCompile(`0[xX][0-9a-fA-F]+`)
	reGPR         = regexp.MustCompile(`\bR(\d+)\b`)
)

func ParseDisasm(text string) ([]KernelDisasm, error) {
	lines := strings.Split(text, "\n")
	var kernels []KernelDisasm
	var cur *KernelDisasm
	var curArch string
	var curSourceFile string
	var curSourceLine int
	var pendingLabels []string

	ensureKernel := func(name string) *KernelDisasm {
		if cur != nil && cur.Name == name {
			return cur
		}
		kernels = append(kernels, KernelDisasm{
			Name:   name,
			Arch:   curArch,
			Labels: make(map[string]uint64),
		})
		cur = &kernels[len(kernels)-1]
		return cur
	}

	for idx, raw := range lines {
		lineNum := idx + 1
		line := strings.TrimRight(raw, "\r")
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			continue
		}

		if m := reSourceLoc.FindStringSubmatch(trimmed); m != nil {
			curSourceFile = m[1]
			curSourceLine, _ = strconv.Atoi(m[2])
			continue
		}

		if m := reTextBanner.FindStringSubmatch(trimmed); m != nil {
			ensureKernel(m[1])
			curSourceFile = ""
			curSourceLine = 0
			pendingLabels = nil
			continue
		}

		if m := reFuncHeader.FindStringSubmatch(trimmed); m != nil {
			ensureKernel(m[1])
			curSourceFile = ""
			curSourceLine = 0
			pendingLabels = nil
			continue
		}

		if m := reTypeFunc.FindStringSubmatch(trimmed); m != nil {
			if cur == nil || cur.Name != m[1] {
				ensureKernel(m[1])
			}
			continue
		}

		if strings.HasPrefix(trimmed, "//") || strings.HasPrefix(trimmed, ".") || strings.HasPrefix(trimmed, "code for ") {
			if m := reArchLine.FindStringSubmatch(trimmed); m != nil {
				curArch = strings.ToLower(m[1])
				if cur != nil && cur.Arch == "" {
					cur.Arch = curArch
				}
			}
			if m := reRegCount.FindStringSubmatch(trimmed); m != nil {
				if v, err := strconv.Atoi(m[1]); err == nil && cur != nil {
					cur.RegCount = v
				}
			}
			if m := reLocalBytes.FindStringSubmatch(trimmed); m != nil {
				if v, err := strconv.Atoi(m[1]); err == nil && cur != nil {
					cur.LocalSizeBytes = v
				}
			}
			if m := reLabelLine.FindStringSubmatch(trimmed); m != nil {
				lbl := m[1]
				if cur == nil || lbl != cur.Name {
					pendingLabels = append(pendingLabels, lbl)
				}
			}
			continue
		}

		if m := reContHexLine.FindStringSubmatch(trimmed); m != nil {
			if cur != nil && len(cur.Instructions) > 0 {
				last := &cur.Instructions[len(cur.Instructions)-1]
				if last.HasEncoding && !last.HasCtrl {
					if hi, err := strconv.ParseUint(strings.TrimPrefix(strings.TrimPrefix(m[1], "0x"), "0X"), 16, 64); err == nil {
						last.EncHi = hi
						last.Ctrl = ParseCtrl(hi)
						last.HasCtrl = true
					}
				}
			}
			continue
		}

		if m := reInsnLine.FindStringSubmatch(line); m != nil {
			if cur == nil {
				ensureKernel("<anonymous>")
			}
			pc, err := strconv.ParseUint(m[1], 16, 64)
			if err != nil {
				return nil, fmt.Errorf("line %d: invalid pc %q: %w", lineNum, m[1], err)
			}
			pred, rawOp, baseOp, mods, operands := splitInstructionBody(m[2])
			if rawOp == "" {
				continue
			}
			ins := Instruction{
				PC:         pc,
				Predicate:  pred,
				RawOpcode:  rawOp,
				BaseOp:     baseOp,
				Modifiers:  mods,
				Operands:   operands,
				SourceFile: curSourceFile,
				SourceLine: curSourceLine,
				LineNum:    lineNum,
				RawLine:    trimmed,
			}
			if len(pendingLabels) > 0 {
				ins.Label = pendingLabels[len(pendingLabels)-1]
				for _, lbl := range pendingLabels {
					cur.Labels[lbl] = pc
				}
				pendingLabels = nil
			}
			if encComment := strings.TrimSpace(m[3]); encComment != "" {
				hexWords := reHexWord.FindAllString(encComment, -1)
				if len(hexWords) >= 1 {
					if lo, err := parseHex64(hexWords[0]); err == nil {
						ins.EncLo = lo
						ins.HasEncoding = true
					}
				}
				if len(hexWords) >= 2 {
					if hi, err := parseHex64(hexWords[1]); err == nil {
						ins.EncHi = hi
						ins.Ctrl = ParseCtrl(hi)
						ins.HasCtrl = true
					}
				}
			}
			cur.Instructions = append(cur.Instructions, ins)
			continue
		}

		if m := reLabelLine.FindStringSubmatch(trimmed); m != nil {
			lbl := m[1]
			if cur == nil || lbl != cur.Name {
				pendingLabels = append(pendingLabels, lbl)
			}
		}
	}

	return kernels, nil
}

func parseHex64(s string) (uint64, error) {
	s = strings.TrimSpace(s)
	s = strings.TrimPrefix(s, "0x")
	s = strings.TrimPrefix(s, "0X")
	return strconv.ParseUint(s, 16, 64)
}

func splitInstructionBody(body string) (pred, rawOp, baseOp string, mods []string, operands string) {
	s := strings.TrimSpace(body)
	if s == "" {
		return "", "", "", nil, ""
	}
	if strings.HasPrefix(s, "@") {
		sp := strings.IndexAny(s, " \t")
		if sp < 0 {
			return s, "", "", nil, ""
		}
		pred = s[:sp]
		s = strings.TrimSpace(s[sp+1:])
	}
	sp := strings.IndexAny(s, " \t")
	if sp < 0 {
		rawOp = s
	} else {
		rawOp = s[:sp]
		operands = strings.TrimSpace(s[sp+1:])
	}
	rawOp = strings.ToUpper(rawOp)
	parts := strings.Split(rawOp, ".")
	baseOp = parts[0]
	if len(parts) > 1 {
		mods = parts[1:]
	}
	return pred, rawOp, baseOp, mods, operands
}

func EstimateRegCount(insns []Instruction) int {
	maxReg := -1
	for _, ins := range insns {
		if ins.Operands == "" {
			continue
		}
		matches := reGPR.FindAllStringSubmatch(ins.Operands, -1)
		for _, m := range matches {
			n, err := strconv.Atoi(m[1])
			if err == nil && n < 255 && n > maxReg {
				maxReg = n
			}
		}
	}
	if maxReg < 0 {
		return 0
	}
	return maxReg + 1
}
