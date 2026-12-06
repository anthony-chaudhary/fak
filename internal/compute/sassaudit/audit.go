package sassaudit

import (
	"encoding/json"
	"fmt"
	"sort"
	"strconv"
	"strings"
)

const (
	ReportSchemaVersion       = "fak.sassaudit.report/v1"
	DefaultMinVerifySASSInsns = 50
)

type Severity string

const (
	SeverityError   Severity = "error"
	SeverityWarning Severity = "warning"
	SeverityInfo    Severity = "info"
)

type RuleID string

const (
	RuleNoI2FU64        RuleID = "NO_I2F_U64_IN_HOT_DECODE"
	RuleNoFP64Promotion RuleID = "NO_FP64_PROMOTION"
	RuleZeroLocalSpill  RuleID = "ZERO_LOCAL_SPILL_LDL_STL"
	RuleNarrowLDG       RuleID = "NARROW_LDG_ADVISORY"
	RuleRegCountBudget  RuleID = "REGCOUNT_BUDGET"
	RuleInsnCountBudget RuleID = "INSNCOUNT_BUDGET"
	RuleVerifySASSFold  RuleID = "VERIFY_SASS_FOLD_WARNING"
)

type KernelAttributes struct {
	RegCount        int `json:"reg_count,omitempty"`
	LocalSizeBytes  int `json:"local_size_bytes,omitempty"`
	SharedSizeBytes int `json:"shared_size_bytes,omitempty"`
}

type KernelBaseline struct {
	Kernel        string `json:"kernel"`
	MaxRegs       int    `json:"max_regs,omitempty"`
	MaxInsns      int    `json:"max_insns,omitempty"`
	MaxLocalBytes int    `json:"max_local_bytes,omitempty"`
}

type Waiver struct {
	Kernel        string `json:"kernel"`
	RuleID        RuleID `json:"rule_id"`
	Justification string `json:"justification"`
}

type AuditConfig struct {
	HotKernels         []string                    `json:"hot_kernels,omitempty"`
	Baselines          map[string]KernelBaseline   `json:"baselines,omitempty"`
	Attributes         map[string]KernelAttributes `json:"attributes,omitempty"`
	Waivers            []Waiver                    `json:"waivers,omitempty"`
	DefaultRegBudget   int                         `json:"default_reg_budget,omitempty"`
	DefaultInsnBudget  int                         `json:"default_insn_budget,omitempty"`
	MinVerifySASSInsns int                         `json:"min_verify_sass_insns,omitempty"`
	CheckFoldAll       bool                        `json:"check_fold_all,omitempty"`
	FailOnWarning      bool                        `json:"fail_on_warning,omitempty"`
}

type CtrlStats struct {
	DecodedCount      int `json:"decoded_count"`
	TotalStallCycles  int `json:"total_stall_cycles"`
	MaxStall          int `json:"max_stall"`
	YieldCount        int `json:"yield_count"`
	WriteBarrierCount int `json:"write_barrier_count"`
	ReadBarrierCount  int `json:"read_barrier_count"`
	WaitBarrierCount  int `json:"wait_barrier_count"`
	ReuseCount        int `json:"reuse_count"`
}

type KernelSummary struct {
	Name           string    `json:"name"`
	Arch           string    `json:"arch,omitempty"`
	InsnCount      int       `json:"insn_count"`
	RegCount       int       `json:"reg_count"`
	LocalSizeBytes int       `json:"local_size_bytes"`
	LoopCount      int       `json:"loop_count"`
	FindingCount   int       `json:"finding_count"`
	Ctrl           CtrlStats `json:"ctrl"`
}

type Finding struct {
	RuleID       RuleID   `json:"rule_id"`
	Severity     Severity `json:"severity"`
	Kernel       string   `json:"kernel"`
	PC           uint64   `json:"pc,omitempty"`
	LineNum      int      `json:"line_num,omitempty"`
	Opcode       string   `json:"opcode,omitempty"`
	SourceFile   string   `json:"source_file,omitempty"`
	SourceLine   int      `json:"source_line,omitempty"`
	Message      string   `json:"message"`
	Waived       bool     `json:"waived,omitempty"`
	WaiverReason string   `json:"waiver_reason,omitempty"`
}

type AuditReport struct {
	SchemaVersion string          `json:"schema_version"`
	Passed        bool            `json:"passed"`
	ErrorCount    int             `json:"error_count"`
	WarningCount  int             `json:"warning_count"`
	WaivedCount   int             `json:"waived_count"`
	Kernels       []KernelSummary `json:"kernels"`
	Findings      []Finding       `json:"findings"`
}

func (r *AuditReport) JSON() ([]byte, error) {
	return json.MarshalIndent(r, "", "  ")
}

func (r *AuditReport) FormatText() string {
	var b strings.Builder
	status := "PASS"
	if !r.Passed {
		status = "FAIL"
	}
	fmt.Fprintf(&b, "sassaudit %s: kernels=%d errors=%d warnings=%d waived=%d\n",
		status, len(r.Kernels), r.ErrorCount, r.WarningCount, r.WaivedCount)
	for _, f := range r.Findings {
		tag := strings.ToUpper(string(f.Severity))
		if f.Waived {
			tag = "WAIVED"
		}
		fmt.Fprintf(&b, "  [%s] %s kernel=%s pc=0x%04x op=%s: %s",
			tag, f.RuleID, f.Kernel, f.PC, f.Opcode, f.Message)
		if f.Waived && f.WaiverReason != "" {
			fmt.Fprintf(&b, " (waiver: %s)", f.WaiverReason)
		}
		b.WriteByte('\n')
	}
	return b.String()
}

func AuditDisasm(text string, cfg AuditConfig) (*AuditReport, error) {
	kernels, err := ParseDisasm(text)
	if err != nil {
		return nil, err
	}
	return AuditKernels(kernels, cfg), nil
}

func AuditKernels(kernels []KernelDisasm, cfg AuditConfig) *AuditReport {
	report := &AuditReport{
		SchemaVersion: ReportSchemaVersion,
		Kernels:       make([]KernelSummary, 0, len(kernels)),
		Findings:      make([]Finding, 0),
	}

	hotSet := make(map[string]struct{}, len(cfg.HotKernels))
	for _, name := range cfg.HotKernels {
		if trimmed := strings.TrimSpace(name); trimmed != "" {
			hotSet[trimmed] = struct{}{}
		}
	}

	minFoldInsns := cfg.MinVerifySASSInsns
	if minFoldInsns <= 0 {
		minFoldInsns = DefaultMinVerifySASSInsns
	}

	for _, k := range kernels {
		if len(hotSet) > 0 {
			if _, ok := hotSet[k.Name]; !ok {
				continue
			}
		}

		attr := cfg.Attributes[k.Name]
		regCount := attr.RegCount
		if regCount <= 0 {
			regCount = k.RegCount
		}
		if regCount <= 0 {
			regCount = EstimateRegCount(k.Instructions)
		}
		localBytes := attr.LocalSizeBytes
		if localBytes <= 0 {
			localBytes = k.LocalSizeBytes
		}

		loops := detectLoopRanges(k)
		ctrlStats := summarizeCtrl(k.Instructions)

		var kFindings []Finding
		addFinding := func(f Finding) {
			if reason, waived := matchWaiver(cfg.Waivers, f.Kernel, f.RuleID); waived {
				f.Waived = true
				f.WaiverReason = reason
			}
			kFindings = append(kFindings, f)
		}

		for _, ins := range k.Instructions {
			if isI2FU64(ins) {
				addFinding(Finding{
					RuleID:     RuleNoI2FU64,
					Severity:   SeverityError,
					Kernel:     k.Name,
					PC:         ins.PC,
					LineNum:    ins.LineNum,
					Opcode:     ins.RawOpcode,
					SourceFile: ins.SourceFile,
					SourceLine: ins.SourceLine,
					Message:    fmt.Sprintf("64-bit integer-to-float conversion %s causes 2x-3.5x decode slowdown (PHL-207-d2d9b7)", ins.RawOpcode),
				})
			}

			if isFP64Promotion(ins) {
				addFinding(Finding{
					RuleID:     RuleNoFP64Promotion,
					Severity:   SeverityError,
					Kernel:     k.Name,
					PC:         ins.PC,
					LineNum:    ins.LineNum,
					Opcode:     ins.RawOpcode,
					SourceFile: ins.SourceFile,
					SourceLine: ins.SourceLine,
					Message:    fmt.Sprintf("accidental FP64 instruction %s emitted in hot kernel", ins.RawOpcode),
				})
			}

			if isLocalSpillOp(ins) {
				addFinding(Finding{
					RuleID:     RuleZeroLocalSpill,
					Severity:   SeverityError,
					Kernel:     k.Name,
					PC:         ins.PC,
					LineNum:    ins.LineNum,
					Opcode:     ins.RawOpcode,
					SourceFile: ins.SourceFile,
					SourceLine: ins.SourceLine,
					Message:    fmt.Sprintf("local memory spill instruction %s detected", ins.RawOpcode),
				})
			}

			if isNarrowLDG(ins) && inAnyLoop(ins.PC, loops) {
				addFinding(Finding{
					RuleID:     RuleNarrowLDG,
					Severity:   SeverityWarning,
					Kernel:     k.Name,
					PC:         ins.PC,
					LineNum:    ins.LineNum,
					Opcode:     ins.RawOpcode,
					SourceFile: ins.SourceFile,
					SourceLine: ins.SourceLine,
					Message:    fmt.Sprintf("narrow global load %s inside loop; prefer vectorized LDG.E.128 or LDG.E.64", ins.RawOpcode),
				})
			}
		}

		base, hasBase := cfg.Baselines[k.Name]
		maxLocal := 0
		if hasBase && base.MaxLocalBytes > 0 {
			maxLocal = base.MaxLocalBytes
		}
		if localBytes > maxLocal {
			addFinding(Finding{
				RuleID:   RuleZeroLocalSpill,
				Severity: SeverityError,
				Kernel:   k.Name,
				Opcode:   "CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES",
				Message:  fmt.Sprintf("local memory spill size %d bytes exceeds budget %d bytes", localBytes, maxLocal),
			})
		}

		regBudget := cfg.DefaultRegBudget
		if hasBase && base.MaxRegs > 0 {
			regBudget = base.MaxRegs
		}
		if regBudget > 0 && regCount > regBudget {
			addFinding(Finding{
				RuleID:   RuleRegCountBudget,
				Severity: SeverityError,
				Kernel:   k.Name,
				Opcode:   "REGCOUNT",
				Message:  fmt.Sprintf("register count %d exceeds baseline budget %d", regCount, regBudget),
			})
		}

		insnBudget := cfg.DefaultInsnBudget
		if hasBase && base.MaxInsns > 0 {
			insnBudget = base.MaxInsns
		}
		if insnBudget > 0 && len(k.Instructions) > insnBudget {
			addFinding(Finding{
				RuleID:   RuleInsnCountBudget,
				Severity: SeverityError,
				Kernel:   k.Name,
				Opcode:   "INSNCOUNT",
				Message:  fmt.Sprintf("instruction count %d exceeds baseline budget %d", len(k.Instructions), insnBudget),
			})
		}

		if (cfg.CheckFoldAll || isMicrobenchKernelName(k.Name)) && len(k.Instructions) < minFoldInsns {
			addFinding(Finding{
				RuleID:   RuleVerifySASSFold,
				Severity: SeverityWarning,
				Kernel:   k.Name,
				Opcode:   "VERIFY_SASS",
				Message:  fmt.Sprintf("kernel has %d SASS instructions (< %d); possible ptxas constant folding", len(k.Instructions), minFoldInsns),
			})
		}

		activeCount := 0
		for _, f := range kFindings {
			if f.Waived {
				report.WaivedCount++
			} else {
				activeCount++
				switch f.Severity {
				case SeverityError:
					report.ErrorCount++
				case SeverityWarning:
					report.WarningCount++
				}
			}
			report.Findings = append(report.Findings, f)
		}

		report.Kernels = append(report.Kernels, KernelSummary{
			Name:           k.Name,
			Arch:           k.Arch,
			InsnCount:      len(k.Instructions),
			RegCount:       regCount,
			LocalSizeBytes: localBytes,
			LoopCount:      len(loops),
			FindingCount:   activeCount,
			Ctrl:           ctrlStats,
		})
	}

	sort.Slice(report.Findings, func(i, j int) bool {
		a, b := report.Findings[i], report.Findings[j]
		if a.Kernel != b.Kernel {
			return a.Kernel < b.Kernel
		}
		if a.PC != b.PC {
			return a.PC < b.PC
		}
		if a.LineNum != b.LineNum {
			return a.LineNum < b.LineNum
		}
		return a.RuleID < b.RuleID
	})

	report.Passed = report.ErrorCount == 0 && (!cfg.FailOnWarning || report.WarningCount == 0)
	return report
}

type loopRange struct {
	startPC uint64
	endPC   uint64
}

func detectLoopRanges(k KernelDisasm) []loopRange {
	var loops []loopRange
	for _, ins := range k.Instructions {
		if ins.BaseOp != "BRA" && ins.BaseOp != "BRX" {
			continue
		}
		for _, tok := range strings.Fields(ins.Operands) {
			tok = strings.Trim(tok, ",;`()")
			if tok == "" {
				continue
			}
			if targetPC, ok := k.Labels[tok]; ok && targetPC <= ins.PC {
				loops = append(loops, loopRange{startPC: targetPC, endPC: ins.PC})
				continue
			}
			if strings.HasPrefix(tok, "0x") || strings.HasPrefix(tok, "0X") {
				if targetPC, err := strconv.ParseUint(tok[2:], 16, 64); err == nil && targetPC <= ins.PC {
					loops = append(loops, loopRange{startPC: targetPC, endPC: ins.PC})
				}
			}
		}
	}
	return loops
}

func inAnyLoop(pc uint64, loops []loopRange) bool {
	for _, lr := range loops {
		if pc >= lr.startPC && pc <= lr.endPC {
			return true
		}
	}
	return false
}

func isI2FU64(ins Instruction) bool {
	if ins.BaseOp != "I2F" {
		return false
	}
	return ins.HasModifier("U64") || ins.HasModifier("S64")
}

func isFP64Promotion(ins Instruction) bool {
	switch ins.BaseOp {
	case "DMUL", "DFMA", "DADD", "DSETP", "DMNMX", "DRCP", "DSQRT":
		return true
	case "I2F", "F2F", "F2I", "I2I":
		return ins.HasModifier("F64")
	default:
		return false
	}
}

func isLocalSpillOp(ins Instruction) bool {
	return ins.BaseOp == "LDL" || ins.BaseOp == "STL"
}

func isNarrowLDG(ins Instruction) bool {
	if ins.BaseOp != "LDG" {
		return false
	}
	if ins.HasModifier("128") || ins.HasModifier("64") {
		return false
	}
	return true
}

func isMicrobenchKernelName(name string) bool {
	lower := strings.ToLower(name)
	for _, token := range []string{"_lat", "_tput", "_bench", "_micro"} {
		if strings.Contains(lower, token) {
			return true
		}
	}
	return false
}

func matchWaiver(waivers []Waiver, kernel string, ruleID RuleID) (string, bool) {
	for _, w := range waivers {
		if w.RuleID != ruleID {
			continue
		}
		if w.Kernel != "*" && w.Kernel != kernel {
			continue
		}
		reason := strings.TrimSpace(w.Justification)
		if reason == "" {
			continue
		}
		return reason, true
	}
	return "", false
}

func summarizeCtrl(insns []Instruction) CtrlStats {
	var stats CtrlStats
	for _, ins := range insns {
		if !ins.HasCtrl {
			continue
		}
		stats.DecodedCount++
		stall := int(ins.Ctrl.Stall)
		stats.TotalStallCycles += stall
		if stall > stats.MaxStall {
			stats.MaxStall = stall
		}
		if ins.Ctrl.Yield {
			stats.YieldCount++
		}
		if ins.Ctrl.HasWriteBarrier() {
			stats.WriteBarrierCount++
		}
		if ins.Ctrl.HasReadBarrier() {
			stats.ReadBarrierCount++
		}
		if ins.Ctrl.WaitMask != 0 {
			stats.WaitBarrierCount++
		}
		if ins.Ctrl.Reuse != 0 {
			stats.ReuseCount++
		}
	}
	return stats
}
