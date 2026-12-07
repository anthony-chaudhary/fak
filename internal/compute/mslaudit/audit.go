package mslaudit

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

const (
	ReportSchemaVersion   = "fak.mslaudit.report/v1"
	AGXSIMDWidth          = 32
	DefaultMaxEstFP32Regs = 32
	DefaultMaxTGMemBytes  = 32768
)

type Severity string

const (
	SeverityError   Severity = "error"
	SeverityWarning Severity = "warning"
	SeverityInfo    Severity = "info"
)

type RuleID string

const (
	RuleFP64Banned           RuleID = "AGX_FP64_BANNED"
	RuleHighGPRPressure      RuleID = "AGX_HIGH_GPR_PRESSURE"
	RuleMissingConstantHoist RuleID = "AGX_MISSING_CONSTANT_HOIST"
	RuleScalarInnerDequant   RuleID = "AGX_SCALAR_INNER_DEQUANT"
	RuleSIMDAlignment        RuleID = "AGX_SIMD_ALIGNMENT"
	RuleTGMemLimit           RuleID = "AGX_TG_MEM_LIMIT"
)

type Waiver struct {
	Kernel        string `json:"kernel"`
	RuleID        RuleID `json:"rule_id"`
	Justification string `json:"justification"`
}

type AuditConfig struct {
	HotKernels       []string       `json:"hot_kernels,omitempty"`
	Waivers          []Waiver       `json:"waivers,omitempty"`
	MaxEstFP32Regs   int            `json:"max_est_fp32_regs,omitempty"`
	MaxTGMemBytes    int            `json:"max_tg_mem_bytes,omitempty"`
	ThreadgroupSizes map[string]int `json:"threadgroup_sizes,omitempty"`
	FailOnWarning    bool           `json:"fail_on_warning,omitempty"`
}

type KernelSummary struct {
	Name          string `json:"name"`
	SourceFile    string `json:"source_file,omitempty"`
	IsKernel      bool   `json:"is_kernel"`
	StartLine     int    `json:"start_line"`
	EndLine       int    `json:"end_line"`
	EstFP32Regs   int    `json:"est_fp32_regs"`
	StaticTGBytes int    `json:"static_tg_bytes"`
	FindingCount  int    `json:"finding_count"`
}

type Finding struct {
	RuleID       RuleID   `json:"rule_id"`
	Severity     Severity `json:"severity"`
	Kernel       string   `json:"kernel"`
	SourceFile   string   `json:"source_file,omitempty"`
	LineNum      int      `json:"line_num,omitempty"`
	Snippet      string   `json:"snippet,omitempty"`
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

var (
	reFP64Token       = regexp.MustCompile(`\bdouble(?:[234](?:x[234])?)?\b`)
	reBufferAttr      = regexp.MustCompile(`\[\[\s*buffer\s*\(\s*\d+\s*\)\s*\]\]`)
	reConstantQual    = regexp.MustCompile(`\bconstant\b`)
	reDeviceOrTGQual  = regexp.MustCompile(`\b(?:device|threadgroup)\b`)
	reParamStructPtr  = regexp.MustCompile(`\bdevice\s+const\s+[A-Za-z_][A-Za-z0-9_]*(?:Params|Shape|Config|Args|Meta)\s*\*`)
	reLocalDecl       = regexp.MustCompile(`^\s*(?:const\s+|thread\s+)*((?:float|half|bfloat|int|uint|short|ushort|long|ulong)(?:[234](?:x[234])?)?)\s+(.+);$`)
	reTGArrayDecl     = regexp.MustCompile(`\bthreadgroup\s+([A-Za-z_][A-Za-z0-9_]*)\s+[A-Za-z_][A-Za-z0-9_]*\s*\[([^\]]+)\](?:\s*\[([^\]]+)\])?`)
	reForLoop         = regexp.MustCompile(`\bfor\s*\(`)
	reInnerLoopBound  = regexp.MustCompile(`(?:<\s*(?:16|32|64|128)|<=\s*(?:15|31|63|127))\b`)
	reScalarDequantOp = regexp.MustCompile(`(?:&\s*(?:0x0*[fF]|15|0x000[fF]|0x[fF]000)|>>\s*4\b|\(\s*(?:float|int)\s*\)\s*(?:wb|blk\.qs|q[A-Za-z0-9_]*\[|xb\[)|\bblk\.qs\s*\[|\(\s*float\s*\)\s*\(\s*q[A-Za-z0-9_]*\s*\[)`)
	reVectorLoadToken = regexp.MustCompile(`\b(?:uint4|uchar4|char4|half4|float4|ushort4|short4|packed_uchar4|packed_char4|simdgroup_load)\b`)
	reArrayDimSuffix  = regexp.MustCompile(`\[\s*([^\]]+)\s*\]`)
	reConstexprPrefix = regexp.MustCompile(`^\s*constexpr\b`)
)

func (r *AuditReport) JSON() ([]byte, error) {
	return json.MarshalIndent(r, "", "  ")
}

func (r *AuditReport) FormatText() string {
	var b strings.Builder
	status := "PASS"
	if !r.Passed {
		status = "FAIL"
	}
	fmt.Fprintf(&b, "mslaudit %s: kernels=%d errors=%d warnings=%d waived=%d\n",
		status, len(r.Kernels), r.ErrorCount, r.WarningCount, r.WaivedCount)
	for _, f := range r.Findings {
		tag := strings.ToUpper(string(f.Severity))
		if f.Waived {
			tag = "WAIVED"
		}
		fmt.Fprintf(&b, "  [%s] %s kernel=%s file=%s:%d: %s",
			tag, f.RuleID, f.Kernel, f.SourceFile, f.LineNum, f.Message)
		if f.Waived && f.WaiverReason != "" {
			fmt.Fprintf(&b, " (waiver: %s)", f.WaiverReason)
		}
		b.WriteByte('\n')
	}
	return b.String()
}

func AuditSource(source, filename string, cfg AuditConfig) *AuditReport {
	ps := ParseMSL(source, filename)
	return auditParsedSources([]ParsedSource{ps}, cfg)
}

func AuditFile(path string, cfg AuditConfig) (*AuditReport, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return AuditSource(string(raw), filepath.ToSlash(path), cfg), nil
}

func AuditDir(dir string, cfg AuditConfig) (*AuditReport, error) {
	var paths []string
	err := filepath.WalkDir(dir, func(p string, d os.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if d.IsDir() {
			return nil
		}
		ext := strings.ToLower(filepath.Ext(p))
		if ext == ".metal" || ext == ".m" || ext == ".mm" {
			paths = append(paths, p)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	sort.Strings(paths)
	parsed := make([]ParsedSource, 0, len(paths))
	for _, p := range paths {
		raw, readErr := os.ReadFile(p)
		if readErr != nil {
			return nil, readErr
		}
		parsed = append(parsed, ParseMSL(string(raw), filepath.ToSlash(p)))
	}
	return auditParsedSources(parsed, cfg), nil
}

func auditParsedSources(sources []ParsedSource, cfg AuditConfig) *AuditReport {
	report := &AuditReport{
		SchemaVersion: ReportSchemaVersion,
		Kernels:       make([]KernelSummary, 0),
		Findings:      make([]Finding, 0),
	}

	hotSet := make(map[string]struct{}, len(cfg.HotKernels))
	for _, name := range cfg.HotKernels {
		if trimmed := strings.TrimSpace(name); trimmed != "" {
			hotSet[trimmed] = struct{}{}
		}
	}

	maxRegs := cfg.MaxEstFP32Regs
	if maxRegs <= 0 {
		maxRegs = DefaultMaxEstFP32Regs
	}
	maxTGBytes := cfg.MaxTGMemBytes
	if maxTGBytes <= 0 {
		maxTGBytes = DefaultMaxTGMemBytes
	}

	for _, ps := range sources {
		for _, tc := range ps.TGSizeConsts {
			if tc.Value > 0 && tc.Value%AGXSIMDWidth != 0 {
				appendFinding(report, cfg.Waivers, Finding{
					RuleID:     RuleSIMDAlignment,
					Severity:   SeverityError,
					Kernel:     "<module>",
					SourceFile: ps.SourceFile,
					LineNum:    tc.LineNum,
					Snippet:    fmt.Sprintf("%s=%d", tc.Name, tc.Value),
					Message:    fmt.Sprintf("threadgroup size constant %s=%d is not a multiple of AGX SIMD width %d", tc.Name, tc.Value, AGXSIMDWidth),
				})
			}
		}

		for _, blk := range ps.Blocks {
			stripped := stripCommentsAndStrings(blk.source)
			lines := strings.Split(stripped, "\n")
			for idx, line := range lines {
				if m := reFP64Token.FindString(line); m != "" {
					lineNum := blk.startLine + idx
					owner := findEnclosingUnit(ps.Units, lineNum)
					if len(hotSet) > 0 && owner != "<module>" {
						if _, ok := hotSet[owner]; !ok {
							continue
						}
					}
					appendFinding(report, cfg.Waivers, Finding{
						RuleID:     RuleFP64Banned,
						Severity:   SeverityError,
						Kernel:     owner,
						SourceFile: ps.SourceFile,
						LineNum:    lineNum,
						Snippet:    strings.TrimSpace(line),
						Message:    fmt.Sprintf("FP64 type %q is unsupported on Apple AGX GPUs; use float or half", m),
					})
				}
			}
		}

		for _, u := range ps.Units {
			if len(hotSet) > 0 {
				if _, ok := hotSet[u.Name]; !ok {
					continue
				}
			}

			var uFindings []Finding
			add := func(f Finding) {
				uFindings = append(uFindings, f)
			}

			estRegs, mat4x4Count := estimateUnitFP32Regs(u.Body, ps.Constants)
			if estRegs > maxRegs || mat4x4Count >= 2 {
				add(Finding{
					RuleID:     RuleHighGPRPressure,
					Severity:   SeverityWarning,
					Kernel:     u.Name,
					SourceFile: u.SourceFile,
					LineNum:    u.StartLine,
					Message:    fmt.Sprintf("estimated %d live FP32 registers (budget %d; float4x4=%d) risks AGX occupancy cliff/spills; pack intermediates as half/half4 or use mixed-width FMA", estRegs, maxRegs, mat4x4Count),
				})
			}

			if u.IsKernel {
				for _, pf := range checkMissingConstantHoist(u) {
					add(pf)
				}
				if u.MaxThreadsPerTG > 0 && u.MaxThreadsPerTG%AGXSIMDWidth != 0 {
					add(Finding{
						RuleID:     RuleSIMDAlignment,
						Severity:   SeverityError,
						Kernel:     u.Name,
						SourceFile: u.SourceFile,
						LineNum:    u.StartLine,
						Snippet:    fmt.Sprintf("max_total_threads_per_threadgroup(%d)", u.MaxThreadsPerTG),
						Message:    fmt.Sprintf("threadgroup size %d is not a multiple of AGX SIMD width %d", u.MaxThreadsPerTG, AGXSIMDWidth),
					})
				}
				if cfgTG, ok := cfg.ThreadgroupSizes[u.Name]; ok && cfgTG > 0 && cfgTG%AGXSIMDWidth != 0 {
					add(Finding{
						RuleID:     RuleSIMDAlignment,
						Severity:   SeverityError,
						Kernel:     u.Name,
						SourceFile: u.SourceFile,
						LineNum:    u.StartLine,
						Snippet:    fmt.Sprintf("threadgroup_size=%d", cfgTG),
						Message:    fmt.Sprintf("configured threadgroup size %d is not a multiple of AGX SIMD width %d", cfgTG, AGXSIMDWidth),
					})
				}
			}

			for _, lf := range checkScalarInnerDequant(u) {
				add(lf)
			}

			tgBytes, tgLine := measureStaticTGMem(u.Body, u.BodyStartLine, ps.Constants)
			if tgBytes > maxTGBytes {
				add(Finding{
					RuleID:     RuleTGMemLimit,
					Severity:   SeverityError,
					Kernel:     u.Name,
					SourceFile: u.SourceFile,
					LineNum:    tgLine,
					Message:    fmt.Sprintf("static threadgroup memory %d bytes exceeds AGX limit %d bytes", tgBytes, maxTGBytes),
				})
			}

			activeCount := 0
			for _, f := range uFindings {
				if !appendFinding(report, cfg.Waivers, f) {
					activeCount++
				}
			}
			for _, f := range report.Findings {
				if f.Kernel == u.Name && f.SourceFile == u.SourceFile && f.RuleID == RuleFP64Banned && !f.Waived {
					activeCount++
				}
			}

			report.Kernels = append(report.Kernels, KernelSummary{
				Name:          u.Name,
				SourceFile:    u.SourceFile,
				IsKernel:      u.IsKernel,
				StartLine:     u.StartLine,
				EndLine:       u.EndLine,
				EstFP32Regs:   estRegs,
				StaticTGBytes: tgBytes,
				FindingCount:  activeCount,
			})
		}
	}

	sort.Slice(report.Findings, func(i, j int) bool {
		a, b := report.Findings[i], report.Findings[j]
		if a.SourceFile != b.SourceFile {
			return a.SourceFile < b.SourceFile
		}
		if a.Kernel != b.Kernel {
			return a.Kernel < b.Kernel
		}
		if a.LineNum != b.LineNum {
			return a.LineNum < b.LineNum
		}
		return a.RuleID < b.RuleID
	})

	report.Passed = report.ErrorCount == 0 && (!cfg.FailOnWarning || report.WarningCount == 0)
	return report
}

func appendFinding(report *AuditReport, waivers []Waiver, f Finding) bool {
	if reason, waived := matchWaiver(waivers, f.Kernel, f.RuleID); waived {
		f.Waived = true
		f.WaiverReason = reason
		report.WaivedCount++
		report.Findings = append(report.Findings, f)
		return true
	}
	switch f.Severity {
	case SeverityError:
		report.ErrorCount++
	case SeverityWarning:
		report.WarningCount++
	}
	report.Findings = append(report.Findings, f)
	return false
}

func findEnclosingUnit(units []ParsedUnit, lineNum int) string {
	for _, u := range units {
		if lineNum >= u.StartLine && lineNum <= u.EndLine {
			return u.Name
		}
	}
	return "<module>"
}

func estimateUnitFP32Regs(body string, consts map[string]int) (int, int) {
	halfWords := 0
	fullWords := 0
	mat4x4Count := 0
	lines := strings.Split(body, "\n")
	for _, raw := range lines {
		line := strings.TrimSpace(raw)
		if line == "" || reConstexprPrefix.MatchString(line) {
			continue
		}
		if strings.HasPrefix(line, "threadgroup ") || strings.HasPrefix(line, "device ") || strings.HasPrefix(line, "constant ") {
			continue
		}
		m := reLocalDecl.FindStringSubmatch(line)
		if m == nil {
			continue
		}
		typeName := m[1]
		rest := m[2]
		if strings.HasPrefix(strings.TrimSpace(rest), "*") {
			continue
		}
		decls := splitTopLevelCommas(rest)
		for _, d := range decls {
			d = strings.TrimSpace(d)
			if d == "" || strings.HasPrefix(d, "*") {
				continue
			}
			lhs := d
			if eq := strings.IndexByte(d, '='); eq >= 0 {
				lhs = strings.TrimSpace(d[:eq])
			}
			if strings.Contains(lhs, "*") {
				continue
			}
			count := 1
			for _, dm := range reArrayDimSuffix.FindAllStringSubmatch(lhs, -1) {
				if v, ok := evalIntExpr(dm[1], consts); ok && v > 0 {
					count *= v
				}
			}
			if typeName == "float4x4" {
				mat4x4Count += count
			}
			fw, hw := mslTypeRegUnits(typeName)
			fullWords += fw * count
			halfWords += hw * count
		}
	}
	return fullWords + (halfWords+1)/2, mat4x4Count
}

func mslTypeRegUnits(typeName string) (full32 int, half16 int) {
	switch typeName {
	case "float4x4":
		return 16, 0
	case "float4x3", "float3x4":
		return 12, 0
	case "float3x3":
		return 9, 0
	case "float4x2", "float2x4":
		return 8, 0
	case "float3x2", "float2x3":
		return 6, 0
	case "float2x2":
		return 4, 0
	case "half4x4":
		return 0, 16
	case "half3x3":
		return 0, 9
	case "half2x2":
		return 0, 4
	case "float4", "int4", "uint4":
		return 4, 0
	case "float3", "int3", "uint3":
		return 3, 0
	case "float2", "int2", "uint2", "long", "ulong":
		return 2, 0
	case "float", "int", "uint":
		return 1, 0
	case "half4", "short4", "ushort4":
		return 0, 4
	case "half3", "short3", "ushort3":
		return 0, 3
	case "half2", "short2", "ushort2":
		return 0, 2
	case "half", "bfloat", "short", "ushort":
		return 0, 1
	default:
		return 0, 0
	}
}

func checkMissingConstantHoist(u ParsedUnit) []Finding {
	var out []Finding
	params := splitTopLevelCommas(u.ParamsRaw)
	offset := 0
	for _, rawParam := range params {
		idx := strings.Index(u.ParamsRaw[offset:], rawParam)
		lineOffset := 0
		if idx >= 0 {
			lineOffset = strings.Count(u.ParamsRaw[:offset+idx], "\n")
			offset += idx + len(rawParam)
		}
		p := strings.TrimSpace(rawParam)
		if p == "" || !reBufferAttr.MatchString(p) || reConstantQual.MatchString(p) {
			continue
		}
		isRef := strings.Contains(p, "&")
		hasAddrSpace := reDeviceOrTGQual.MatchString(p)
		isParamStruct := reParamStructPtr.MatchString(p)
		if isRef || !hasAddrSpace || isParamStruct {
			out = append(out, Finding{
				RuleID:     RuleMissingConstantHoist,
				Severity:   SeverityWarning,
				Kernel:     u.Name,
				SourceFile: u.SourceFile,
				LineNum:    u.ParamsStartLine + lineOffset,
				Snippet:    p,
				Message:    fmt.Sprintf("buffer parameter %q lacks constant address-space qualifier for AGX uniform register hoisting", p),
			})
		}
	}
	return out
}

func checkScalarInnerDequant(u ParsedUnit) []Finding {
	var out []Finding
	body := u.Body
	pos := 0
	for pos < len(body) {
		loc := reForLoop.FindStringIndex(body[pos:])
		if loc == nil {
			break
		}
		openParen := pos + loc[1] - 1
		closeParen := findMatchingDelimiter(body, openParen, '(', ')')
		if closeParen < 0 {
			pos = openParen + 1
			continue
		}
		header := body[openParen+1 : closeParen]
		if !reInnerLoopBound.MatchString(header) {
			pos = closeParen + 1
			continue
		}
		braceOpen := -1
		for j := closeParen + 1; j < len(body); j++ {
			ch := body[j]
			if ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' {
				continue
			}
			if ch == '{' {
				braceOpen = j
			}
			break
		}
		if braceOpen < 0 {
			pos = closeParen + 1
			continue
		}
		braceClose := findMatchingDelimiter(body, braceOpen, '{', '}')
		if braceClose < 0 {
			pos = braceOpen + 1
			continue
		}
		loopBody := body[braceOpen+1 : braceClose]
		if reScalarDequantOp.MatchString(loopBody) && !reVectorLoadToken.MatchString(loopBody) {
			lineNum := u.BodyStartLine + strings.Count(body[:pos+loc[0]], "\n")
			out = append(out, Finding{
				RuleID:     RuleScalarInnerDequant,
				Severity:   SeverityWarning,
				Kernel:     u.Name,
				SourceFile: u.SourceFile,
				LineNum:    lineNum,
				Snippet:    "for (" + strings.TrimSpace(header) + ")",
				Message:    "byte-by-byte scalar inner dequant loop detected; prefer 128-bit uint4/half4/packed_uchar4 loads",
			})
		}
		pos = braceClose + 1
	}
	return out
}

func measureStaticTGMem(body string, bodyStartLine int, consts map[string]int) (int, int) {
	total := 0
	firstLine := bodyStartLine
	for _, loc := range reTGArrayDecl.FindAllStringSubmatchIndex(body, -1) {
		typeName := body[loc[2]:loc[3]]
		dim1Expr := body[loc[4]:loc[5]]
		elemSize, ok := mslTypeSizeBytes(typeName)
		if !ok {
			continue
		}
		dim1, ok := evalIntExpr(dim1Expr, consts)
		if !ok || dim1 <= 0 {
			continue
		}
		elems := dim1
		if loc[6] >= 0 && loc[7] >= 0 {
			dim2Expr := body[loc[6]:loc[7]]
			if dim2, ok2 := evalIntExpr(dim2Expr, consts); ok2 && dim2 > 0 {
				elems *= dim2
			}
		}
		if total == 0 {
			firstLine = bodyStartLine + strings.Count(body[:loc[0]], "\n")
		}
		total += elems * elemSize
	}
	return total, firstLine
}

func splitTopLevelCommas(s string) []string {
	var parts []string
	depthParen := 0
	depthAngle := 0
	depthBracket := 0
	start := 0
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '(':
			depthParen++
		case ')':
			if depthParen > 0 {
				depthParen--
			}
		case '<':
			depthAngle++
		case '>':
			if depthAngle > 0 {
				depthAngle--
			}
		case '[':
			depthBracket++
		case ']':
			if depthBracket > 0 {
				depthBracket--
			}
		case ',':
			if depthParen == 0 && depthAngle == 0 && depthBracket == 0 {
				parts = append(parts, s[start:i])
				start = i + 1
			}
		}
	}
	parts = append(parts, s[start:])
	return parts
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
