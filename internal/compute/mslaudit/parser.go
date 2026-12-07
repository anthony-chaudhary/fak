package mslaudit

import (
	"regexp"
	"strconv"
	"strings"
)

type mslBlock struct {
	source    string
	startLine int
}

type ParsedUnit struct {
	Name            string
	IsKernel        bool
	SourceFile      string
	StartLine       int
	EndLine         int
	ParamsRaw       string
	ParamsStartLine int
	Body            string
	BodyStartLine   int
	MaxThreadsPerTG int
}

type TGSizeConst struct {
	Name    string
	Value   int
	LineNum int
}

type ParsedSource struct {
	SourceFile   string
	Blocks       []mslBlock
	Units        []ParsedUnit
	Constants    map[string]int
	TGSizeConsts []TGSizeConst
}

var (
	reDefineInt      = regexp.MustCompile(`^\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)\s+([^\n\\]+)$`)
	reConstexprInt   = regexp.MustCompile(`\bconstexpr\s+(?:unsigned\s+)?(?:int|uint|short|ushort|long|ulong|size_t)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^;]+);`)
	reMaxThreadsAttr = regexp.MustCompile(`\[\[\s*max_total_threads_per_threadgroup\s*\(\s*([^)]+)\s*\)\s*\]\]`)
	reTGSizeName     = regexp.MustCompile(`(?i)(?:^|_)(?:THREADS|TG_SIZE|THREADS_PER_TG|THREADS_PER_THREADGROUP|BLOCK_THREADS|WORKGROUP_SIZE)$`)
	reKernelSig      = regexp.MustCompile(`(?s)\bkernel\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(`)
	reInlineSig      = regexp.MustCompile(`(?s)\binline\s+[A-Za-z_][A-Za-z0-9_:<>,\s\*&]*?\b([A-Za-z_][A-Za-z0-9_]*)\s*\(`)
)

func ParseMSL(source, filename string) ParsedSource {
	blocks := extractMSLSources(source, filename)
	ps := ParsedSource{
		SourceFile: filename,
		Blocks:     blocks,
		Constants:  make(map[string]int),
	}
	for _, blk := range blocks {
		stripped := stripCommentsAndStrings(blk.source)
		collectIntConstants(stripped, blk.startLine, ps.Constants, &ps.TGSizeConsts)
		units := extractUnits(stripped, filename, blk.startLine, ps.Constants)
		ps.Units = append(ps.Units, units...)
	}
	return ps
}

func extractMSLSources(source, filename string) []mslBlock {
	lower := strings.ToLower(filename)
	isObjC := strings.HasSuffix(lower, ".m") || strings.HasSuffix(lower, ".mm")
	if !isObjC && !strings.Contains(source, `R"MSL(`) {
		return []mslBlock{{source: source, startLine: 1}}
	}
	var blocks []mslBlock
	search := source
	baseOffset := 0
	for {
		idx := strings.Index(search, `R"MSL(`)
		if idx < 0 {
			break
		}
		contentStart := idx + len(`R"MSL(`)
		endRel := strings.Index(search[contentStart:], `)MSL"`)
		if endRel < 0 {
			break
		}
		absStart := baseOffset + contentStart
		startLine := 1 + strings.Count(source[:absStart], "\n")
		blocks = append(blocks, mslBlock{
			source:    search[contentStart : contentStart+endRel],
			startLine: startLine,
		})
		advance := contentStart + endRel + len(`)MSL"`)
		baseOffset += advance
		search = search[advance:]
	}
	if len(blocks) == 0 && !isObjC {
		return []mslBlock{{source: source, startLine: 1}}
	}
	return blocks
}

func stripCommentsAndStrings(src string) string {
	out := make([]byte, len(src))
	i := 0
	n := len(src)
	for i < n {
		c := src[i]
		if c == '/' && i+1 < n && src[i+1] == '/' {
			out[i] = ' '
			out[i+1] = ' '
			i += 2
			for i < n && src[i] != '\n' {
				out[i] = ' '
				i++
			}
			continue
		}
		if c == '/' && i+1 < n && src[i+1] == '*' {
			out[i] = ' '
			out[i+1] = ' '
			i += 2
			for i < n {
				if src[i] == '*' && i+1 < n && src[i+1] == '/' {
					out[i] = ' '
					out[i+1] = ' '
					i += 2
					break
				}
				if src[i] == '\n' {
					out[i] = '\n'
				} else {
					out[i] = ' '
				}
				i++
			}
			continue
		}
		if c == '"' {
			out[i] = ' '
			i++
			for i < n {
				if src[i] == '\\' && i+1 < n {
					out[i] = ' '
					if src[i+1] == '\n' {
						out[i+1] = '\n'
					} else {
						out[i+1] = ' '
					}
					i += 2
					continue
				}
				if src[i] == '"' {
					out[i] = ' '
					i++
					break
				}
				if src[i] == '\n' {
					out[i] = '\n'
				} else {
					out[i] = ' '
				}
				i++
			}
			continue
		}
		out[i] = c
		i++
	}
	return string(out)
}

func collectIntConstants(stripped string, baseLine int, consts map[string]int, tgConsts *[]TGSizeConst) {
	lines := strings.Split(stripped, "\n")
	for idx, line := range lines {
		lineNum := baseLine + idx
		if m := reDefineInt.FindStringSubmatch(line); m != nil {
			name := m[1]
			expr := strings.TrimSpace(m[2])
			if val, ok := evalIntExpr(expr, consts); ok {
				consts[name] = val
				if reTGSizeName.MatchString(name) {
					*tgConsts = append(*tgConsts, TGSizeConst{Name: name, Value: val, LineNum: lineNum})
				}
			}
			continue
		}
		for _, m := range reConstexprInt.FindAllStringSubmatch(line, -1) {
			name := m[1]
			expr := strings.TrimSpace(m[2])
			if val, ok := evalIntExpr(expr, consts); ok {
				consts[name] = val
				if reTGSizeName.MatchString(name) {
					*tgConsts = append(*tgConsts, TGSizeConst{Name: name, Value: val, LineNum: lineNum})
				}
			}
		}
	}
}

func maskPreprocessorLines(stripped string) string {
	lines := strings.Split(stripped, "\n")
	inMacro := false
	for i, line := range lines {
		trimmed := strings.TrimSpace(line)
		if inMacro {
			cont := strings.HasSuffix(trimmed, `\`)
			lines[i] = strings.Repeat(" ", len(line))
			inMacro = cont
			continue
		}
		if strings.HasPrefix(trimmed, "#") {
			cont := strings.HasSuffix(trimmed, `\`)
			lines[i] = strings.Repeat(" ", len(line))
			inMacro = cont
		}
	}
	return strings.Join(lines, "\n")
}

func extractUnits(stripped, filename string, baseLine int, consts map[string]int) []ParsedUnit {
	clean := maskPreprocessorLines(stripped)
	var units []ParsedUnit
	n := len(clean)
	pos := 0
	for pos < n {
		kLoc := reKernelSig.FindStringSubmatchIndex(clean[pos:])
		iLoc := reInlineSig.FindStringSubmatchIndex(clean[pos:])
		var loc []int
		isKernel := false
		if kLoc != nil && (iLoc == nil || kLoc[0] <= iLoc[0]) {
			loc = kLoc
			isKernel = true
		} else if iLoc != nil {
			loc = iLoc
			isKernel = false
		} else {
			break
		}

		sigStart := pos + loc[0]
		name := clean[pos+loc[2] : pos+loc[3]]
		openParen := pos + loc[1] - 1
		closeParen := findMatchingDelimiter(clean, openParen, '(', ')')
		if closeParen < 0 {
			pos = openParen + 1
			continue
		}

		afterParen := closeParen + 1
		bodyOpen := -1
		for j := afterParen; j < n; j++ {
			ch := clean[j]
			if ch == '{' {
				bodyOpen = j
				break
			}
			if ch == ';' {
				break
			}
		}
		if bodyOpen < 0 {
			pos = closeParen + 1
			continue
		}

		bodyClose := findMatchingDelimiter(clean, bodyOpen, '{', '}')
		if bodyClose < 0 {
			pos = bodyOpen + 1
			continue
		}

		maxThreads := 0
		if isKernel {
			attrStart := sigStart - 120
			if attrStart < pos {
				attrStart = pos
			}
			attrWindow := clean[attrStart:bodyOpen]
			if am := reMaxThreadsAttr.FindStringSubmatch(attrWindow); am != nil {
				if v, ok := evalIntExpr(am[1], consts); ok {
					maxThreads = v
				}
			}
		}

		startLine := baseLine + strings.Count(clean[:sigStart], "\n")
		paramsStartLine := baseLine + strings.Count(clean[:openParen+1], "\n")
		bodyStartLine := baseLine + strings.Count(clean[:bodyOpen], "\n")
		endLine := baseLine + strings.Count(clean[:bodyClose], "\n")

		units = append(units, ParsedUnit{
			Name:            name,
			IsKernel:        isKernel,
			SourceFile:      filename,
			StartLine:       startLine,
			EndLine:         endLine,
			ParamsRaw:       clean[openParen+1 : closeParen],
			ParamsStartLine: paramsStartLine,
			Body:            clean[bodyOpen+1 : bodyClose],
			BodyStartLine:   bodyStartLine,
			MaxThreadsPerTG: maxThreads,
		})

		pos = bodyClose + 1
	}
	return units
}

func findMatchingDelimiter(s string, openIdx int, openCh, closeCh byte) int {
	depth := 0
	for i := openIdx; i < len(s); i++ {
		if s[i] == openCh {
			depth++
		} else if s[i] == closeCh {
			depth--
			if depth == 0 {
				return i
			}
		}
	}
	return -1
}

type intExprParser struct {
	tokens []string
	pos    int
	consts map[string]int
}

func evalIntExpr(expr string, consts map[string]int) (int, bool) {
	tokens := tokenizeIntExpr(expr)
	if len(tokens) == 0 {
		return 0, false
	}
	p := &intExprParser{tokens: tokens, consts: consts}
	val, ok := p.parseAddSub()
	if !ok || p.pos != len(p.tokens) {
		return 0, false
	}
	return val, true
}

func tokenizeIntExpr(expr string) []string {
	var tokens []string
	i := 0
	n := len(expr)
	for i < n {
		c := expr[i]
		if c == ' ' || c == '\t' || c == '\r' || c == '\n' {
			i++
			continue
		}
		if c == '+' || c == '-' || c == '*' || c == '/' || c == '(' || c == ')' {
			tokens = append(tokens, string(c))
			i++
			continue
		}
		if (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' {
			start := i
			for i < n {
				ch := expr[i]
				if (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || ch == '_' {
					i++
				} else {
					break
				}
			}
			tokens = append(tokens, expr[start:i])
			continue
		}
		return nil
	}
	return tokens
}

func (p *intExprParser) parseAddSub() (int, bool) {
	lhs, ok := p.parseMulDiv()
	if !ok {
		return 0, false
	}
	for p.pos < len(p.tokens) && (p.tokens[p.pos] == "+" || p.tokens[p.pos] == "-") {
		op := p.tokens[p.pos]
		p.pos++
		rhs, ok := p.parseMulDiv()
		if !ok {
			return 0, false
		}
		if op == "+" {
			lhs += rhs
		} else {
			lhs -= rhs
		}
	}
	return lhs, true
}

func (p *intExprParser) parseMulDiv() (int, bool) {
	lhs, ok := p.parseUnary()
	if !ok {
		return 0, false
	}
	for p.pos < len(p.tokens) && (p.tokens[p.pos] == "*" || p.tokens[p.pos] == "/") {
		op := p.tokens[p.pos]
		p.pos++
		rhs, ok := p.parseUnary()
		if !ok {
			return 0, false
		}
		if op == "*" {
			lhs *= rhs
		} else {
			if rhs == 0 {
				return 0, false
			}
			lhs /= rhs
		}
	}
	return lhs, true
}

func (p *intExprParser) parseUnary() (int, bool) {
	if p.pos >= len(p.tokens) {
		return 0, false
	}
	if p.tokens[p.pos] == "-" {
		p.pos++
		v, ok := p.parseUnary()
		return -v, ok
	}
	if p.tokens[p.pos] == "+" {
		p.pos++
		return p.parseUnary()
	}
	return p.parsePrimary()
}

func (p *intExprParser) parsePrimary() (int, bool) {
	if p.pos >= len(p.tokens) {
		return 0, false
	}
	tok := p.tokens[p.pos]
	if tok == "(" {
		p.pos++
		v, ok := p.parseAddSub()
		if !ok || p.pos >= len(p.tokens) || p.tokens[p.pos] != ")" {
			return 0, false
		}
		p.pos++
		return v, true
	}
	if tok == "sizeof" && p.pos+3 < len(p.tokens) && p.tokens[p.pos+1] == "(" && p.tokens[p.pos+3] == ")" {
		typeName := p.tokens[p.pos+2]
		sz, ok := mslTypeSizeBytes(typeName)
		if !ok {
			return 0, false
		}
		p.pos += 4
		return sz, true
	}
	p.pos++
	trimmed := strings.TrimRight(tok, "uUlL")
	if v, err := strconv.ParseInt(trimmed, 0, 64); err == nil {
		return int(v), true
	}
	if v, ok := p.consts[tok]; ok {
		return v, true
	}
	return 0, false
}

func mslTypeSizeBytes(t string) (int, bool) {
	switch t {
	case "char", "uchar", "int8_t", "uint8_t", "bool":
		return 1, true
	case "short", "ushort", "int16_t", "uint16_t", "half", "bfloat":
		return 2, true
	case "int", "uint", "int32_t", "uint32_t", "float", "half2", "short2", "ushort2", "char4", "uchar4":
		return 4, true
	case "long", "ulong", "int64_t", "uint64_t", "size_t", "float2", "int2", "uint2", "half4", "short4", "ushort4":
		return 8, true
	case "float3", "int3", "uint3":
		return 12, true
	case "float4", "int4", "uint4", "half2x2":
		return 16, true
	case "half4x4":
		return 32, true
	case "float4x4":
		return 64, true
	default:
		return 0, false
	}
}
