package ctxmmu

import (
	"fmt"
	"regexp"
	"strings"
)

const maxCompressedErrors = 20

var (
	reGoCompiler   = regexp.MustCompile(`^(.+?\.go):(\d+):(?:\d+:)?\s*(.+)$`)
	reGoTestRun    = regexp.MustCompile(`^===\s+RUN\s+(\S+)`)
	reGoTestFail   = regexp.MustCompile(`^---\s+FAIL:\s+(\S+)\s+\([^)]+\)`)
	reGoTestPass   = regexp.MustCompile(`^---\s+(?:PASS|SKIP):\s+(\S+)\s+\([^)]+\)`)
	reGoTestLine   = regexp.MustCompile(`^\s+([^:\s]+_test\.go):(\d+):\s*(.+)$`)
	reGoPanic      = regexp.MustCompile(`^panic:\s*(.+)$`)
	reGoStackFrame = regexp.MustCompile(`^\s*(.+?\.go):(\d+)(?:\s+\+0x[0-9a-fA-F]+)?$`)
	reCUDANVCC     = regexp.MustCompile(`^(.+?\.(?:cu|cuh|cpp|cc|h|hpp))\((\d+)\):\s*(?:fatal\s+)?error(?:\s*#\d+)?:\s*(.+)$`)
	reClangOrMetal = regexp.MustCompile(`^(.+?\.(?:metal|cu|cuh|cpp|cc|h|hpp|mm|m)):(\d+):(?:\d+:)?\s*(?:fatal\s+)?error:\s*(.+)$`)
	rePTXASError   = regexp.MustCompile(`^ptxas\s+(?:fatal\s+)?error\s*:\s*(.+)$`)
	reToolError    = regexp.MustCompile(`^(metal|ld|nvlink):\s*(?:fatal\s+)?error:\s*(.+)$`)
	reQuotedSingle = regexp.MustCompile(`'([^']+)'`)
	reQuotedDouble = regexp.MustCompile(`"([^"]+)"`)
	reQuotedBack   = regexp.MustCompile("`([^`]+)`")
	reGoUndefined  = regexp.MustCompile(`undefined:\s*([^\s(,;]+)`)
	reGoRedeclared = regexp.MustCompile(`([^\s:]+)\s+redeclared\b`)
	reGoUnused     = regexp.MustCompile(`([^\s:]+)\s+declared and not used\b`)
	reGoCannotUse  = regexp.MustCompile(`cannot use\s+([^\s(]+)`)
	rePTXASEntry   = regexp.MustCompile(`Entry function\s+'([^']+)'`)
)

// CompressBuildErrors parses Go, CUDA, and Metal compiler and test output into
// deduplicated structured lines of the form "file:line | symbol | err_class",
// capped deterministically at 20 lines.
func CompressBuildErrors(raw string) string {
	if strings.TrimSpace(raw) == "" {
		return ""
	}

	lines := strings.Split(strings.ReplaceAll(raw, "\r\n", "\n"), "\n")
	seen := make(map[string]bool)
	var out []string

	emit := func(file string, lineNum string, symbol string, errClass string) {
		if len(out) >= maxCompressedErrors {
			return
		}
		file = normalizeErrorPath(file)
		if symbol == "" {
			symbol = "-"
		}
		entry := fmt.Sprintf("%s:%s | %s | %s", file, lineNum, symbol, errClass)
		if seen[entry] {
			return
		}
		seen[entry] = true
		out = append(out, entry)
	}

	type testLoc struct {
		file string
		line string
	}
	runningTest := ""
	var pendingTestLocs []testLoc
	currentTest := ""
	currentTestEmitted := false
	pendingPanic := ""

	flushPendingTest := func() {
		if currentTest != "" && !currentTestEmitted {
			emit("<test>", "0", currentTest, "test_fail")
		}
		currentTest = ""
		currentTestEmitted = false
	}

	for _, line := range lines {
		if len(out) >= maxCompressedErrors {
			break
		}
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			continue
		}

		if m := reGoTestRun.FindStringSubmatch(trimmed); m != nil {
			flushPendingTest()
			runningTest = m[1]
			pendingTestLocs = nil
			continue
		}

		if m := reGoTestPass.FindStringSubmatch(trimmed); m != nil {
			if runningTest == m[1] {
				runningTest = ""
				pendingTestLocs = nil
			}
			continue
		}

		if m := reGoTestFail.FindStringSubmatch(trimmed); m != nil {
			flushPendingTest()
			currentTest = m[1]
			currentTestEmitted = false
			if runningTest == m[1] && len(pendingTestLocs) > 0 {
				for _, loc := range pendingTestLocs {
					emit(loc.file, loc.line, currentTest, "test_fail")
				}
				currentTestEmitted = true
			}
			runningTest = ""
			pendingTestLocs = nil
			continue
		}

		if m := reGoTestLine.FindStringSubmatch(line); m != nil {
			if currentTest != "" {
				emit(m[1], m[2], currentTest, "test_fail")
				currentTestEmitted = true
			} else {
				pendingTestLocs = append(pendingTestLocs, testLoc{file: m[1], line: m[2]})
			}
			continue
		}

		if m := reGoPanic.FindStringSubmatch(trimmed); m != nil {
			flushPendingTest()
			pendingPanic = m[1]
			continue
		}

		if pendingPanic != "" {
			if m := reGoStackFrame.FindStringSubmatch(line); m != nil {
				sym := extractSymbol(pendingPanic)
				emit(m[1], m[2], sym, "panic")
				pendingPanic = ""
				continue
			}
		}

		if m := reCUDANVCC.FindStringSubmatch(trimmed); m != nil {
			emit(m[1], m[2], extractSymbol(m[3]), classifyError(m[3]))
			continue
		}

		if m := reClangOrMetal.FindStringSubmatch(trimmed); m != nil {
			emit(m[1], m[2], extractSymbol(m[3]), classifyError(m[3]))
			continue
		}

		if m := reGoCompiler.FindStringSubmatch(trimmed); m != nil {
			msg := m[3]
			// Ignore non-error informational lines if they look like stack frames without error text.
			if strings.HasPrefix(msg, "+0x") {
				continue
			}
			emit(m[1], m[2], extractSymbol(msg), classifyError(msg))
			continue
		}

		if m := rePTXASError.FindStringSubmatch(trimmed); m != nil {
			sym := extractSymbol(m[1])
			if em := rePTXASEntry.FindStringSubmatch(m[1]); em != nil {
				sym = em[1]
			}
			emit("ptxas", "0", sym, classifyError(m[1]))
			continue
		}

		if m := reToolError.FindStringSubmatch(trimmed); m != nil {
			emit(m[1], "0", extractSymbol(m[2]), classifyError(m[2]))
			continue
		}
	}

	if len(out) < maxCompressedErrors {
		flushPendingTest()
	}
	if pendingPanic != "" && len(out) < maxCompressedErrors {
		emit("<runtime>", "0", extractSymbol(pendingPanic), "panic")
	}

	return strings.Join(out, "\n")
}

func normalizeErrorPath(p string) string {
	p = strings.ReplaceAll(strings.TrimSpace(p), "\\", "/")
	p = strings.TrimPrefix(p, "./")
	if p == "" {
		return "<unknown>"
	}
	return p
}

func extractSymbol(msg string) string {
	for _, re := range []*regexp.Regexp{reGoUndefined, reGoRedeclared, reGoUnused, reGoCannotUse} {
		if m := re.FindStringSubmatch(msg); m != nil {
			return m[1]
		}
	}
	for _, re := range []*regexp.Regexp{reQuotedSingle, reQuotedDouble, reQuotedBack} {
		if m := re.FindStringSubmatch(msg); m != nil {
			return m[1]
		}
	}
	return "-"
}

func classifyError(msg string) string {
	lower := strings.ToLower(msg)
	switch {
	case strings.Contains(lower, "undefined:") ||
		strings.Contains(lower, "undeclared identifier") ||
		strings.Contains(lower, "is undefined") ||
		strings.Contains(lower, "use of undeclared") ||
		strings.Contains(lower, "undefined symbol") ||
		strings.Contains(lower, "unresolved external symbol"):
		return "undefined_symbol"
	case strings.Contains(lower, "cannot use") ||
		strings.Contains(lower, "incompatible") ||
		strings.Contains(lower, "no matching function") ||
		strings.Contains(lower, "no matching member function") ||
		strings.Contains(lower, "too many arguments") ||
		strings.Contains(lower, "not enough arguments") ||
		strings.Contains(lower, "too few arguments") ||
		strings.Contains(lower, "cannot convert") ||
		strings.Contains(lower, "invalid operands"):
		return "type_mismatch"
	case strings.Contains(lower, "syntax error") ||
		strings.Contains(lower, "expected ") ||
		strings.Contains(lower, "extraneous ") ||
		strings.Contains(lower, "unterminated"):
		return "syntax_error"
	case strings.Contains(lower, "redeclared") ||
		strings.Contains(lower, "redefinition of") ||
		strings.Contains(lower, "duplicate symbol"):
		return "redeclared"
	case strings.Contains(lower, "declared and not used") ||
		strings.Contains(lower, "imported and not used") ||
		strings.Contains(lower, "unused "):
		return "unused"
	case strings.Contains(lower, "too much shared data") ||
		strings.Contains(lower, "too many registers") ||
		strings.Contains(lower, "out of memory") ||
		strings.Contains(lower, "exceeds"):
		return "resource_limit"
	default:
		return "build_error"
	}
}
