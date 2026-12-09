package mddoc

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

func stripInlineCode(line string) string {
	var b strings.Builder
	b.Grow(len(line))
	i := 0
	for i < len(line) {
		if line[i] != '`' {
			b.WriteByte(line[i])
			i++
			continue
		}
		ticks := 0
		for i+ticks < len(line) && line[i+ticks] == '`' {
			ticks++
		}
		end := -1
		for j := i + ticks; j <= len(line)-ticks; j++ {
			match := true
			for k := 0; k < ticks; k++ {
				if line[j+k] != '`' {
					match = false
					break
				}
			}
			if match && (j+ticks == len(line) || line[j+ticks] != '`') {
				end = j + ticks
				break
			}
		}
		if end == -1 {
			b.WriteString(line[i : i+ticks])
			i += ticks
		} else {
			i = end
		}
	}
	return b.String()
}

func extractLinkTargets(line string) []string {
	clean := stripInlineCode(line)
	var targets []string
	i := 0
	for i < len(clean) {
		if clean[i] != '[' {
			i++
			continue
		}
		closeBracket := strings.IndexByte(clean[i+1:], ']')
		if closeBracket < 0 {
			break
		}
		afterBracket := i + 1 + closeBracket + 1
		if afterBracket >= len(clean) || clean[afterBracket] != '(' {
			i = afterBracket
			continue
		}
		depth := 1
		j := afterBracket + 1
		for j < len(clean) && depth > 0 {
			switch clean[j] {
			case '(':
				depth++
			case ')':
				depth--
			}
			j++
		}
		if depth == 0 {
			raw := strings.TrimSpace(clean[afterBracket+1 : j-1])
			targets = append(targets, raw)
			i = j
		} else {
			i = afterBracket + 1
		}
	}
	return targets
}

func isLocalLinkTarget(raw string) (string, bool) {
	if raw == "" {
		return "", false
	}
	if strings.HasPrefix(raw, "<") && strings.HasSuffix(raw, ">") {
		return "", false
	}
	target := raw
	if idx := strings.IndexAny(target, " \t"); idx >= 0 {
		target = target[:idx]
	}
	if target == "" || strings.HasPrefix(target, "#") {
		return "", false
	}
	lower := strings.ToLower(target)
	if strings.HasPrefix(lower, "http://") || strings.HasPrefix(lower, "https://") || strings.HasPrefix(lower, "mailto:") {
		return "", false
	}
	if idx := strings.IndexAny(target, "#?"); idx >= 0 {
		target = target[:idx]
	}
	if target == "" {
		return "", false
	}
	return target, true
}

func localLinkExists(root, rel, target string) bool {
	docDir := filepath.Dir(filepath.Join(root, rel))
	relPath := filepath.FromSlash(target)
	if _, err := os.Stat(filepath.Join(docDir, relPath)); err == nil {
		return true
	}
	rootPath := filepath.FromSlash(strings.TrimPrefix(target, "/"))
	if _, err := os.Stat(filepath.Join(root, rootPath)); err == nil {
		return true
	}
	return false
}

func isTableSeparatorRow(trimmed string) bool {
	if !strings.HasPrefix(trimmed, "|") {
		return false
	}
	hasDash := false
	for i := 0; i < len(trimmed); i++ {
		switch trimmed[i] {
		case '|', ':', ' ', '\t':
		case '-':
			hasDash = true
		default:
			return false
		}
	}
	return hasDash
}

func hasBracketedStatusTag(line string) bool {
	i := 0
	for i < len(line) {
		if line[i] != '[' {
			i++
			continue
		}
		end := strings.IndexByte(line[i+1:], ']')
		if end < 0 {
			break
		}
		tag := line[i+1 : i+1+end]
		after := i + 1 + end + 1
		if after < len(line) && line[after] == '(' {
			i = after
			continue
		}
		if len(tag) >= 2 && isStatusTagBody(tag) {
			return true
		}
		i = after
	}
	return false
}

func isStatusTagBody(tag string) bool {
	hasUpper := false
	for i := 0; i < len(tag); i++ {
		c := tag[i]
		switch {
		case c >= 'A' && c <= 'Z':
			hasUpper = true
		case (c >= '0' && c <= '9') || c == '-' || c == '_':
		default:
			return false
		}
	}
	return hasUpper
}

func LintMarkdown(rel string, src []byte, root string) []string {
	lines := splitLines(src)
	if len(lines) == 0 {
		return nil
	}

	var issues []string
	startIdx := frontmatterEnd(lines)
	isClaims := filepath.Base(rel) == "CLAIMS.md"

	inFence := false
	var fenceChar byte
	fenceLen := 0
	fenceStartLine := 0
	fenceMarker := ""
	inTable := false

	for i := startIdx; i < len(lines); i++ {
		lineNum := i + 1
		text := lines[i].text
		if inFence {
			if isFenceClose(text, fenceChar, fenceLen) {
				inFence = false
			}
			continue
		}
		if ch, n, ok := parseFenceOpen(text); ok {
			inFence = true
			fenceChar = ch
			fenceLen = n
			fenceStartLine = lineNum
			fenceMarker = strings.Repeat(string(ch), n)
			inTable = false
			continue
		}

		if root != "" {
			for _, raw := range extractLinkTargets(text) {
				target, ok := isLocalLinkTarget(raw)
				if !ok {
					continue
				}
				if !localLinkExists(root, rel, target) {
					issues = append(issues, fmt.Sprintf("%s:%d: broken relative link %q", rel, lineNum, raw))
				}
			}
		}

		if isClaims {
			trimmed := strings.TrimSpace(text)
			if isTableSeparatorRow(trimmed) {
				inTable = true
			} else if inTable {
				if strings.HasPrefix(trimmed, "|") {
					if !hasBracketedStatusTag(trimmed) {
						issues = append(issues, fmt.Sprintf("%s:%d: CLAIMS.md table row missing bracketed status tag", rel, lineNum))
					}
				} else {
					inTable = false
				}
			}
		}
	}

	if inFence {
		issues = append(issues, fmt.Sprintf("%s:%d: unclosed fenced code block (%s)", rel, fenceStartLine, fenceMarker))
	}

	sections := ParseOutline(src)
	seenPaths := make(map[string]int, len(sections))
	for _, s := range sections {
		if firstLine, dup := seenPaths[s.Path]; dup {
			issues = append(issues, fmt.Sprintf("%s:%d: duplicate heading path %q (first at line %d)", rel, s.StartLine, s.Path, firstLine))
		} else {
			seenPaths[s.Path] = s.StartLine
		}
	}

	return issues
}
