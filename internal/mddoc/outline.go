package mddoc

import (
	"fmt"
	"strconv"
	"strings"
)

type Section struct {
	Index       int
	Level       int
	Title       string
	Slug        string
	Path        string
	StartLine   int
	EndLine     int
	BodyEndLine int
	Bytes       int
	EstTokens   int
}

type SectionSlice struct {
	Section Section
	Content string
}

type lineInfo struct {
	text     string
	rawStart int
	rawEnd   int
}

func splitLines(src []byte) []lineInfo {
	if len(src) == 0 {
		return nil
	}
	var lines []lineInfo
	i := 0
	for i < len(src) {
		nl := -1
		for j := i; j < len(src); j++ {
			if src[j] == '\n' {
				nl = j
				break
			}
		}
		if nl == -1 {
			lines = append(lines, lineInfo{
				text:     string(src[i:]),
				rawStart: i,
				rawEnd:   len(src),
			})
			break
		}
		textEnd := nl
		if textEnd > i && src[textEnd-1] == '\r' {
			textEnd--
		}
		lines = append(lines, lineInfo{
			text:     string(src[i:textEnd]),
			rawStart: i,
			rawEnd:   nl + 1,
		})
		i = nl + 1
	}
	return lines
}

func frontmatterEnd(lines []lineInfo) int {
	if len(lines) == 0 || strings.TrimRight(lines[0].text, " \t") != "---" {
		return 0
	}
	for i := 1; i < len(lines); i++ {
		if strings.TrimRight(lines[i].text, " \t") == "---" {
			return i + 1
		}
	}
	return 0
}

func parseFenceOpen(line string) (byte, int, bool) {
	spaces := 0
	for spaces < len(line) && line[spaces] == ' ' {
		spaces++
	}
	if spaces > 3 || spaces >= len(line) {
		return 0, 0, false
	}
	ch := line[spaces]
	if ch != '`' && ch != '~' {
		return 0, 0, false
	}
	count := 0
	i := spaces
	for i < len(line) && line[i] == ch {
		count++
		i++
	}
	if count < 3 {
		return 0, 0, false
	}
	if ch == '`' && strings.IndexByte(line[i:], '`') >= 0 {
		return 0, 0, false
	}
	return ch, count, true
}

func isFenceClose(line string, ch byte, minLen int) bool {
	spaces := 0
	for spaces < len(line) && line[spaces] == ' ' {
		spaces++
	}
	if spaces > 3 || spaces >= len(line) {
		return false
	}
	count := 0
	i := spaces
	for i < len(line) && line[i] == ch {
		count++
		i++
	}
	if count < minLen {
		return false
	}
	return strings.Trim(line[i:], " \t") == ""
}

func parseATXHeading(line string) (int, string, bool) {
	spaces := 0
	for spaces < len(line) && line[spaces] == ' ' {
		spaces++
	}
	if spaces > 3 || spaces >= len(line) {
		return 0, "", false
	}
	level := 0
	i := spaces
	for i < len(line) && line[i] == '#' {
		level++
		i++
	}
	if level < 1 || level > 6 {
		return 0, "", false
	}
	if i < len(line) && line[i] != ' ' && line[i] != '\t' {
		return 0, "", false
	}
	rest := strings.TrimSpace(line[i:])
	if rest != "" {
		trimmed := strings.TrimRight(rest, "#")
		if trimmed == "" {
			rest = ""
		} else if len(trimmed) < len(rest) && (trimmed[len(trimmed)-1] == ' ' || trimmed[len(trimmed)-1] == '\t') {
			rest = strings.TrimSpace(trimmed)
		}
	}
	return level, rest, true
}

func slugify(title string) string {
	var b strings.Builder
	for _, r := range strings.ToLower(title) {
		switch {
		case (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') || r == '-' || r == '_':
			b.WriteRune(r)
		case r == ' ':
			b.WriteByte('-')
		}
	}
	return b.String()
}

func ParseOutline(src []byte) []Section {
	lines := splitLines(src)
	if len(lines) == 0 {
		return nil
	}
	startIdx := frontmatterEnd(lines)
	type stackEntry struct {
		level int
		title string
	}
	var stack []stackEntry
	var sections []Section

	inFence := false
	var fenceChar byte
	fenceLen := 0

	for i := startIdx; i < len(lines); i++ {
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
			continue
		}
		level, title, ok := parseATXHeading(text)
		if !ok {
			continue
		}
		for len(stack) > 0 && stack[len(stack)-1].level >= level {
			stack = stack[:len(stack)-1]
		}
		stack = append(stack, stackEntry{level: level, title: title})
		parts := make([]string, len(stack))
		for k, entry := range stack {
			parts[k] = entry.title
		}
		sections = append(sections, Section{
			Index:     len(sections) + 1,
			Level:     level,
			Title:     title,
			Slug:      slugify(title),
			Path:      strings.Join(parts, " > "),
			StartLine: i + 1,
		})
	}

	totalLines := len(lines)
	for i := range sections {
		endLine := totalLines
		for j := i + 1; j < len(sections); j++ {
			if sections[j].Level <= sections[i].Level {
				endLine = sections[j].StartLine - 1
				break
			}
		}
		sections[i].EndLine = endLine
		bodyEnd := endLine
		if i+1 < len(sections) && sections[i+1].Level > sections[i].Level {
			bodyEnd = sections[i+1].StartLine - 1
		}
		sections[i].BodyEndLine = bodyEnd
		nbytes := lines[endLine-1].rawEnd - lines[sections[i].StartLine-1].rawStart
		sections[i].Bytes = nbytes
		sections[i].EstTokens = (nbytes + 3) / 4
	}

	return sections
}

func formatBytes(n int) string {
	if n < 1024 {
		return fmt.Sprintf("%dB", n)
	}
	return fmt.Sprintf("%.1fKB", float64(n)/1024.0)
}

func FormatOutline(sections []Section, totalBytes int) string {
	var b strings.Builder
	fmt.Fprintf(&b, "Outline: %d sections, %d total bytes (~%dt)\n", len(sections), totalBytes, (totalBytes+3)/4)
	for _, s := range sections {
		fmt.Fprintf(&b, "[%d] L%d-L%d (%s ~%dt) %s %s\n",
			s.Index, s.StartLine, s.EndLine, formatBytes(s.Bytes), s.EstTokens,
			strings.Repeat("#", s.Level), s.Path)
	}
	return b.String()
}

func ambiguityError(query string, matches []Section) error {
	var b strings.Builder
	fmt.Fprintf(&b, "ambiguous section query %q (%d matches):", query, len(matches))
	for _, m := range matches {
		fmt.Fprintf(&b, "\n  [%d] %s (L%d-L%d)", m.Index, m.Path, m.StartLine, m.EndLine)
	}
	return fmt.Errorf("%s", b.String())
}

func ResolveSection(sections []Section, query string) (Section, error) {
	q := strings.TrimSpace(query)
	if q == "" {
		return Section{}, fmt.Errorf("empty section query")
	}

	idxStr := strings.TrimPrefix(q, "#")
	if idx, err := strconv.Atoi(idxStr); err == nil && idx >= 1 && idx <= len(sections) {
		return sections[idx-1], nil
	}

	var matches []Section
	for _, s := range sections {
		if strings.EqualFold(s.Path, q) {
			matches = append(matches, s)
		}
	}
	if len(matches) == 1 {
		return matches[0], nil
	}
	if len(matches) > 1 {
		return Section{}, ambiguityError(query, matches)
	}

	titleQ := strings.TrimSpace(strings.TrimLeft(q, "#"))
	for _, s := range sections {
		if strings.EqualFold(s.Title, titleQ) {
			matches = append(matches, s)
		}
	}
	if len(matches) == 1 {
		return matches[0], nil
	}
	if len(matches) > 1 {
		return Section{}, ambiguityError(query, matches)
	}

	for _, s := range sections {
		if strings.EqualFold(s.Slug, q) {
			matches = append(matches, s)
		}
	}
	if len(matches) == 1 {
		return matches[0], nil
	}
	if len(matches) > 1 {
		return Section{}, ambiguityError(query, matches)
	}

	lowerQ := strings.ToLower(q)
	for _, s := range sections {
		if strings.Contains(strings.ToLower(s.Path), lowerQ) || strings.Contains(strings.ToLower(s.Title), lowerQ) {
			matches = append(matches, s)
		}
	}
	if len(matches) == 1 {
		return matches[0], nil
	}
	if len(matches) > 1 {
		return Section{}, ambiguityError(query, matches)
	}

	return Section{}, fmt.Errorf("section %q not found", query)
}

func ExtractSection(src []byte, query string, lineNumbers bool) (SectionSlice, error) {
	sections := ParseOutline(src)
	sec, err := ResolveSection(sections, query)
	if err != nil {
		return SectionSlice{}, err
	}
	lines := splitLines(src)
	var b strings.Builder
	for ln := sec.StartLine; ln <= sec.EndLine; ln++ {
		if ln > sec.StartLine {
			b.WriteByte('\n')
		}
		if lineNumbers {
			fmt.Fprintf(&b, "L%d: %s", ln, lines[ln-1].text)
		} else {
			b.WriteString(lines[ln-1].text)
		}
	}
	return SectionSlice{
		Section: sec,
		Content: b.String(),
	}, nil
}
