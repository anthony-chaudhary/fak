package mddoc

import (
	"bytes"
	"fmt"
	"strings"
)

type EditOp string

const (
	OpReplace     EditOp = "replace"
	OpReplaceBody EditOp = "replace_body"
	OpAppend      EditOp = "append"
	OpPrepend     EditOp = "prepend"
	OpInsertAfter EditOp = "insert_after"
	OpDelete      EditOp = "delete"
)

func dominantLineEnding(src []byte) string {
	crlf := 0
	lf := 0
	for i := 0; i < len(src); i++ {
		if src[i] == '\n' {
			if i > 0 && src[i-1] == '\r' {
				crlf++
			} else {
				lf++
			}
		}
	}
	if crlf > lf {
		return "\r\n"
	}
	return "\n"
}

func normalizeContentLines(content string) []string {
	if content == "" {
		return nil
	}
	norm := strings.ReplaceAll(content, "\r\n", "\n")
	norm = strings.TrimSuffix(norm, "\n")
	if norm == "" {
		return []string{""}
	}
	return strings.Split(norm, "\n")
}

func joinWithEOL(lines []string, eol string, trailingNL bool) []byte {
	if len(lines) == 0 {
		return nil
	}
	var b strings.Builder
	for i, l := range lines {
		if i > 0 {
			b.WriteString(eol)
		}
		b.WriteString(l)
	}
	if trailingNL {
		b.WriteString(eol)
	}
	return []byte(b.String())
}

func rawLines(src []byte) []string {
	infos := splitLines(src)
	out := make([]string, len(infos))
	for i, info := range infos {
		out[i] = info.text
	}
	return out
}

func replaceRange(lines []string, startIdx, endIdx int, insert []string) []string {
	out := make([]string, 0, len(lines)-(endIdx-startIdx)+len(insert))
	out = append(out, lines[:startIdx]...)
	out = append(out, insert...)
	out = append(out, lines[endIdx:]...)
	return out
}

func ApplyLineRangeEdit(src []byte, startLine, endLine int, content string) ([]byte, error) {
	lines := rawLines(src)
	if startLine < 1 || endLine < startLine || endLine > len(lines) {
		return nil, fmt.Errorf("line range %d..%d out of bounds (1..%d)", startLine, endLine, len(lines))
	}
	eol := dominantLineEnding(src)
	trailingNL := bytes.HasSuffix(src, []byte("\n"))
	insert := normalizeContentLines(content)
	updated := replaceRange(lines, startLine-1, endLine, insert)
	return joinWithEOL(updated, eol, trailingNL), nil
}

func ApplySectionEdit(src []byte, query string, op EditOp, content string) ([]byte, Section, error) {
	sections := ParseOutline(src)
	sec, err := ResolveSection(sections, query)
	if err != nil {
		return nil, Section{}, err
	}

	lines := rawLines(src)
	eol := dominantLineEnding(src)
	trailingNL := bytes.HasSuffix(src, []byte("\n"))
	insert := normalizeContentLines(content)

	var updated []string
	switch op {
	case OpReplace:
		updated = replaceRange(lines, sec.StartLine-1, sec.EndLine, insert)
	case OpReplaceBody:
		updated = replaceRange(lines, sec.StartLine, sec.EndLine, insert)
	case OpPrepend:
		updated = replaceRange(lines, sec.StartLine, sec.StartLine, insert)
	case OpAppend:
		if len(insert) == 0 {
			updated = lines
		} else {
			anchor := sec.EndLine
			for anchor > sec.StartLine && strings.TrimSpace(lines[anchor-1]) == "" {
				anchor--
			}
			updated = replaceRange(lines, anchor, anchor, insert)
		}
	case OpInsertAfter:
		if len(insert) == 0 {
			updated = lines
		} else {
			var block []string
			if strings.TrimSpace(lines[sec.EndLine-1]) != "" {
				block = append(block, "")
			}
			block = append(block, insert...)
			if sec.EndLine < len(lines) && strings.TrimSpace(lines[sec.EndLine]) != "" {
				block = append(block, "")
			}
			updated = replaceRange(lines, sec.EndLine, sec.EndLine, block)
		}
	case OpDelete:
		updated = replaceRange(lines, sec.StartLine-1, sec.EndLine, nil)
	default:
		return nil, Section{}, fmt.Errorf("unknown edit op %q", op)
	}

	return joinWithEOL(updated, eol, trailingNL), sec, nil
}
