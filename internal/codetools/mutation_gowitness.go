package codetools

import (
	"bytes"
	"errors"
	"fmt"
	"go/format"
	"go/scanner"
	"path/filepath"
	"strings"
)

// maxGoWitnessBytes bounds the post-edit Go check so a huge generated file
// never stalls a mutation result.
const maxGoWitnessBytes = 1 << 20

// goSourceWarnings is the post-mutation Go witness. A small model that edits a
// .go file gets told at once, in the tool result, when the bytes it published
// no longer parse or are not gofmt-clean, instead of finding out from the
// oracle after the run (the native comment-sweep failure mode). It names a
// location and a remedy only, never file content, matching the Refusal detail
// contract. Non-Go paths and oversized files return nil.
func goSourceWarnings(rel string, src []byte) []string {
	if !strings.EqualFold(filepath.Ext(rel), ".go") || len(src) > maxGoWitnessBytes {
		return nil
	}
	formatted, err := format.Source(src)
	if err != nil {
		line := 0
		var list scanner.ErrorList
		if errors.As(err, &list) && len(list) > 0 {
			line = list[0].Pos.Line
		}
		if line > 0 {
			return []string{fmt.Sprintf("%s no longer parses as Go (first syntax error near line %d); Read that region and fix it before continuing", rel, line)}
		}
		return []string{fmt.Sprintf("%s no longer parses as Go; Read it and fix the syntax before continuing", rel)}
	}
	if !bytes.Equal(formatted, src) {
		return []string{fmt.Sprintf("%s is not gofmt-clean; run gofmt -w %s (or fix the indentation) before finishing", rel, filepath.ToSlash(rel))}
	}
	return nil
}

func commentHygieneWarnings(rel string, added []byte) []string {
	if !strings.HasSuffix(strings.ToLower(filepath.ToSlash(rel)), "_test.go") || len(added) > maxGoWitnessBytes {
		return nil
	}
	count := 0
	firstLine := 0
	lines := strings.Split(string(added), "\n")
	for i, line := range lines {
		trimmed := strings.TrimSpace(line)
		if !strings.HasPrefix(trimmed, "//") {
			continue
		}
		if isAllowedTestDirectiveComment(trimmed) {
			continue
		}
		count++
		if firstLine == 0 {
			firstLine = i + 1
		}
	}
	if count == 0 {
		return nil
	}
	return []string{fmt.Sprintf("comment_hygiene: %s adds %d // prose line(s) in *_test.go (first near line %d); keep *_test.go at 0 prose comments", filepath.ToSlash(rel), count, firstLine)}
}

func isAllowedTestDirectiveComment(trimmed string) bool {
	return strings.HasPrefix(trimmed, "//go:") ||
		strings.HasPrefix(trimmed, "// +build") ||
		strings.HasPrefix(trimmed, "//line ") ||
		strings.HasPrefix(trimmed, "// fak-test:") ||
		strings.HasPrefix(trimmed, "//nolint")
}

func addedEditLines(oldStr, newStr string) []byte {
	oldCounts := make(map[string]int)
	for _, line := range strings.Split(oldStr, "\n") {
		oldCounts[strings.TrimSpace(line)]++
	}
	var added []string
	for _, line := range strings.Split(newStr, "\n") {
		key := strings.TrimSpace(line)
		if oldCounts[key] > 0 {
			oldCounts[key]--
			continue
		}
		added = append(added, line)
	}
	return []byte(strings.Join(added, "\n"))
}
