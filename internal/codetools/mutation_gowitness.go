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
