package adjudicator

// lintwrites.go is the in-process realization of the opt-in write-scoped lint
// verdict (#536): a whole-file write whose content does not parse is refused
// with MALFORMED before it lands. It is the decide-path dual of codelint's
// advisory write-lint (internal/swebench lintWritten), with two load-bearing
// differences from calling codelint directly:
//
//   - No os/exec. codelint's Python/CUDA packs shell out, and this package sits
//     on the live decide path (internal/registrations blank-imports the
//     adjudicator), so importing codelint would put a non-literal
//     exec.CommandContext on the request-path closure and break architest's
//     TestRequestPathInterpreterFree. The Go and JSON grammars parse in-process
//     via the stdlib, so those two — the common agent languages — are checked
//     here; everything else DEFERs (fail open).
//   - Bounded disclosure. The deny carries one location plus a fixed diagnostic
//     class, never parser text or file bytes: the deny channel is not a content oracle.
//
// The parse is the same stable stdlib primitive codelint's in-process packs use
// (go/parser, encoding/json); the small duplication is the price of keeping the
// decide path subprocess-free.

import (
	"fmt"
	"strings"
)

// wholeFileWrite reports whether tool carries a FULL file body (write/create
// semantics), as opposed to a partial edit/patch/replace whose fragment would
// never parse standalone. The lint rung is scoped to whole-file writes so a
// partial edit is never false-denied as MALFORMED — it DEFERs (fail open).
func wholeFileWrite(tool string) bool {
	low := strings.ToLower(tool)
	for _, w := range []string{"write", "create"} {
		if strings.Contains(low, w) {
			return true
		}
	}
	return false
}

// writeContent extracts the full-file content string a write tool carries, trying
// the common content arg keys across agent tool dialects (write_file's "content",
// the Aider/Claude "file_text"). Returns ("", false) when no string content arg
// is present — a write with no content DEFERs.
func writeContent(args map[string]any) (string, bool) {
	for _, k := range []string{"content", "file_text", "text"} {
		if v, ok := args[k]; ok {
			if s, ok := v.(string); ok {
				return s, true
			}
		}
	}
	return "", false
}

func lintWriteMalformed(path string, args map[string]any) string {
	content, ok := writeContent(args)
	if !ok {
		return ""
	}
	if err := ValidateSyntax(path, []byte(content)); err != nil {
		return err.Error()
	}
	return ""
}

// findingLine renders the bounded file:line:col witness the MALFORMED deny
// carries. Callers pass a fixed diagnostic class rather than parser text because
// parser errors may quote attacker-authored tokens. A zero line/col collapses to
// "<path>: <detail>".
func findingLine(name string, line, col int, detail string) string {
	if line <= 0 {
		return name + ": " + detail
	}
	if col <= 0 {
		return fmt.Sprintf("%s:%d: %s", name, line, detail)
	}
	return fmt.Sprintf("%s:%d:%d: %s", name, line, col, detail)
}

// offsetToLineCol maps a 0-based byte offset into 1-based line/column. Mirrors
// codelint's helper (used by the JSON pack to convert the decoder's byte offset
// into a citable location).
func offsetToLineCol(src []byte, off int) (line, col int) {
	if off < 0 {
		return 0, 0
	}
	if off > len(src) {
		off = len(src)
	}
	line, col = 1, 1
	for i := 0; i < off; i++ {
		if src[i] == '\n' {
			line++
			col = 1
		} else {
			col++
		}
	}
	return line, col
}
