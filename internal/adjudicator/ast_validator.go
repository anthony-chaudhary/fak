package adjudicator

import (
	"encoding/json"
	"errors"
	"go/parser"
	"go/scanner"
	"go/token"
	"os"
	"path/filepath"
	"strings"
)

const maxSyntaxValidateBytes = 4 << 20

type SyntaxValidationError struct {
	Path   string
	Line   int
	Col    int
	Detail string
}

func (e *SyntaxValidationError) Error() string {
	if e == nil {
		return ""
	}
	return findingLine(e.Path, e.Line, e.Col, e.Detail)
}

func ValidateSyntax(filename string, content []byte) error {
	switch strings.ToLower(filepath.Ext(filename)) {
	case ".go":
		fset := token.NewFileSet()
		if _, err := parser.ParseFile(fset, filename, content, parser.AllErrors); err != nil {
			var el scanner.ErrorList
			if errors.As(err, &el) && len(el) > 0 {
				first := el[0]
				return &SyntaxValidationError{
					Path:   filename,
					Line:   first.Pos.Line,
					Col:    first.Pos.Column,
					Detail: "invalid Go syntax",
				}
			}
			return &SyntaxValidationError{
				Path:   filename,
				Detail: "invalid Go syntax",
			}
		}
		return nil
	case ".json":
		if json.Valid(content) {
			return nil
		}
		line, col := 0, 0
		var v any
		if err := json.Unmarshal(content, &v); err != nil {
			var se *json.SyntaxError
			if errors.As(err, &se) {
				line, col = offsetToLineCol(content, int(se.Offset))
			}
		}
		return &SyntaxValidationError{
			Path:   filename,
			Line:   line,
			Col:    col,
			Detail: "invalid JSON syntax",
		}
	default:
		return nil
	}
}

func editTool(tool string) bool {
	low := strings.ToLower(strings.TrimSpace(tool))
	if wholeFileWrite(low) {
		return false
	}
	switch low {
	case "edit", "edit_file", "multiedit", "str_replace", "str_replace_editor", "replace":
		return true
	default:
		return false
	}
}

type editReplacement struct {
	oldText    string
	newText    string
	replaceAll bool
}

func extractEditReplacements(args map[string]any) ([]editReplacement, bool) {
	if args == nil {
		return nil, false
	}
	for _, listKey := range []string{"edits", "Edits"} {
		raw, ok := args[listKey]
		if !ok {
			continue
		}
		items, ok := raw.([]any)
		if !ok || len(items) == 0 {
			return nil, false
		}
		out := make([]editReplacement, 0, len(items))
		for _, item := range items {
			m, ok := item.(map[string]any)
			if !ok {
				return nil, false
			}
			rep, ok := singleEditReplacement(m)
			if !ok {
				return nil, false
			}
			out = append(out, rep)
		}
		return out, true
	}
	if rep, ok := singleEditReplacement(args); ok {
		return []editReplacement{rep}, true
	}
	return nil, false
}

func singleEditReplacement(args map[string]any) (editReplacement, bool) {
	pairs := [][2]string{
		{"old_string", "new_string"},
		{"old_str", "new_str"},
		{"old_text", "new_text"},
		{"oldString", "newString"},
		{"Target", "Replacement"},
	}
	replaceAll, _ := boolArg(args, "replace_all")
	if !replaceAll {
		replaceAll, _ = boolArg(args, "replaceAll")
	}
	for _, pair := range pairs {
		oldVal, hasOld := args[pair[0]]
		newVal, hasNew := args[pair[1]]
		if !hasOld || !hasNew {
			continue
		}
		oldStr, okOld := oldVal.(string)
		newStr, okNew := newVal.(string)
		if !okOld || !okNew || oldStr == "" {
			return editReplacement{}, false
		}
		return editReplacement{
			oldText:    oldStr,
			newText:    newStr,
			replaceAll: replaceAll,
		}, true
	}
	return editReplacement{}, false
}

func prospectiveEditContent(path string, args map[string]any) ([]byte, bool) {
	if strings.TrimSpace(path) == "" {
		return nil, false
	}
	ext := strings.ToLower(filepath.Ext(path))
	if ext != ".go" && ext != ".json" {
		return nil, false
	}
	reps, ok := extractEditReplacements(args)
	if !ok {
		return nil, false
	}
	fi, err := os.Stat(path)
	if err != nil || fi.IsDir() || fi.Size() > maxSyntaxValidateBytes {
		return nil, false
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, false
	}
	cur := string(raw)
	for _, rep := range reps {
		n := strings.Count(cur, rep.oldText)
		if n == 0 {
			return nil, false
		}
		if !rep.replaceAll && n > 1 {
			return nil, false
		}
		if rep.replaceAll {
			cur = strings.ReplaceAll(cur, rep.oldText, rep.newText)
		} else {
			cur = strings.Replace(cur, rep.oldText, rep.newText, 1)
		}
	}
	return []byte(cur), true
}

func lintMutationMalformed(tool, path string, args map[string]any) string {
	if wholeFileWrite(tool) {
		return lintWriteMalformed(path, args)
	}
	if editTool(tool) {
		prospective, ok := prospectiveEditContent(path, args)
		if !ok {
			return ""
		}
		if err := ValidateSyntax(path, prospective); err != nil {
			return err.Error()
		}
	}
	return ""
}
