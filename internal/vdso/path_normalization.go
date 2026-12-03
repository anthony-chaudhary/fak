package vdso

import (
	"encoding/json"
	"path"
	"strings"
)

// CanonicalizePath normalizes Windows/POSIX path separators, "."/".." segments,
// and case (always for Windows drive paths, and for all paths when
// isCaseInsensitiveOS is true) so equivalent paths produce identical tier-2 keys.
func CanonicalizePath(raw string) string {
	s := strings.TrimSpace(raw)
	if s == "" {
		return ""
	}
	s = strings.ReplaceAll(s, "\\", "/")
	winDrive := isWindowsDrivePath(s)
	s = path.Clean(s)
	if winDrive || isCaseInsensitiveOS {
		s = strings.ToLower(s)
	}
	return s
}

func normalizeSemanticPathFields(args []byte) ([]byte, bool) {
	if len(args) == 0 {
		return nil, false
	}
	var object map[string]any
	if err := json.Unmarshal(args, &object); err != nil || object == nil {
		return nil, false
	}
	changed := false
	for _, field := range filePathArgKeys {
		value, present := object[field]
		if !present {
			continue
		}
		str, ok := value.(string)
		if !ok || str == "" {
			continue
		}
		canon := CanonicalizePath(str)
		if canon != str {
			object[field] = canon
			changed = true
		}
	}
	if !changed {
		return nil, false
	}
	normalized, err := json.Marshal(object)
	if err != nil {
		return nil, false
	}
	return normalized, true
}

// RegisterNonsemanticPathFields declares top-level string path fields that do not
// affect a tool's result. Their values are omitted from that tool's tier-2 cache
// hash, while every undeclared field remains semantic.
func (v *VDSO) RegisterNonsemanticPathFields(tool string, fields ...string) {
	v.regMu.Lock()
	declaration := v.nonsemanticPathFields[tool]
	if declaration == nil {
		if v.nonsemanticPathFields == nil {
			v.nonsemanticPathFields = make(map[string]map[string]struct{})
		}
		declaration = make(map[string]struct{})
		v.nonsemanticPathFields[tool] = declaration
	}
	for _, field := range fields {
		if field != "" {
			declaration[field] = struct{}{}
		}
	}
	v.regMu.Unlock()
}

func (v *VDSO) normalizeNonsemanticPathFields(tool string, args []byte, nearDup bool) ([]byte, bool, bool) {
	v.regMu.RLock()
	declaration := v.nonsemanticPathFields[tool]
	if len(declaration) == 0 {
		v.regMu.RUnlock()
		return nil, false, true
	}
	fields := make([]string, 0, len(declaration))
	for field := range declaration {
		fields = append(fields, field)
	}
	v.regMu.RUnlock()

	var object map[string]any
	if err := json.Unmarshal(args, &object); err != nil || object == nil {
		return nil, true, false
	}
	for _, field := range fields {
		value, present := object[field]
		if !present {
			continue
		}
		if _, ok := value.(string); !ok {
			return nil, true, false
		}
		delete(object, field)
	}
	if nearDup {
		var anyObj any = object
		normalizeStrings(&anyObj)
	}
	normalized, err := json.Marshal(object)
	if err != nil {
		return nil, true, false
	}
	return normalized, true, true
}
