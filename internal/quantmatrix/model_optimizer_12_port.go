package quantmatrix

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// QuantCfgEntry represents one wildcard rule in a declarative quantization recipe.
type QuantCfgEntry struct {
	Pattern    string
	Enable     bool
	HasEnable  bool
	NumBits    int
	HasNumBits bool
	BlockSizes map[int]int
	Params     map[string]string
}

// QuantRecipe represents a declarative YAML quantization recipe with $import composition.
type QuantRecipe struct {
	Schema    string
	Name      string
	Algorithm string
	Imports   []string
	QuantCfg  []QuantCfgEntry
	Metadata  map[string]string
}

// RecipeResolver loads raw recipe YAML bytes for a given import reference.
type RecipeResolver func(importRef string, fromPath string) (resolvedPath string, data []byte, err error)

// DefaultFSRecipeResolver resolves imports relative to the importing file first,
// then against optional searchRoots on the local filesystem.
func DefaultFSRecipeResolver(searchRoots ...string) RecipeResolver {
	return func(importRef, fromPath string) (string, []byte, error) {
		candidates := make([]string, 0, 1+len(searchRoots))
		if fromPath != "" {
			candidates = append(candidates, filepath.Join(filepath.Dir(fromPath), importRef))
		} else {
			candidates = append(candidates, importRef)
		}
		for _, root := range searchRoots {
			candidates = append(candidates, filepath.Join(root, importRef))
		}
		for _, cand := range candidates {
			abs, err := filepath.Abs(cand)
			if err != nil {
				continue
			}
			data, err := os.ReadFile(abs)
			if err == nil {
				return abs, data, nil
			}
		}
		return "", nil, fmt.Errorf("quantmatrix: recipe import %q not found", importRef)
	}
}

// LoadRecipeFile parses a recipe and recursively resolves $import bases with
// cycle detection and child-overrides-parent merge semantics.
func LoadRecipeFile(path string, resolver RecipeResolver) (*QuantRecipe, error) {
	if resolver == nil {
		resolver = DefaultFSRecipeResolver()
	}
	abs, err := filepath.Abs(path)
	if err != nil {
		return nil, err
	}
	data, err := os.ReadFile(abs)
	if err != nil {
		return nil, err
	}
	return loadRecipeRecursive(abs, data, resolver, map[string]bool{})
}

func loadRecipeRecursive(path string, data []byte, resolver RecipeResolver, visiting map[string]bool) (*QuantRecipe, error) {
	if visiting[path] {
		return nil, fmt.Errorf("quantmatrix: cyclic recipe $import at %q", path)
	}
	visiting[path] = true
	defer delete(visiting, path)

	child, err := ParseRecipeYAML(data)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if len(child.Imports) == 0 {
		return child, nil
	}

	merged := &QuantRecipe{
		Metadata: make(map[string]string),
	}
	for _, imp := range child.Imports {
		impPath, impData, err := resolver(imp, path)
		if err != nil {
			return nil, err
		}
		parent, err := loadRecipeRecursive(impPath, impData, resolver, visiting)
		if err != nil {
			return nil, err
		}
		mergeRecipeInto(merged, parent)
	}
	mergeRecipeInto(merged, child)
	merged.Imports = append([]string(nil), child.Imports...)
	return merged, nil
}

func mergeRecipeInto(dst, src *QuantRecipe) {
	if src.Schema != "" {
		dst.Schema = src.Schema
	}
	if src.Name != "" {
		dst.Name = src.Name
	}
	if src.Algorithm != "" {
		dst.Algorithm = src.Algorithm
	}
	if dst.Metadata == nil {
		dst.Metadata = make(map[string]string)
	}
	for k, v := range src.Metadata {
		dst.Metadata[k] = v
	}
	for _, entry := range src.QuantCfg {
		idx := -1
		for i, existing := range dst.QuantCfg {
			if existing.Pattern == entry.Pattern {
				idx = i
				break
			}
		}
		if idx < 0 {
			dst.QuantCfg = append(dst.QuantCfg, cloneQuantCfgEntry(entry))
			continue
		}
		dst.QuantCfg[idx] = overrideQuantCfgEntry(dst.QuantCfg[idx], entry)
	}
}

func cloneQuantCfgEntry(e QuantCfgEntry) QuantCfgEntry {
	cp := e
	if e.BlockSizes != nil {
		cp.BlockSizes = make(map[int]int, len(e.BlockSizes))
		for k, v := range e.BlockSizes {
			cp.BlockSizes[k] = v
		}
	}
	if e.Params != nil {
		cp.Params = make(map[string]string, len(e.Params))
		for k, v := range e.Params {
			cp.Params[k] = v
		}
	}
	return cp
}

func overrideQuantCfgEntry(base, over QuantCfgEntry) QuantCfgEntry {
	res := cloneQuantCfgEntry(base)
	if over.HasEnable {
		res.Enable = over.Enable
		res.HasEnable = true
	}
	if over.HasNumBits {
		res.NumBits = over.NumBits
		res.HasNumBits = true
	}
	if len(over.BlockSizes) > 0 {
		if res.BlockSizes == nil {
			res.BlockSizes = make(map[int]int, len(over.BlockSizes))
		}
		for k, v := range over.BlockSizes {
			res.BlockSizes[k] = v
		}
	}
	if len(over.Params) > 0 {
		if res.Params == nil {
			res.Params = make(map[string]string, len(over.Params))
		}
		for k, v := range over.Params {
			res.Params[k] = v
		}
	}
	return res
}

// ParseRecipeYAML parses a declarative quantization recipe YAML subset.
func ParseRecipeYAML(data []byte) (*QuantRecipe, error) {
	rec := &QuantRecipe{
		Metadata: make(map[string]string),
	}
	lines := strings.Split(strings.ReplaceAll(string(data), "\r\n", "\n"), "\n")

	section := ""
	var curEntry *QuantCfgEntry
	inBlockSizes := false
	entryIndent := -1

	flushEntry := func() {
		if curEntry != nil {
			rec.QuantCfg = append(rec.QuantCfg, *curEntry)
			curEntry = nil
			inBlockSizes = false
		}
	}

	for lineNo, raw := range lines {
		clean := stripYAMLComment(raw)
		if strings.TrimSpace(clean) == "" {
			continue
		}
		indent := len(clean) - len(strings.TrimLeft(clean, " "))
		trimmed := strings.TrimSpace(clean)

		if indent == 0 {
			flushEntry()
			section = ""
			k, v, ok := splitYAMLKV(trimmed)
			if !ok {
				return nil, fmt.Errorf("line %d: expected key: value, got %q", lineNo+1, trimmed)
			}
			switch k {
			case "schema", "recipe_version":
				rec.Schema = unquoteYAML(v)
			case "name":
				rec.Name = unquoteYAML(v)
			case "algorithm":
				rec.Algorithm = unquoteYAML(v)
			case "$import":
				if v != "" {
					rec.Imports = append(rec.Imports, parseInlineListOrScalar(v)...)
				} else {
					section = "$import"
				}
			case "quant_cfg":
				section = "quant_cfg"
			default:
				if v != "" {
					rec.Metadata[k] = unquoteYAML(v)
				}
			}
			continue
		}

		switch section {
		case "$import":
			if strings.HasPrefix(trimmed, "- ") {
				rec.Imports = append(rec.Imports, unquoteYAML(strings.TrimSpace(trimmed[2:])))
			}
		case "quant_cfg":
			if strings.HasPrefix(trimmed, "- ") {
				flushEntry()
				entryIndent = indent
				curEntry = &QuantCfgEntry{
					BlockSizes: make(map[int]int),
					Params:     make(map[string]string),
				}
				rest := strings.TrimSpace(trimmed[2:])
				if rest != "" {
					k, v, ok := splitYAMLKV(rest)
					if !ok {
						return nil, fmt.Errorf("line %d: invalid quant_cfg item %q", lineNo+1, rest)
					}
					if v == "" {
						// Map-key style: - "*weight_quantizer*":
						curEntry.Pattern = unquoteYAML(k)
					} else if err := applyEntryKV(curEntry, k, v); err != nil {
						return nil, fmt.Errorf("line %d: %w", lineNo+1, err)
					}
				}
				continue
			}
			if curEntry == nil {
				return nil, fmt.Errorf("line %d: quant_cfg attribute outside list item", lineNo+1)
			}
			if inBlockSizes && indent > entryIndent+2 {
				k, v, ok := splitYAMLKV(trimmed)
				if !ok {
					return nil, fmt.Errorf("line %d: invalid block_sizes entry %q", lineNo+1, trimmed)
				}
				bk, err := strconv.Atoi(unquoteYAML(k))
				if err != nil {
					return nil, fmt.Errorf("line %d: invalid block_sizes key %q", lineNo+1, k)
				}
				bv, err := strconv.Atoi(unquoteYAML(v))
				if err != nil {
					return nil, fmt.Errorf("line %d: invalid block_sizes value %q", lineNo+1, v)
				}
				curEntry.BlockSizes[bk] = bv
				continue
			}
			inBlockSizes = false
			k, v, ok := splitYAMLKV(trimmed)
			if !ok {
				return nil, fmt.Errorf("line %d: expected key: value in quant_cfg, got %q", lineNo+1, trimmed)
			}
			if k == "block_sizes" && v == "" {
				inBlockSizes = true
				continue
			}
			if err := applyEntryKV(curEntry, k, v); err != nil {
				return nil, fmt.Errorf("line %d: %w", lineNo+1, err)
			}
		default:
			k, v, ok := splitYAMLKV(trimmed)
			if ok && v != "" {
				rec.Metadata[k] = unquoteYAML(v)
			}
		}
	}
	flushEntry()
	return rec, nil
}

func applyEntryKV(entry *QuantCfgEntry, k, v string) error {
	switch k {
	case "pattern":
		entry.Pattern = unquoteYAML(v)
	case "enable":
		b, err := strconv.ParseBool(strings.ToLower(unquoteYAML(v)))
		if err != nil {
			return fmt.Errorf("invalid enable bool %q", v)
		}
		entry.Enable = b
		entry.HasEnable = true
	case "num_bits":
		n, err := strconv.Atoi(unquoteYAML(v))
		if err != nil {
			return fmt.Errorf("invalid num_bits int %q", v)
		}
		entry.NumBits = n
		entry.HasNumBits = true
	case "block_sizes":
		if strings.HasPrefix(v, "{") && strings.HasSuffix(v, "}") {
			inner := strings.TrimSpace(v[1 : len(v)-1])
			if inner != "" {
				for _, pair := range strings.Split(inner, ",") {
					pk, pv, ok := splitYAMLKV(strings.TrimSpace(pair))
					if !ok {
						return fmt.Errorf("invalid inline block_sizes pair %q", pair)
					}
					bk, err := strconv.Atoi(unquoteYAML(pk))
					if err != nil {
						return fmt.Errorf("invalid block_sizes key %q", pk)
					}
					bv, err := strconv.Atoi(unquoteYAML(pv))
					if err != nil {
						return fmt.Errorf("invalid block_sizes value %q", pv)
					}
					entry.BlockSizes[bk] = bv
				}
			}
		}
	default:
		entry.Params[k] = unquoteYAML(v)
	}
	return nil
}

func stripYAMLComment(line string) string {
	inSingle := false
	inDouble := false
	for i := 0; i < len(line); i++ {
		switch line[i] {
		case '\'':
			if !inDouble {
				inSingle = !inSingle
			}
		case '"':
			if !inSingle {
				inDouble = !inDouble
			}
		case '#':
			if !inSingle && !inDouble {
				return line[:i]
			}
		}
	}
	return line
}

func splitYAMLKV(s string) (string, string, bool) {
	inSingle := false
	inDouble := false
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '\'':
			if !inDouble {
				inSingle = !inSingle
			}
		case '"':
			if !inSingle {
				inDouble = !inDouble
			}
		case ':':
			if !inSingle && !inDouble && (i+1 == len(s) || s[i+1] == ' ') {
				k := strings.TrimSpace(s[:i])
				v := strings.TrimSpace(s[i+1:])
				return unquoteYAML(k), v, true
			}
		}
	}
	return "", "", false
}

func unquoteYAML(s string) string {
	s = strings.TrimSpace(s)
	if len(s) >= 2 && ((s[0] == '"' && s[len(s)-1] == '"') || (s[0] == '\'' && s[len(s)-1] == '\'')) {
		return s[1 : len(s)-1]
	}
	return s
}

func parseInlineListOrScalar(v string) []string {
	v = strings.TrimSpace(v)
	if strings.HasPrefix(v, "[") && strings.HasSuffix(v, "]") {
		inner := strings.TrimSpace(v[1 : len(v)-1])
		if inner == "" {
			return nil
		}
		parts := strings.Split(inner, ",")
		out := make([]string, 0, len(parts))
		for _, p := range parts {
			if u := unquoteYAML(p); u != "" {
				out = append(out, u)
			}
		}
		return out
	}
	return []string{unquoteYAML(v)}
}

// MatchRecipePattern reports whether target matches a wildcard pattern containing '*'.
func MatchRecipePattern(pattern, target string) bool {
	if pattern == "*" {
		return true
	}
	parts := strings.Split(pattern, "*")
	if len(parts) == 1 {
		return pattern == target
	}
	if !strings.HasPrefix(target, parts[0]) {
		return false
	}
	pos := len(parts[0])
	for i := 1; i < len(parts)-1; i++ {
		if parts[i] == "" {
			continue
		}
		idx := strings.Index(target[pos:], parts[i])
		if idx < 0 {
			return false
		}
		pos += idx + len(parts[i])
	}
	last := parts[len(parts)-1]
	return strings.HasSuffix(target[pos:], last)
}
