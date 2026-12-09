package workerworktree

import (
	"fmt"
	"go/ast"
	"go/build/constraint"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

type goModInfo struct {
	modulePath    string
	localReplaces map[string]string
}

func ResolveSparseConeClosure(root string, paths []string) ([]string, error) {
	root = strings.TrimSpace(root)
	if root == "" || len(paths) == 0 {
		return nil, nil
	}

	coneSet := map[string]struct{}{}
	goTargetSet := map[string]struct{}{}

	for _, raw := range paths {
		norm, ok, err := normalizeClosurePath(raw)
		if err != nil {
			return nil, err
		}
		if !ok {
			continue
		}
		if norm == "." {
			return nil, nil
		}

		abs := filepath.Join(root, filepath.FromSlash(norm))
		fi, statErr := os.Stat(abs)
		switch {
		case statErr == nil && fi.IsDir():
			coneSet[norm] = struct{}{}
			for _, pkgDir := range collectGoPackageDirs(root, norm) {
				goTargetSet[pkgDir] = struct{}{}
			}
		case statErr == nil:
			dir := path.Dir(norm)
			if dir != "." {
				coneSet[dir] = struct{}{}
			}
			if strings.HasSuffix(norm, ".go") || dirHasGoFiles(root, dir) {
				goTargetSet[dir] = struct{}{}
			}
		default:
			dir := norm
			if strings.Contains(path.Base(norm), ".") {
				dir = path.Dir(norm)
			}
			anc := nearestExistingAncestor(root, dir)
			if anc != "" && anc != "." {
				coneSet[anc] = struct{}{}
			} else if dir != "." {
				coneSet[dir] = struct{}{}
			}
			if strings.HasSuffix(norm, ".go") || (anc != "" && dirHasGoFiles(root, anc)) {
				if anc != "" {
					goTargetSet[anc] = struct{}{}
				}
			}
		}
	}

	if len(goTargetSet) > 0 {
		if modInfo, ok := readGoModInfo(root); ok {
			targets := sortedKeys(goTargetSet)
			closureDirs := resolveGoImportClosure(root, modInfo, targets)
			for _, d := range closureDirs {
				if d != "" && d != "." {
					coneSet[d] = struct{}{}
				}
			}
			if fi, err := os.Stat(filepath.Join(root, "vendor", "modules.txt")); err == nil && !fi.IsDir() {
				coneSet["vendor"] = struct{}{}
			}
		}
	}

	return pruneRedundantConeDirs(sortedKeys(coneSet)), nil
}

func normalizeClosurePath(raw string) (string, bool, error) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return "", false, nil
	}
	s = strings.ReplaceAll(s, "\\", "/")
	s = strings.TrimLeft(s, "/")
	s = path.Clean(s)
	if s == "" {
		return "", false, nil
	}
	if s == ".." || strings.HasPrefix(s, "../") {
		return "", false, fmt.Errorf("path escapes repository root: %q", raw)
	}
	return s, true, nil
}

func nearestExistingAncestor(root, rel string) string {
	cur := rel
	for {
		if cur == "" || cur == "." {
			return "."
		}
		if fi, err := os.Stat(filepath.Join(root, filepath.FromSlash(cur))); err == nil && fi.IsDir() {
			return cur
		}
		parent := path.Dir(cur)
		if parent == cur {
			return "."
		}
		cur = parent
	}
}

func dirHasGoFiles(root, rel string) bool {
	abs := root
	if rel != "" && rel != "." {
		abs = filepath.Join(root, filepath.FromSlash(rel))
	}
	entries, err := os.ReadDir(abs)
	if err != nil {
		return false
	}
	for _, entry := range entries {
		if !entry.IsDir() && strings.HasSuffix(entry.Name(), ".go") {
			return true
		}
	}
	return false
}

func collectGoPackageDirs(root, relDir string) []string {
	start := filepath.Join(root, filepath.FromSlash(relDir))
	seen := map[string]struct{}{}
	_ = filepath.WalkDir(start, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.IsDir() {
			name := d.Name()
			if p != start && (name == ".git" || name == "testdata" || name == "vendor" || name == "node_modules" || strings.HasPrefix(name, ".") || strings.HasPrefix(name, "_")) {
				return filepath.SkipDir
			}
			return nil
		}
		if strings.HasSuffix(d.Name(), ".go") {
			rel, relErr := filepath.Rel(root, filepath.Dir(p))
			if relErr == nil {
				seen[path.Clean(filepath.ToSlash(rel))] = struct{}{}
			}
		}
		return nil
	})
	return sortedKeys(seen)
}

func readGoModInfo(root string) (goModInfo, bool) {
	data, err := os.ReadFile(filepath.Join(root, "go.mod"))
	if err != nil {
		return goModInfo{}, false
	}
	info := goModInfo{localReplaces: map[string]string{}}
	inReplaceBlock := false
	for _, rawLine := range strings.Split(string(data), "\n") {
		line := rawLine
		if idx := strings.Index(line, "//"); idx >= 0 {
			line = line[:idx]
		}
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		if inReplaceBlock {
			if line == ")" {
				inReplaceBlock = false
				continue
			}
			parseReplaceSpec(line, info.localReplaces)
			continue
		}
		if strings.HasPrefix(line, "module ") {
			mod := strings.TrimSpace(strings.TrimPrefix(line, "module "))
			if unq, err := strconv.Unquote(mod); err == nil {
				mod = unq
			}
			info.modulePath = strings.TrimSuffix(mod, "/")
			continue
		}
		if line == "replace (" {
			inReplaceBlock = true
			continue
		}
		if strings.HasPrefix(line, "replace ") {
			spec := strings.TrimSpace(strings.TrimPrefix(line, "replace "))
			if strings.HasPrefix(spec, "(") {
				inReplaceBlock = true
				spec = strings.TrimSpace(strings.TrimPrefix(spec, "("))
				if spec != "" && spec != ")" {
					parseReplaceSpec(spec, info.localReplaces)
				}
				continue
			}
			parseReplaceSpec(spec, info.localReplaces)
		}
	}
	if info.modulePath == "" {
		return goModInfo{}, false
	}
	return info, true
}

func parseReplaceSpec(spec string, out map[string]string) {
	left, right, ok := strings.Cut(spec, "=>")
	if !ok {
		return
	}
	leftFields := strings.Fields(strings.TrimSpace(left))
	rightFields := strings.Fields(strings.TrimSpace(right))
	if len(leftFields) == 0 || len(rightFields) == 0 {
		return
	}
	oldMod := unquoteToken(leftFields[0])
	newTarget := unquoteToken(rightFields[0])
	if !strings.HasPrefix(newTarget, "./") && !strings.HasPrefix(newTarget, "../") {
		return
	}
	cleaned := path.Clean(strings.ReplaceAll(newTarget, "\\", "/"))
	if cleaned == ".." || strings.HasPrefix(cleaned, "../") {
		return
	}
	out[strings.TrimSuffix(oldMod, "/")] = cleaned
}

func unquoteToken(s string) string {
	if unq, err := strconv.Unquote(s); err == nil {
		return unq
	}
	return s
}

func resolveGoImportClosure(root string, mod goModInfo, targetDirs []string) []string {
	type queueItem struct {
		dir      string
		isTarget bool
	}
	visited := map[string]bool{}
	queue := make([]queueItem, 0, len(targetDirs))
	for _, d := range targetDirs {
		if visited[d] {
			continue
		}
		visited[d] = true
		queue = append(queue, queueItem{dir: d, isTarget: true})
	}

	fset := token.NewFileSet()
	for len(queue) > 0 {
		item := queue[0]
		queue = queue[1:]

		imports := scanDirImports(fset, root, item.dir, item.isTarget)
		for _, imp := range imports {
			relDir, ok := resolveModuleImportDir(root, mod, imp)
			if !ok || visited[relDir] {
				continue
			}
			visited[relDir] = true
			queue = append(queue, queueItem{dir: relDir, isTarget: false})
		}
	}

	out := make([]string, 0, len(visited))
	for d := range visited {
		out = append(out, d)
	}
	sort.Strings(out)
	return out
}

func scanDirImports(fset *token.FileSet, root, relDir string, includeTests bool) []string {
	absDir := root
	if relDir != "" && relDir != "." {
		absDir = filepath.Join(root, filepath.FromSlash(relDir))
	}
	entries, err := os.ReadDir(absDir)
	if err != nil {
		return nil
	}
	seen := map[string]struct{}{}
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		name := entry.Name()
		if !strings.HasSuffix(name, ".go") {
			continue
		}
		if !includeTests && strings.HasSuffix(name, "_test.go") {
			continue
		}
		fullPath := filepath.Join(absDir, name)
		af, err := parser.ParseFile(fset, fullPath, nil, parser.ImportsOnly|parser.ParseComments)
		if err != nil || af == nil {
			continue
		}
		if isIgnoredBuildFile(af) {
			continue
		}
		for _, spec := range af.Imports {
			if spec == nil || spec.Path == nil {
				continue
			}
			imp, err := strconv.Unquote(spec.Path.Value)
			if err != nil || imp == "" {
				continue
			}
			seen[imp] = struct{}{}
		}
	}
	return sortedKeys(seen)
}

func isIgnoredBuildFile(af *ast.File) bool {
	if af == nil {
		return false
	}
	for _, cg := range af.Comments {
		if cg.Pos() >= af.Package {
			continue
		}
		for _, c := range cg.List {
			text := strings.TrimSpace(c.Text)
			if !constraint.IsGoBuild(text) && !constraint.IsPlusBuild(text) {
				continue
			}
			expr, err := constraint.Parse(text)
			if err != nil {
				continue
			}
			if !expr.Eval(func(tag string) bool { return tag != "ignore" }) {
				return true
			}
		}
	}
	return false
}

func resolveModuleImportDir(root string, mod goModInfo, imp string) (string, bool) {
	if imp == "" {
		return "", false
	}
	if len(mod.localReplaces) > 0 {
		bestPrefix := ""
		bestDir := ""
		for oldMod, targetDir := range mod.localReplaces {
			if imp == oldMod || strings.HasPrefix(imp, oldMod+"/") {
				if len(oldMod) > len(bestPrefix) {
					bestPrefix = oldMod
					bestDir = targetDir
				}
			}
		}
		if bestPrefix != "" {
			sub := strings.TrimPrefix(imp, bestPrefix)
			sub = strings.TrimPrefix(sub, "/")
			rel := bestDir
			if sub != "" {
				rel = path.Join(bestDir, sub)
			}
			rel = path.Clean(rel)
			if isExistingDir(root, rel) {
				return rel, true
			}
		}
	}
	if imp == mod.modulePath {
		return ".", true
	}
	prefix := mod.modulePath + "/"
	if !strings.HasPrefix(imp, prefix) {
		return "", false
	}
	rel := path.Clean(strings.TrimPrefix(imp, prefix))
	if rel == ".." || strings.HasPrefix(rel, "../") {
		return "", false
	}
	if !isExistingDir(root, rel) {
		return "", false
	}
	return rel, true
}

func isExistingDir(root, rel string) bool {
	abs := root
	if rel != "" && rel != "." {
		abs = filepath.Join(root, filepath.FromSlash(rel))
	}
	fi, err := os.Stat(abs)
	return err == nil && fi.IsDir()
}

func pruneRedundantConeDirs(sortedDirs []string) []string {
	if len(sortedDirs) == 0 {
		return nil
	}
	out := make([]string, 0, len(sortedDirs))
	for _, d := range sortedDirs {
		d = strings.Trim(strings.TrimSpace(d), "/")
		if d == "" || d == "." {
			continue
		}
		covered := false
		for _, kept := range out {
			if d == kept || strings.HasPrefix(d, kept+"/") {
				covered = true
				break
			}
		}
		if !covered {
			out = append(out, d)
		}
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

func sortedKeys(m map[string]struct{}) []string {
	if len(m) == 0 {
		return nil
	}
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}
