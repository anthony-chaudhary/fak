package workerworktree

import (
	"context"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"path"
	"path/filepath"
	"reflect"
	"sort"
	"strings"
)

func isDefaultDisambiguationReader() bool {
	if readDisambiguation == nil {
		return false
	}
	return reflect.ValueOf(readDisambiguation).Pointer() == reflect.ValueOf(readDisambiguationWitness).Pointer()
}

func reconcileHelperSplitDisambiguation(ctx context.Context, root, postTree string, before DisambiguationWitness) (string, bool) {
	if err := ctx.Err(); err != nil {
		return "", false
	}
	beforeTreeID, err := resolveDisambiguationTree(ctx, root, "HEAD")
	if err != nil {
		return "", false
	}
	postTreeID, err := resolveDisambiguationTree(ctx, root, postTree)
	if err != nil {
		return "", false
	}
	splits, err := detectSamePackageHelperSplits(ctx, root, beforeTreeID, postTreeID)
	if err != nil || len(splits) == 0 {
		return "", false
	}
	postCorpus, err := readDisambiguationCorpusInMemory(ctx, root, postTreeID)
	if err != nil {
		return "", false
	}
	inv, err := checkInvariantInMemoryWithCoalesce(ctx, postCorpus, splits, func(string) {})
	if err != nil {
		return "", false
	}
	freshNonRegress := inv.Freshness.Fresh || !before.Fresh
	clarityNonRegress := inv.CriticalClean || (!before.CriticalClean && inv.ClarityDebt <= before.ClarityDebt)
	ok := freshNonRegress && inv.SemanticValid && clarityNonRegress &&
		inv.Coverage+0.0001 >= before.Coverage &&
		inv.CoverageDebt <= before.CoverageDebt &&
		!coverageFamilyRegressed(before.FamilyCoverage, inv.FamilyCoverage)
	if !ok {
		return "", false
	}
	keys := make([]string, 0, len(splits))
	for k := range splits {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	pairs := make([]string, 0, len(keys))
	for _, k := range keys {
		pairs = append(pairs, k+"->"+splits[k])
	}
	return fmt.Sprintf("reconciled same-package helper split (%s); coalesced coverage_debt=%d (before=%d)", strings.Join(pairs, ", "), inv.CoverageDebt, before.CoverageDebt), true
}

func detectSamePackageHelperSplits(ctx context.Context, repo, beforeTreeID, postTreeID string) (map[string]string, error) {
	beforeListing, err := listDisambiguationTree(ctx, repo, beforeTreeID)
	if err != nil {
		return nil, err
	}
	postListing, err := listDisambiguationTree(ctx, repo, postTreeID)
	if err != nil {
		return nil, err
	}
	beforeEntries, err := parseDisambiguationTree(beforeListing)
	if err != nil {
		return nil, err
	}
	postEntries, err := parseDisambiguationTree(postListing)
	if err != nil {
		return nil, err
	}
	beforeGo := make(map[string]disambiguationTreeEntry)
	for _, e := range beforeEntries {
		p := strings.TrimPrefix(filepath.ToSlash(e.Path), "./")
		if isCorpusGoSource(p) {
			e.Path = p
			beforeGo[p] = e
		}
	}
	postGo := make(map[string]disambiguationTreeEntry)
	for _, e := range postEntries {
		p := strings.TrimPrefix(filepath.ToSlash(e.Path), "./")
		if isCorpusGoSource(p) {
			e.Path = p
			postGo[p] = e
		}
	}
	var added []string
	modifiedByDir := make(map[string][]string)
	for p, postEntry := range postGo {
		beforeEntry, existed := beforeGo[p]
		if !existed {
			added = append(added, p)
			continue
		}
		if beforeEntry.ObjectID != postEntry.ObjectID {
			dir := path.Dir(p)
			modifiedByDir[dir] = append(modifiedByDir[dir], p)
		}
	}
	if len(added) == 0 {
		return nil, nil
	}
	sort.Strings(added)
	for dir := range modifiedByDir {
		sort.Strings(modifiedByDir[dir])
	}

	type dirSiblingInfo struct {
		pkgName  string
		exported map[string]bool
		ok       bool
	}
	dirCache := make(map[string]dirSiblingInfo)
	loadDirInfo := func(dir string) dirSiblingInfo {
		if info, cached := dirCache[dir]; cached {
			return info
		}
		info := dirSiblingInfo{exported: make(map[string]bool)}
		fset := token.NewFileSet()
		for _, sib := range modifiedByDir[dir] {
			raw, readErr := readDisambiguationObject(ctx, repo, beforeGo[sib].ObjectID)
			if readErr != nil {
				dirCache[dir] = info
				return info
			}
			parsed, parseErr := parser.ParseFile(fset, sib, raw, 0)
			if parseErr != nil {
				dirCache[dir] = info
				return info
			}
			if info.pkgName == "" {
				info.pkgName = parsed.Name.Name
			} else if info.pkgName != parsed.Name.Name {
				dirCache[dir] = info
				return info
			}
			for k := range exportedDeclKeys(parsed) {
				info.exported[k] = true
			}
		}
		info.ok = info.pkgName != ""
		dirCache[dir] = info
		return info
	}

	splits := make(map[string]string)
	fset := token.NewFileSet()
	for _, p := range added {
		dir := path.Dir(p)
		modSiblings := modifiedByDir[dir]
		if len(modSiblings) == 0 {
			continue
		}
		parent := matchHelperSplitParent(p, modSiblings)
		if parent == "" {
			continue
		}
		sibInfo := loadDirInfo(dir)
		if !sibInfo.ok {
			continue
		}
		raw, readErr := readDisambiguationObject(ctx, repo, postGo[p].ObjectID)
		if readErr != nil {
			continue
		}
		parsed, parseErr := parser.ParseFile(fset, p, raw, 0)
		if parseErr != nil || parsed.Name.Name != sibInfo.pkgName {
			continue
		}
		introducesNewExport := false
		for k := range exportedDeclKeys(parsed) {
			if !sibInfo.exported[k] {
				introducesNewExport = true
				break
			}
		}
		if introducesNewExport {
			continue
		}
		splits[p] = parent
	}
	return splits, nil
}

func isCorpusGoSource(p string) bool {
	if (!strings.HasPrefix(p, "internal/") && !strings.HasPrefix(p, "cmd/")) || disambiguationHasSkipPart(p) {
		return false
	}
	return strings.HasSuffix(p, ".go") && !strings.HasSuffix(p, "_test.go")
}

func matchHelperSplitParent(addedPath string, modSiblings []string) string {
	addedBase := path.Base(addedPath)
	bestParent := ""
	bestStemLen := -1
	for _, sib := range modSiblings {
		sibBase := path.Base(sib)
		stem := strings.TrimSuffix(sibBase, ".go")
		if stem != "" && strings.HasPrefix(addedBase, stem+"_") && len(stem) > bestStemLen {
			bestParent = sib
			bestStemLen = len(stem)
		}
	}
	if bestParent != "" {
		return bestParent
	}
	if isHelperFileName(addedBase) && len(modSiblings) > 0 {
		return modSiblings[0]
	}
	return ""
}

func isHelperFileName(base string) bool {
	switch base {
	case "helpers.go", "helper.go", "util.go", "utils.go":
		return true
	}
	return strings.HasSuffix(base, "_helpers.go") ||
		strings.HasSuffix(base, "_helper.go") ||
		strings.HasSuffix(base, "_util.go") ||
		strings.HasSuffix(base, "_utils.go")
}

func exportedDeclKeys(file *ast.File) map[string]bool {
	out := make(map[string]bool)
	for _, decl := range file.Decls {
		switch d := decl.(type) {
		case *ast.FuncDecl:
			if !ast.IsExported(d.Name.Name) {
				continue
			}
			if d.Recv == nil || len(d.Recv.List) == 0 {
				out["func:"+d.Name.Name] = true
			} else {
				out["method:"+receiverTypeName(d.Recv.List[0].Type)+"."+d.Name.Name] = true
			}
		case *ast.GenDecl:
			for _, spec := range d.Specs {
				switch s := spec.(type) {
				case *ast.TypeSpec:
					if ast.IsExported(s.Name.Name) {
						out["type:"+s.Name.Name] = true
					}
				case *ast.ValueSpec:
					for _, ident := range s.Names {
						if ast.IsExported(ident.Name) {
							out["val:"+ident.Name] = true
						}
					}
				}
			}
		}
	}
	return out
}

func receiverTypeName(expr ast.Expr) string {
	for {
		switch e := expr.(type) {
		case *ast.StarExpr:
			expr = e.X
		case *ast.IndexExpr:
			expr = e.X
		case *ast.IndexListExpr:
			expr = e.X
		case *ast.Ident:
			return e.Name
		default:
			return ""
		}
	}
}
