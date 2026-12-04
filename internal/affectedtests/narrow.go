package affectedtests

import (
	"bufio"
	"bytes"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"path"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

type SourceFile struct {
	RelPath string
	Src     []byte
}

type NarrowResult struct {
	RunRegex       string
	MatchedTests   []string
	TotalTests     int
	FallbackReason string
}

func (n NarrowResult) Narrowed() bool {
	return n.RunRegex != "" && n.FallbackReason == ""
}

type ExecutionStep struct {
	Pkg            string
	RunRegex       string
	EstimatedTests int
	Narrowed       bool
	FallbackReason string
}

type ExecutionBatch struct {
	RunRegex string
	Packages []string
}

func ParseUnifiedDiffLines(diff []byte) map[string]map[int]bool {
	res := make(map[string]map[int]bool)
	var curFile string
	sc := bufio.NewScanner(bytes.NewReader(diff))
	for sc.Scan() {
		line := sc.Text()
		if strings.HasPrefix(line, "+++ b/") {
			curFile = strings.TrimPrefix(line, "+++ b/")
			curFile = strings.TrimSpace(strings.ReplaceAll(curFile, "\\", "/"))
			if _, ok := res[curFile]; !ok {
				res[curFile] = make(map[int]bool)
			}
			continue
		}
		if line == "+++ /dev/null" {
			curFile = ""
			continue
		}
		if curFile != "" && strings.HasPrefix(line, "@@ ") {
			start, count, ok := parseHunkNewRange(line)
			if !ok {
				continue
			}
			if count == 0 {
				if start <= 0 {
					start = 1
				}
				res[curFile][start] = true
				continue
			}
			for i := 0; i < count; i++ {
				res[curFile][start+i] = true
			}
		}
	}
	return res
}

func parseHunkNewRange(header string) (int, int, bool) {
	plusIdx := strings.Index(header, "+")
	if plusIdx < 0 {
		return 0, 0, false
	}
	rest := header[plusIdx+1:]
	if endIdx := strings.IndexAny(rest, " @"); endIdx >= 0 {
		rest = rest[:endIdx]
	}
	if comma := strings.IndexByte(rest, ','); comma >= 0 {
		start, err1 := strconv.Atoi(rest[:comma])
		count, err2 := strconv.Atoi(rest[comma+1:])
		if err1 != nil || err2 != nil {
			return 0, 0, false
		}
		return start, count, true
	}
	start, err := strconv.Atoi(rest)
	if err != nil {
		return 0, 0, false
	}
	return start, 1, true
}

func NarrowPackage(pkgDir string, files []SourceFile, changedFiles []string, diffByFile map[string]map[int]bool) NarrowResult {
	normPkg := normalizeDir(pkgDir)

	var pkgChanged []string
	for _, f := range normalizePaths(changedFiles) {
		if fileInDir(normPkg, f) {
			pkgChanged = append(pkgChanged, f)
		}
	}
	if len(pkgChanged) == 0 {
		return NarrowResult{FallbackReason: "no changed files inside package"}
	}
	for _, f := range pkgChanged {
		if !strings.HasSuffix(f, ".go") {
			return NarrowResult{FallbackReason: "non-Go file changed: " + f}
		}
		if len(diffByFile[f]) == 0 {
			return NarrowResult{FallbackReason: "no diff hunks available for " + f}
		}
	}

	type parsedFile struct {
		rel    string
		isTest bool
		fset   *token.FileSet
		ast    *ast.File
	}
	var parsed []parsedFile
	parsedByRel := make(map[string]parsedFile, len(files))

	for _, sf := range files {
		rel := normalizeRelPath(sf.RelPath)
		if rel == "" || !strings.HasSuffix(rel, ".go") || !fileInDir(normPkg, rel) {
			continue
		}
		fset := token.NewFileSet()
		af, perr := parser.ParseFile(fset, rel, sf.Src, parser.SkipObjectResolution)
		if perr != nil {
			return NarrowResult{FallbackReason: fmt.Sprintf("parse %s: %v", rel, perr)}
		}
		pf := parsedFile{
			rel:    rel,
			isTest: strings.HasSuffix(path.Base(rel), "_test.go"),
			fset:   fset,
			ast:    af,
		}
		parsed = append(parsed, pf)
		parsedByRel[rel] = pf
	}

	affectedSymbols := make(map[string]bool)
	directlyChangedTests := make(map[string]bool)

	for _, rel := range pkgChanged {
		pf, ok := parsedByRel[rel]
		if !ok {
			return NarrowResult{FallbackReason: "changed file missing from package sources: " + rel}
		}
		if reason := collectChangedSymbols(pf.fset, pf.ast, pf.isTest, diffByFile[rel], affectedSymbols, directlyChangedTests); reason != "" {
			return NarrowResult{FallbackReason: reason}
		}
	}

	type funcEntry struct {
		name   string
		isTest bool
		refs   map[string]bool
	}
	var prodFuncs []funcEntry
	var testFuncs []funcEntry
	var allTests []string

	for _, pf := range parsed {
		for _, d := range pf.ast.Decls {
			fd, ok := d.(*ast.FuncDecl)
			if !ok {
				continue
			}
			entry := funcEntry{
				name:   fd.Name.Name,
				isTest: pf.isTest && fd.Recv == nil && isTestFunc(fd),
				refs:   collectFuncRefs(fd),
			}
			if pf.isTest {
				testFuncs = append(testFuncs, entry)
				if entry.isTest {
					allTests = append(allTests, fd.Name.Name)
				}
			} else {
				prodFuncs = append(prodFuncs, entry)
			}
		}
	}

	if len(allTests) == 0 {
		return NarrowResult{FallbackReason: "no Test* functions in package"}
	}

	changed := true
	for changed {
		changed = false
		for _, pf := range prodFuncs {
			if affectedSymbols[pf.name] {
				continue
			}
			if refsAny(pf.refs, affectedSymbols) {
				affectedSymbols[pf.name] = true
				changed = true
			}
		}
	}

	affectedTestSymbols := make(map[string]bool, len(directlyChangedTests))
	for name := range directlyChangedTests {
		affectedTestSymbols[name] = true
	}
	changed = true
	for changed {
		changed = false
		for _, tf := range testFuncs {
			if affectedTestSymbols[tf.name] {
				continue
			}
			if refsAny(tf.refs, affectedSymbols) || refsAny(tf.refs, affectedTestSymbols) {
				affectedTestSymbols[tf.name] = true
				changed = true
			}
		}
	}

	matchedSet := make(map[string]bool)
	for _, tf := range testFuncs {
		if !tf.isTest {
			continue
		}
		if directlyChangedTests[tf.name] || affectedTestSymbols[tf.name] || refsAny(tf.refs, affectedSymbols) {
			matchedSet[tf.name] = true
		}
	}

	if len(matchedSet) == 0 {
		return NarrowResult{
			TotalTests:     len(allTests),
			FallbackReason: "no tests reference changed symbols",
		}
	}

	matched := make([]string, 0, len(matchedSet))
	for name := range matchedSet {
		matched = append(matched, name)
	}
	sort.Strings(matched)

	if len(matched) == len(allTests) {
		return NarrowResult{
			MatchedTests: matched,
			TotalTests:   len(allTests),
		}
	}

	return NarrowResult{
		RunRegex:     buildRunRegex(matched),
		MatchedTests: matched,
		TotalTests:   len(allTests),
	}
}

func PlanExecution(pkgs []string, narrowed map[string]NarrowResult) []ExecutionStep {
	steps := make([]ExecutionStep, 0, len(pkgs))
	for _, p := range pkgs {
		nr := narrowed[p]
		isNarrowed := nr.Narrowed()
		est := 0
		if isNarrowed {
			est = len(nr.MatchedTests)
		}
		steps = append(steps, ExecutionStep{
			Pkg:            p,
			RunRegex:       nr.RunRegex,
			EstimatedTests: est,
			Narrowed:       isNarrowed,
			FallbackReason: nr.FallbackReason,
		})
	}
	sort.Slice(steps, func(i, j int) bool {
		if steps[i].Narrowed != steps[j].Narrowed {
			return steps[i].Narrowed
		}
		if steps[i].EstimatedTests != steps[j].EstimatedTests {
			return steps[i].EstimatedTests < steps[j].EstimatedTests
		}
		return steps[i].Pkg < steps[j].Pkg
	})
	return steps
}

func GroupExecutionBatches(steps []ExecutionStep) []ExecutionBatch {
	var batches []ExecutionBatch
	for _, st := range steps {
		if st.RunRegex == "" && len(batches) > 0 {
			last := &batches[len(batches)-1]
			if last.RunRegex == "" {
				last.Packages = append(last.Packages, st.Pkg)
				continue
			}
		}
		batches = append(batches, ExecutionBatch{
			RunRegex: st.RunRegex,
			Packages: []string{st.Pkg},
		})
	}
	return batches
}

func collectChangedSymbols(
	fset *token.FileSet,
	af *ast.File,
	isTest bool,
	lines map[int]bool,
	affectedSymbols map[string]bool,
	directlyChangedTests map[string]bool,
) string {
	for ln := range lines {
		matchedDecl := false
		for _, d := range af.Decls {
			start := fset.Position(d.Pos()).Line
			end := fset.Position(d.End()).Line
			if ln < start || ln > end {
				continue
			}
			matchedDecl = true
			switch decl := d.(type) {
			case *ast.GenDecl:
				switch decl.Tok {
				case token.TYPE:
					return "type/interface declaration changed"
				case token.VAR, token.CONST:
					return "package global changed"
				case token.IMPORT:
					return "import declaration changed"
				default:
					return "top-level declaration changed"
				}
			case *ast.FuncDecl:
				if decl.Recv == nil && decl.Name.Name == "init" {
					return "init() changed"
				}
				if isTest && decl.Recv == nil && decl.Name.Name == "TestMain" {
					return "TestMain changed"
				}
				if isTest && decl.Recv == nil && isTestFunc(decl) {
					directlyChangedTests[decl.Name.Name] = true
				} else {
					affectedSymbols[decl.Name.Name] = true
					if recv := receiverTypeName(decl.Recv); recv != "" {
						affectedSymbols[recv] = true
					}
				}
			default:
				return "non-function top-level declaration changed"
			}
			break
		}
		if !matchedDecl {
			return "file header or top-level code outside declarations changed"
		}
	}
	return ""
}

func isTestFunc(fd *ast.FuncDecl) bool {
	n := fd.Name.Name
	if !strings.HasPrefix(n, "Test") || n == "TestMain" {
		return false
	}
	if len(n) > 4 && n[4] >= 'a' && n[4] <= 'z' {
		return false
	}
	ps := fd.Type.Params
	if ps == nil || len(ps.List) != 1 {
		return false
	}
	st, ok := ps.List[0].Type.(*ast.StarExpr)
	if !ok {
		return false
	}
	sel, ok := st.X.(*ast.SelectorExpr)
	if !ok {
		return false
	}
	pkg, ok := sel.X.(*ast.Ident)
	return ok && pkg.Name == "testing" && sel.Sel.Name == "T"
}

func receiverTypeName(recv *ast.FieldList) string {
	if recv == nil || len(recv.List) == 0 {
		return ""
	}
	expr := recv.List[0].Type
	if star, ok := expr.(*ast.StarExpr); ok {
		expr = star.X
	}
	if idx, ok := expr.(*ast.IndexExpr); ok {
		expr = idx.X
	}
	if idxList, ok := expr.(*ast.IndexListExpr); ok {
		expr = idxList.X
	}
	if id, ok := expr.(*ast.Ident); ok {
		return id.Name
	}
	return ""
}

func collectFuncRefs(fd *ast.FuncDecl) map[string]bool {
	refs := make(map[string]bool)
	ast.Inspect(fd, func(n ast.Node) bool {
		if id, ok := n.(*ast.Ident); ok {
			refs[id.Name] = true
		}
		return true
	})
	return refs
}

func refsAny(refs, targets map[string]bool) bool {
	for k := range targets {
		if refs[k] {
			return true
		}
	}
	return false
}

func buildRunRegex(tests []string) string {
	quoted := make([]string, len(tests))
	for i, t := range tests {
		quoted[i] = regexp.QuoteMeta(t)
	}
	if len(quoted) == 1 {
		return "^" + quoted[0] + "$"
	}
	return "^(" + strings.Join(quoted, "|") + ")$"
}

func normalizeDir(dir string) string {
	d := strings.TrimPrefix(path.Clean(strings.ReplaceAll(strings.TrimSpace(dir), "\\", "/")), "./")
	if d == "" {
		return "."
	}
	return d
}

func normalizeRelPath(p string) string {
	p = strings.ReplaceAll(strings.TrimSpace(p), "\\", "/")
	p = strings.TrimPrefix(p, "./")
	p = strings.TrimSuffix(p, "/")
	if p == "" || p == "." {
		return ""
	}
	return path.Clean(p)
}

func normalizePaths(in []string) []string {
	set := make(map[string]bool, len(in))
	for _, p := range in {
		if norm := normalizeRelPath(p); norm != "" {
			set[norm] = true
		}
	}
	out := make([]string, 0, len(set))
	for p := range set {
		out = append(out, p)
	}
	sort.Strings(out)
	return out
}

func fileInDir(dir, file string) bool {
	dir = normalizeDir(dir)
	parent := path.Dir(file)
	if dir == "." {
		return parent == "."
	}
	return parent == dir
}
