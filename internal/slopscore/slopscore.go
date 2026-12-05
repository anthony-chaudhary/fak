// Package slopscore is the native Go implementation of tools/code_slop_scorecard.py
// covering duplication (via internal/clonescan), vacuous_tests, and dead_code,
// plus a slop_debt == 0 ratchet.
package slopscore

import (
	"bytes"
	"context"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/clonescan"
	"github.com/anthony-chaudhary/fak/pkg/sysproc"
)

const Schema = "fleet-code-slop-scorecard/1"

var goExcludeDirs = []string{
	".git/", ".dos/", ".worktrees/", "vendor/", "testdata/", "third_party/",
}

// KPIResult holds one scored code-slop KPI.
type KPIResult struct {
	KPI     string   `json:"kpi"`
	Score   int      `json:"score"`
	Debt    int      `json:"debt"`
	Detail  string   `json:"detail"`
	Defects []string `json:"defects"`
}

// Corpus summarizes aggregate code-slop score and debt.
type Corpus struct {
	Score     float64        `json:"score"`
	Grade     string         `json:"grade"`
	SlopDebt  int            `json:"slop_debt"`
	KPIScores map[string]int `json:"kpi_scores"`
	DebtByKPI map[string]int `json:"debt_by_kpi"`
}

// Report is the machine-readable payload matching tools/code_slop_scorecard.py --json.
type Report struct {
	Schema     string      `json:"schema"`
	OK         bool        `json:"ok"`
	Verdict    string      `json:"verdict"`
	Finding    string      `json:"finding"`
	Reason     string      `json:"reason"`
	NextAction string      `json:"next_action"`
	Workspace  string      `json:"workspace"`
	Corpus     Corpus      `json:"corpus"`
	KPIs       []KPIResult `json:"kpis"`
}

// CheckRatchet enforces the slop_debt == 0 (or <= maxDebt when > 0) ratchet.
func (r Report) CheckRatchet(maxDebt int) error {
	if maxDebt < 0 {
		maxDebt = 0
	}
	if r.Corpus.SlopDebt > maxDebt {
		return fmt.Errorf("slopscore: slop_debt=%d exceeds ratchet ceiling %d (%s)", r.Corpus.SlopDebt, maxDebt, r.Reason)
	}
	return nil
}

// Score evaluates duplication, vacuous_tests, and dead_code over git-tracked Go files in root.
func Score(ctx context.Context, root string) (Report, error) {
	absRoot, err := filepath.Abs(root)
	if err != nil {
		return Report{}, err
	}
	tracked, err := gitTrackedGoFiles(ctx, absRoot)
	if err != nil {
		return Report{}, err
	}
	prodFiles := make(map[string]string)
	testFiles := make(map[string]string)
	for _, rel := range tracked {
		b, rErr := os.ReadFile(filepath.Join(absRoot, filepath.FromSlash(rel)))
		if rErr != nil {
			continue
		}
		if strings.HasSuffix(rel, "_test.go") {
			testFiles[rel] = string(b)
		} else {
			prodFiles[rel] = string(b)
		}
	}
	return ScoreFiles(absRoot, prodFiles, testFiles), nil
}

// ScoreFiles evaluates duplication, vacuous_tests, and dead_code on an explicit
// in-memory Go corpus (used by both live repo scans and unit tests).
func ScoreFiles(workspace string, prodFiles, testFiles map[string]string) Report {
	dupKPI := scoreDuplication(prodFiles)
	vacKPI := scoreVacuousTests(testFiles)
	deadKPI := scoreDeadCode(prodFiles, testFiles)

	kpis := []KPIResult{dupKPI, vacKPI, deadKPI}
	slopDebt := dupKPI.Debt + vacKPI.Debt + deadKPI.Debt
	weighted := 0.42*float64(dupKPI.Score) + 0.35*float64(deadKPI.Score) + 0.23*float64(vacKPI.Score)
	score := math.Round(weighted*10) / 10
	grade := gradeLetter(score)

	kpiScores := map[string]int{}
	debtByKPI := map[string]int{}
	for _, k := range kpis {
		kpiScores[k.KPI] = k.Score
		debtByKPI[k.KPI] = k.Debt
	}

	ok := slopDebt == 0
	verdict, finding := "OK", "clean"
	reason := fmt.Sprintf("zero slop-debt; score %.1f/100 (grade %s)", score, grade)
	nextAction := "hold the line at slop_debt == 0"
	if !ok {
		verdict, finding = "ACTION", "code_slop"
		reason = fmt.Sprintf("%d unit(s) of slop-debt; score %.1f/100 (grade %s)", slopDebt, score, grade)
		nextAction = "retire slop-debt worst-first: de-duplicate clones, delete dead unexported symbols, add assertions to vacuous tests"
	}

	return Report{
		Schema:     Schema,
		OK:         ok,
		Verdict:    verdict,
		Finding:    finding,
		Reason:     reason,
		NextAction: nextAction,
		Workspace:  workspace,
		Corpus: Corpus{
			Score:     score,
			Grade:     grade,
			SlopDebt:  slopDebt,
			KPIScores: kpiScores,
			DebtByKPI: debtByKPI,
		},
		KPIs: kpis,
	}
}

func scoreDuplication(prodFiles map[string]string) KPIResult {
	if len(prodFiles) < 2 {
		return KPIResult{KPI: "duplication", Score: 100, Debt: 0, Detail: "0 clone group(s)", Defects: []string{}}
	}
	paths := make([]string, 0, len(prodFiles))
	for p := range prodFiles {
		paths = append(paths, p)
	}
	sort.Strings(paths)
	matchesByFile := clonescan.QueryFiles(prodFiles, paths, func(p string) (string, bool) {
		v, ok := prodFiles[p]
		return v, ok
	}, 5)
	var defects []string
	seenPairs := map[string]bool{}
	for _, p := range paths {
		for _, m := range matchesByFile[p] {
			if m.File == "" || m.File == p {
				continue
			}
			a, b := p, m.File
			if a > b {
				a, b = b, a
			}
			key := a + "|" + b
			if seenPairs[key] {
				continue
			}
			seenPairs[key] = true
			defects = append(defects, fmt.Sprintf("%s <-> %s (%d shared windows)", a, b, m.Windows))
		}
	}
	n := len(defects)
	if len(defects) > 25 {
		defects = defects[:25]
	}
	return KPIResult{
		KPI:     "duplication",
		Score:   clampScore(100 - 4*n),
		Debt:    n,
		Detail:  fmt.Sprintf("%d duplicated file pair(s)", n),
		Defects: defects,
	}
}

func scoreVacuousTests(testFiles map[string]string) KPIResult {
	var defects []string
	totalTests := 0
	paths := sortedKeys(testFiles)
	fset := token.NewFileSet()
	for _, p := range paths {
		f, err := parser.ParseFile(fset, p, testFiles[p], 0)
		if err != nil {
			continue
		}
		for _, decl := range f.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok || fn.Recv != nil || fn.Body == nil {
				continue
			}
			name := fn.Name.Name
			if !strings.HasPrefix(name, "Test") && !strings.HasPrefix(name, "Benchmark") {
				continue
			}
			if name == "TestMain" {
				continue
			}
			totalTests++
			if isVacuousTestFunc(fn) {
				pos := fset.Position(fn.Pos())
				defects = append(defects, fmt.Sprintf("%s:%d %s makes zero assertions", p, pos.Line, name))
			}
		}
	}
	n := len(defects)
	if len(defects) > 25 {
		defects = defects[:25]
	}
	return KPIResult{
		KPI:     "vacuous_tests",
		Score:   clampScore(100 - 10*n),
		Debt:    n,
		Detail:  fmt.Sprintf("%d vacuous of %d Test/Benchmark func(s)", n, totalTests),
		Defects: defects,
	}
}

func isVacuousTestFunc(fn *ast.FuncDecl) bool {
	if fn.Type.Params == nil || len(fn.Type.Params.List) == 0 {
		return false
	}
	tParam := ""
	for _, field := range fn.Type.Params.List {
		if len(field.Names) > 0 {
			tParam = field.Names[0].Name
			break
		}
	}
	if tParam == "" || tParam == "_" {
		return true
	}
	hasCall := false
	ast.Inspect(fn.Body, func(n ast.Node) bool {
		if hasCall {
			return false
		}
		call, ok := n.(*ast.CallExpr)
		if !ok {
			return true
		}
		// Any call on t/b or any helper call passing t/b or assertion package counts as non-vacuous.
		if sel, ok := call.Fun.(*ast.SelectorExpr); ok {
			if id, ok := sel.X.(*ast.Ident); ok && id.Name == tParam {
				hasCall = true
				return false
			}
		}
		for _, arg := range call.Args {
			if id, ok := arg.(*ast.Ident); ok && id.Name == tParam {
				hasCall = true
				return false
			}
		}
		return true
	})
	return !hasCall
}

func scoreDeadCode(prodFiles, testFiles map[string]string) KPIResult {
	pkgDecls := map[string]map[string]string{}
	pkgRefs := map[string]map[string]int{}

	fset := token.NewFileSet()
	for _, p := range sortedKeys(prodFiles) {
		f, err := parser.ParseFile(fset, p, prodFiles[p], 0)
		if err != nil {
			continue
		}
		pkgDir := filepath.ToSlash(filepath.Dir(p))
		if pkgDecls[pkgDir] == nil {
			pkgDecls[pkgDir] = map[string]string{}
			pkgRefs[pkgDir] = map[string]int{}
		}
		for _, decl := range f.Decls {
			switch d := decl.(type) {
			case *ast.FuncDecl:
				if d.Recv == nil && !ast.IsExported(d.Name.Name) && d.Name.Name != "init" && d.Name.Name != "main" && d.Name.Name != "_" {
					pos := fset.Position(d.Pos())
					pkgDecls[pkgDir][d.Name.Name] = fmt.Sprintf("%s:%d func %s", p, pos.Line, d.Name.Name)
				}
			case *ast.GenDecl:
				for _, spec := range d.Specs {
					switch s := spec.(type) {
					case *ast.TypeSpec:
						if !ast.IsExported(s.Name.Name) && s.Name.Name != "_" {
							pos := fset.Position(s.Pos())
							pkgDecls[pkgDir][s.Name.Name] = fmt.Sprintf("%s:%d type %s", p, pos.Line, s.Name.Name)
						}
					}
				}
			}
		}
		ast.Inspect(f, func(n ast.Node) bool {
			if id, ok := n.(*ast.Ident); ok {
				pkgRefs[pkgDir][id.Name]++
			}
			return true
		})
	}
	for _, p := range sortedKeys(testFiles) {
		f, err := parser.ParseFile(fset, p, testFiles[p], 0)
		if err != nil {
			continue
		}
		pkgDir := filepath.ToSlash(filepath.Dir(p))
		if pkgRefs[pkgDir] == nil {
			pkgRefs[pkgDir] = map[string]int{}
		}
		ast.Inspect(f, func(n ast.Node) bool {
			if id, ok := n.(*ast.Ident); ok {
				pkgRefs[pkgDir][id.Name]++
			}
			return true
		})
	}

	var defects []string
	for _, pkgDir := range sortedKeys(pkgDecls) {
		for sym, loc := range pkgDecls[pkgDir] {
			if pkgRefs[pkgDir][sym] <= 1 {
				defects = append(defects, loc)
			}
		}
	}
	sort.Strings(defects)
	n := len(defects)
	if len(defects) > 25 {
		defects = defects[:25]
	}
	return KPIResult{
		KPI:     "dead_code",
		Score:   clampScore(100 - 5*n),
		Debt:    n,
		Detail:  fmt.Sprintf("%d dead unexported symbol(s)", n),
		Defects: defects,
	}
}

func gitTrackedGoFiles(ctx context.Context, root string) ([]string, error) {
	cmd := exec.CommandContext(ctx, "git", "ls-files", "-z", "--", "*.go")
	sysproc.ConfigureBackground(cmd)
	cmd.Dir = root
	out, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("slopscore: git ls-files: %w", err)
	}
	var files []string
	for _, b := range bytes.Split(out, []byte{0}) {
		if len(b) == 0 {
			continue
		}
		p := string(b)
		excluded := false
		for _, ex := range goExcludeDirs {
			if strings.Contains(p, ex) {
				excluded = true
				break
			}
		}
		if !excluded {
			files = append(files, p)
		}
	}
	sort.Strings(files)
	return files, nil
}

func sortedKeys[V any](m map[string]V) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

func clampScore(v int) int {
	if v > 100 {
		return 100
	}
	return v
}

func gradeLetter(score float64) string {
	switch {
	case score >= 90:
		return "A"
	case score >= 80:
		return "B"
	case score >= 70:
		return "C"
	case score >= 60:
		return "D"
	default:
		return "F"
	}
}
