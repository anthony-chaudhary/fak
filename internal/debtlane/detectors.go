package debtlane

import (
	"bufio"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

// UnitDetectorResult holds all detected findings and evaluated dimensions for a unit of work.
type UnitDetectorResult struct {
	Lane       string
	UnitOfWork string
	Surface    SurfaceClass
	Findings   []FindingProvenance
	Dimensions []DetectorDimension
}

// InspectUnitDetectors runs all 15 detector dimensions on a unit of work.
func InspectUnitDetectors(lane *DebtLane, unitAbsDir string, compRoots ...string) []FindingProvenance {
	if lane == nil {
		return nil
	}

	surface := classifySurface(lane.UnitOfWork)
	var findings []FindingProvenance

	// 1. Headline 5 dimensions
	if !lane.Evidence.HasTests {
		sev := "warning"
		if lane.Criticality == CriticalityCore {
			sev = "critical"
		}
		findings = append(findings, FindingProvenance{
			Dimension: string(DimTestStatus),
			Surface:   string(surface),
			Lane:      lane.Lane,
			Path:      lane.UnitOfWork,
			Severity:  sev,
			Message:   "missing unit tests: no passing *_test.go found",
		})
	}

	if lane.Evidence.ExcessComments {
		findings = append(findings, FindingProvenance{
			Dimension: string(DimCommentHygiene),
			Surface:   string(surface),
			Lane:      lane.Lane,
			Path:      lane.UnitOfWork,
			Severity:  "warning",
			Message:   fmt.Sprintf("excess comment bloat or formulaic comment gaming (%.1f%% comments)", lane.Evidence.CommentRatio*100),
		})
	}

	if !lane.Evidence.Integrated {
		findings = append(findings, FindingProvenance{
			Dimension: string(DimWiringStatus),
			Surface:   string(surface),
			Lane:      lane.Lane,
			Path:      lane.UnitOfWork,
			Severity:  "warning",
			Message:   "disconnected wiring: unreachable from production command graph",
		})
	}

	if !lane.Evidence.Dogfooded && (lane.Criticality == CriticalityCore || lane.Criticality == CriticalityEnabling) {
		sev := "warning"
		if lane.Criticality == CriticalityCore {
			sev = "critical"
		}
		findings = append(findings, FindingProvenance{
			Dimension: string(DimProofStatus),
			Surface:   string(surface),
			Lane:      lane.Lane,
			Path:      lane.UnitOfWork,
			Severity:  sev,
			Message:   "unproven runtime: missing real execution proof or dogfooding receipt in runtime-proofs.json",
		})
	}

	if !lane.Evidence.Benchmarked && (lane.Criticality == CriticalityCore || lane.Criticality == CriticalityEnabling) {
		sev := "warning"
		if lane.Criticality == CriticalityCore {
			sev = "critical"
		}
		findings = append(findings, FindingProvenance{
			Dimension: string(DimBenchmarkStatus),
			Surface:   string(surface),
			Lane:      lane.Lane,
			Path:      lane.UnitOfWork,
			Severity:  sev,
			Message:   "unmeasured performance: missing substantive benchmark function or authority entry",
		})
	}

	// 6. Modularity deficit
	if lane.Evidence.ModularityDeficit {
		msg := "modularity deficit: monolithic god-files (>1500 lines) or god-functions (>200 lines)"
		if len(lane.Evidence.ModularityIssues) > 0 {
			msg = strings.Join(lane.Evidence.ModularityIssues, "; ")
		}
		findings = append(findings, FindingProvenance{
			Dimension: string(DimModularityDeficit),
			Surface:   string(surface),
			Lane:      lane.Lane,
			Path:      lane.UnitOfWork,
			Severity:  "critical",
			Message:   msg,
		})
	}

	// 7. Model coupling
	if lane.Evidence.HasModelHardcoding {
		findings = append(findings, FindingProvenance{
			Dimension: string(DimModelCoupling),
			Surface:   string(surface),
			Lane:      lane.Lane,
			Path:      lane.UnitOfWork,
			Severity:  "warning",
			Message:   "model coupling: hardcoded model family tokens outside model/ or hfhub/ packages",
		})
	}

	// 8. Blast radius
	if lane.Evidence.DependentsCount > 25 {
		findings = append(findings, FindingProvenance{
			Dimension: string(DimBlastRadius),
			Surface:   string(surface),
			Lane:      lane.Lane,
			Path:      lane.UnitOfWork,
			Severity:  "warning",
			Message:   fmt.Sprintf("high blast radius: %d inbound dependents require strict API stability", lane.Evidence.DependentsCount),
		})
	}

	// 9-15: AST-grounded inspections for Go files
	if unitAbsDir != "" {
		astFindings := inspectGoPackageEvidence(lane, unitAbsDir, surface)
		findings = append(findings, astFindings...)
	}

	// Non-Go surface-appropriate checks
	if surface == SurfaceSkills && unitAbsDir != "" {
		skillFindings := inspectSkillSurface(lane, unitAbsDir)
		findings = append(findings, skillFindings...)
	} else if surface == SurfaceWorkflows && unitAbsDir != "" {
		workflowFindings := inspectWorkflowSurface(lane, unitAbsDir)
		findings = append(findings, workflowFindings...)
	} else if surface == SurfaceDocs && unitAbsDir != "" {
		docFindings := inspectDocSurface(lane, unitAbsDir)
		findings = append(findings, docFindings...)
	}

	return findings
}

func inspectGoASTDetectors(lane *DebtLane, unitDir string, surface SurfaceClass) []FindingProvenance {
	var findings []FindingProvenance
	fset := token.NewFileSet()

	if info, err := os.Stat(unitDir); err != nil || !info.IsDir() {
		return findings
	}

	type unitGoFile struct {
		absPath   string
		relToUnit string
		relPath   string
		baseName  string
		content   []byte
	}
	var goFiles []unitGoFile
	_ = filepath.WalkDir(unitDir, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return nil
		}
		if d.IsDir() {
			if path != unitDir && shouldSkipDir(d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(d.Name(), ".go") {
			return nil
		}
		content, readErr := os.ReadFile(path)
		if readErr != nil {
			return nil
		}
		if isGeneratedArtifact(path, content) {
			return nil
		}
		relToUnit, relErr := filepath.Rel(unitDir, path)
		if relErr != nil {
			relToUnit = d.Name()
		}
		goFiles = append(goFiles, unitGoFile{
			absPath:   path,
			relToUnit: relToUnit,
			relPath:   filepath.Join(lane.UnitOfWork, relToUnit),
			baseName:  d.Name(),
			content:   content,
		})
		return nil
	})

	hasFuzzOrRace := false
	isProtocolOrConcurrency := strings.Contains(lane.Lane, "gateway") ||
		strings.Contains(lane.Lane, "engine") ||
		strings.Contains(lane.Lane, "sched") ||
		strings.Contains(lane.Lane, "sync") ||
		strings.Contains(lane.Lane, "protocol") ||
		strings.Contains(lane.Lane, "ctxmmu")

	localTestHelpers := make(map[string]bool)
	testFiles := make(map[string]*ast.File)
	testParseErrs := make(map[string]error)
	for _, gf := range goFiles {
		if !strings.HasSuffix(gf.baseName, "_test.go") {
			continue
		}
		fileNode, err := parser.ParseFile(fset, gf.absPath, gf.content, parser.ParseComments)
		if err != nil {
			testParseErrs[gf.relToUnit] = err
			continue
		}
		testFiles[gf.relToUnit] = fileNode
		for _, decl := range fileNode.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok || fn.Body == nil {
				continue
			}
			if !isTestFunctionName(fn.Name.Name) && !strings.HasPrefix(fn.Name.Name, "Benchmark") && !strings.HasPrefix(fn.Name.Name, "Fuzz") {
				if hasTestingTParam(fn) && classifyTestAssertions(fn.Body, nil) == proofConfirmed {
					localTestHelpers[fn.Name.Name] = true
				}
			}
		}
	}
	for _, fileNode := range testFiles {
		for _, decl := range fileNode.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok || fn.Body == nil {
				continue
			}
			if !isTestFunctionName(fn.Name.Name) && !strings.HasPrefix(fn.Name.Name, "Benchmark") && !strings.HasPrefix(fn.Name.Name, "Fuzz") {
				if hasTestingTParam(fn) && classifyTestAssertions(fn.Body, localTestHelpers) == proofConfirmed {
					localTestHelpers[fn.Name.Name] = true
				}
			}
		}
	}

	for _, gf := range goFiles {
		relPath := gf.relPath

		if strings.Contains(gf.baseName, "fuzz") || strings.Contains(gf.baseName, "race") {
			hasFuzzOrRace = true
		}

		if strings.HasSuffix(gf.baseName, "_test.go") {
			if parseErr, failed := testParseErrs[gf.relToUnit]; failed {
				findings = append(findings, FindingProvenance{
					Dimension: string(DimCoverageDebt),
					Surface:   string(surface),
					Lane:      lane.Lane,
					Path:      filepath.ToSlash(relPath),
					Severity:  "warning",
					Message:   fmt.Sprintf("unparseable Go file: %v", parseErr),
				})
				continue
			}
			fileNode := testFiles[gf.relToUnit]
			if fileNode == nil {
				continue
			}
			for _, decl := range fileNode.Decls {
				fn, ok := decl.(*ast.FuncDecl)
				if !ok || fn.Body == nil {
					continue
				}
				if strings.HasPrefix(fn.Name.Name, "Fuzz") {
					hasFuzzOrRace = true
				}
				if strings.HasPrefix(fn.Name.Name, "Benchmark") {
					if finding := inspectBenchmarkGate(lane, fn, fileNode, fset, relPath, surface); finding != nil {
						findings = append(findings, *finding)
					}
				}
				if isTestFunctionName(fn.Name.Name) {
					proof := classifyTestAssertions(fn.Body, localTestHelpers)
					if proof != proofConfirmed {
						startPos := fset.Position(fn.Pos())
						endPos := fset.Position(fn.End())
						span := fmt.Sprintf("%s:%d:%d-%d:%d", filepath.ToSlash(relPath), startPos.Line, startPos.Column, endPos.Line, endPos.Column)
						msg := fmt.Sprintf("thin test hazard: function %s (%s) contains zero assertions", fn.Name.Name, span)
						sev := "warning"
						if proof == proofUnknown {
							msg = fmt.Sprintf("thin test hazard: function %s (%s) assertion proof is unknown (ambiguous)", fn.Name.Name, span)
							sev = "info"
						}
						findings = append(findings, FindingProvenance{
							Dimension: string(DimThinTests),
							Surface:   string(surface),
							Lane:      lane.Lane,
							Path:      filepath.ToSlash(relPath),
							Severity:  sev,
							Message:   msg,
						})
					}
				}
			}
			continue
		}

		fileNode, err := parser.ParseFile(fset, gf.absPath, gf.content, parser.ParseComments)
		if err != nil {
			findings = append(findings, FindingProvenance{
				Dimension: string(DimCoverageDebt),
				Surface:   string(surface),
				Lane:      lane.Lane,
				Path:      filepath.ToSlash(relPath),
				Severity:  "warning",
				Message:   fmt.Sprintf("unparseable Go file: %v", err),
			})
			continue
		}

		// 10. Stub debt detection: TODO/FIXME/unimplemented panics
		stubFindings := inspectStubDebt(fset, fileNode, relPath, lane, surface)
		findings = append(findings, stubFindings...)

		// 17. Mock hazard detection: mock/fake structs and stub panics
		mockFindings := inspectMockHazards(fset, fileNode, relPath, lane, surface)
		findings = append(findings, mockFindings...)

		// 12. Unsafe usage in non-core
		if lane.Criticality != CriticalityCore && lane.Criticality != CriticalityEnabling {
			for _, imp := range fileNode.Imports {
				if imp.Path != nil && imp.Path.Value == `"unsafe"` {
					findings = append(findings, FindingProvenance{
						Dimension: string(DimUnsafeUsage),
						Surface:   string(surface),
						Lane:      lane.Lane,
						Path:      relPath,
						Severity:  "warning",
						Message:   "unsafe usage: importing package unsafe in peripheral/stewardship unit",
					})
					break
				}
			}
		}

		// 13. Subprocess execution in internal libraries
		if surface == SurfaceInternal || surface == SurfacePkg {
			for _, imp := range fileNode.Imports {
				if imp.Path != nil && imp.Path.Value == `"os/exec"` {
					// Allowed in driver/daemon packages, flagged in pure algorithmic/compute leaves
					if !strings.Contains(lane.Lane, "dispatch") && !strings.Contains(lane.Lane, "process") &&
						!strings.Contains(lane.Lane, "flow") && !strings.Contains(lane.Lane, "bridge") {
						findings = append(findings, FindingProvenance{
							Dimension: string(DimSubprocessExec),
							Surface:   string(surface),
							Lane:      lane.Lane,
							Path:      relPath,
							Severity:  "info",
							Message:   "subprocess execution: os/exec imported in library leaf; prefer native Go abstractions",
						})
					}
					break
				}
			}
		}
	}

	// 11. Undocumented exported contracts
	if lane.Evidence.ExportedSymbols > 5 && lane.Evidence.DocumentedExports == 0 {
		findings = append(findings, FindingProvenance{
			Dimension: string(DimUndocumentedExports),
			Surface:   string(surface),
			Lane:      lane.Lane,
			Path:      lane.UnitOfWork,
			Severity:  "info",
			Message:   fmt.Sprintf("undocumented exports: %d exported symbol(s) lack godoc documentation", lane.Evidence.ExportedSymbols),
		})
	}

	// 14. Race/Fuzz status for concurrency/protocol leaves
	if isProtocolOrConcurrency && !hasFuzzOrRace && lane.Evidence.HasTests {
		findings = append(findings, FindingProvenance{
			Dimension: string(DimRaceFuzzStatus),
			Surface:   string(surface),
			Lane:      lane.Lane,
			Path:      lane.UnitOfWork,
			Severity:  "info",
			Message:   "race/fuzz gap: protocol or concurrency-critical package lacks fuzz or dedicated race tests",
		})
	}

	// 15. Stale or missing performance proof
	if (lane.Criticality == CriticalityCore || lane.Criticality == CriticalityEnabling) &&
		lane.Evidence.Integrated && !lane.Evidence.Benchmarked && !lane.Evidence.Dogfooded {
		findings = append(findings, FindingProvenance{
			Dimension: string(DimStalePerfProof),
			Surface:   string(surface),
			Lane:      lane.Lane,
			Path:      lane.UnitOfWork,
			Severity:  "critical",
			Message:   "stale performance proof: core/enabling unit missing from both benchmark authority and runtime proofs",
		})
	}

	// 16. Hot-path performance debt on critical paths (#12363)
	hotFindings := InspectHotPathDebt(lane, unitDir, surface)
	findings = append(findings, hotFindings...)

	return findings
}

type testAssertionProof int

const (
	proofNone testAssertionProof = iota
	proofUnknown
	proofConfirmed
)

func isTestFunctionName(name string) bool {
	if !strings.HasPrefix(name, "Test") || name == "TestMain" || name == "TestHelperProcess" {
		return false
	}
	if len(name) > 4 && name[4] >= 'a' && name[4] <= 'z' {
		return false
	}
	return true
}

func hasTestingTParam(fn *ast.FuncDecl) bool {
	if fn == nil || fn.Type == nil || fn.Type.Params == nil {
		return false
	}
	for _, field := range fn.Type.Params.List {
		if isTestingTExpr(field.Type) {
			return true
		}
	}
	return false
}

func isTestingTExpr(expr ast.Expr) bool {
	if star, ok := expr.(*ast.StarExpr); ok {
		if sel, ok := star.X.(*ast.SelectorExpr); ok {
			if id, ok := sel.X.(*ast.Ident); ok {
				return id.Name == "testing" && (sel.Sel.Name == "T" || sel.Sel.Name == "B" || sel.Sel.Name == "TB")
			}
		}
	}
	if sel, ok := expr.(*ast.SelectorExpr); ok {
		if id, ok := sel.X.(*ast.Ident); ok {
			return id.Name == "testing" && (sel.Sel.Name == "TB" || sel.Sel.Name == "T" || sel.Sel.Name == "B")
		}
	}
	return false
}

var failureMethods = map[string]bool{
	"Error":   true,
	"Errorf":  true,
	"Fatal":   true,
	"Fatalf":  true,
	"Fail":    true,
	"FailNow": true,
	"Skip":    true,
	"Skipf":   true,
	"SkipNow": true,
	"Helper":  true,
}

var assertionMethods = map[string]bool{
	"Equal":          true,
	"NotEqual":       true,
	"True":           true,
	"False":          true,
	"Nil":            true,
	"NotNil":         true,
	"NoError":        true,
	"Error":          true,
	"Contains":       true,
	"NotContains":    true,
	"Empty":          true,
	"NotEmpty":       true,
	"Len":            true,
	"Zero":           true,
	"NotZero":        true,
	"EqualValues":    true,
	"Same":           true,
	"NotSame":        true,
	"Match":          true,
	"Panics":         true,
	"NotPanics":      true,
	"Regexp":         true,
	"Subset":         true,
	"NotSubset":      true,
	"Greater":        true,
	"Less":           true,
	"GreaterOrEqual": true,
	"LessOrEqual":    true,
	"ElementsMatch":  true,
	"Condition":      true,
	"InDelta":        true,
	"InEpsilon":      true,
	"IsType":         true,
	"JSONEq":         true,
	"YAMLEq":         true,
}

func isAssertionFuncName(name string) bool {
	lower := strings.ToLower(name)
	return strings.HasPrefix(lower, "assert") ||
		strings.HasPrefix(lower, "check") ||
		strings.HasPrefix(lower, "verify") ||
		strings.HasPrefix(lower, "require") ||
		strings.HasPrefix(lower, "expect") ||
		strings.HasPrefix(lower, "must")
}

func getCallName(fun ast.Expr) string {
	switch f := fun.(type) {
	case *ast.Ident:
		return f.Name
	case *ast.SelectorExpr:
		return f.Sel.Name
	}
	return ""
}

func classifyTestAssertions(body *ast.BlockStmt, localHelpers map[string]bool) testAssertionProof {
	if body == nil || len(body.List) == 0 {
		return proofNone
	}
	proof := proofNone
	ast.Inspect(body, func(n ast.Node) bool {
		if proof == proofConfirmed {
			return false
		}
		call, ok := n.(*ast.CallExpr)
		if !ok {
			return true
		}
		switch fun := call.Fun.(type) {
		case *ast.SelectorExpr:
			name := fun.Sel.Name
			if failureMethods[name] || assertionMethods[name] {
				proof = proofConfirmed
				return false
			}
			if localHelpers != nil && localHelpers[name] {
				proof = proofConfirmed
				return false
			}
			if isAssertionFuncName(name) {
				proof = proofConfirmed
				return false
			}
		case *ast.Ident:
			if fun.Name == "panic" {
				proof = proofConfirmed
				return false
			}
			if localHelpers != nil && localHelpers[fun.Name] {
				proof = proofConfirmed
				return false
			}
			if isAssertionFuncName(fun.Name) {
				proof = proofConfirmed
				return false
			}
		}
		for _, arg := range call.Args {
			if id, ok := arg.(*ast.Ident); ok {
				if id.Name == "t" || id.Name == "b" || id.Name == "tb" {
					callName := getCallName(call.Fun)
					if isAssertionFuncName(callName) || (localHelpers != nil && localHelpers[callName]) {
						proof = proofConfirmed
						return false
					}
					if proof == proofNone {
						proof = proofUnknown
					}
				}
			}
		}
		return true
	})
	return proof
}

func hasTestAssertions(body *ast.BlockStmt) bool {
	return classifyTestAssertions(body, nil) == proofConfirmed
}

var stubCommentRegex = regexp.MustCompile(`\b(TODO|FIXME|XXX)\b`)

func isGeneratedASTFile(fileNode *ast.File) bool {
	if fileNode == nil {
		return false
	}
	var b strings.Builder
	for _, cg := range fileNode.Comments {
		b.WriteString(cg.Text())
		b.WriteByte('\n')
		for _, c := range cg.List {
			b.WriteString(c.Text)
			b.WriteByte('\n')
		}
	}
	all := b.String()
	return strings.Contains(all, "DO NOT EDIT") && (strings.Contains(all, "Code generated") || strings.Contains(all, "GENERATED"))
}

type scopeInfo struct {
	symbol    string
	startLine int
	endLine   int
}

func formatReceiver(recv *ast.FieldList) string {
	if recv == nil || len(recv.List) == 0 {
		return ""
	}
	switch t := recv.List[0].Type.(type) {
	case *ast.StarExpr:
		if id, ok := t.X.(*ast.Ident); ok {
			return "(*" + id.Name + ")"
		}
	case *ast.Ident:
		return t.Name
	case *ast.IndexExpr: // generic receiver T[P]
		if id, ok := t.X.(*ast.Ident); ok {
			return id.Name
		}
	case *ast.IndexListExpr: // generic receiver T[P, Q]
		if id, ok := t.X.(*ast.Ident); ok {
			return id.Name
		}
	}
	return ""
}

func typeDeclSymbol(decl *ast.GenDecl) string {
	if decl == nil || decl.Tok != token.TYPE {
		return ""
	}
	for _, spec := range decl.Specs {
		if ts, ok := spec.(*ast.TypeSpec); ok && ts.Name != nil {
			return ts.Name.Name
		}
	}
	return ""
}

func declRange(fset *token.FileSet, decl ast.Decl) (token.Pos, token.Pos, int, int) {
	startPos := decl.Pos()
	endPos := decl.End()
	switch d := decl.(type) {
	case *ast.GenDecl:
		if d.Doc != nil && d.Doc.Pos() < startPos {
			startPos = d.Doc.Pos()
		}
	case *ast.FuncDecl:
		if d.Doc != nil && d.Doc.Pos() < startPos {
			startPos = d.Doc.Pos()
		}
	}
	startLine := fset.Position(startPos).Line
	endLine := fset.Position(endPos).Line
	return startPos, endPos, startLine, endLine
}

func findEnclosingScope(fset *token.FileSet, fileNode *ast.File, pos token.Pos) scopeInfo {
	p := fset.Position(pos)
	line := p.Line

	for _, decl := range fileNode.Decls {
		startPos, endPos, dStart, dEnd := declRange(fset, decl)
		switch d := decl.(type) {
		case *ast.FuncDecl:
			if (pos >= startPos && pos <= endPos) || (line >= dStart && line <= dEnd) {
				symbol := d.Name.Name
				if d.Recv != nil {
					if r := formatReceiver(d.Recv); r != "" {
						symbol = r + "." + d.Name.Name
					}
				}
				return scopeInfo{
					symbol:    symbol,
					startLine: dStart,
					endLine:   dEnd,
				}
			}
		case *ast.GenDecl:
			if (pos >= startPos && pos <= endPos) || (line >= dStart && line <= dEnd) {
				symbol := ""
				if d.Tok == token.TYPE {
					symbol = typeDeclSymbol(d)
				}
				if symbol == "" && fileNode.Name != nil {
					symbol = fileNode.Name.Name
				}
				return scopeInfo{
					symbol:    symbol,
					startLine: dStart,
					endLine:   dEnd,
				}
			}
		}
	}

	pkgName := "package"
	if fileNode.Name != nil && fileNode.Name.Name != "" {
		pkgName = fileNode.Name.Name
	}
	return scopeInfo{
		symbol:    pkgName,
		startLine: line,
		endLine:   line,
	}
}

func cleanComment(text string) string {
	s := strings.TrimSpace(text)
	if strings.HasPrefix(s, "//") {
		s = strings.TrimPrefix(s, "//")
		return strings.TrimSpace(s)
	}
	if strings.HasPrefix(s, "/*") {
		s = strings.TrimPrefix(s, "/*")
		s = strings.TrimSuffix(s, "*/")
		lines := strings.Split(s, "\n")
		for _, l := range lines {
			l = strings.TrimSpace(l)
			l = strings.TrimPrefix(l, "*")
			l = strings.TrimSpace(l)
			if stubCommentRegex.MatchString(l) {
				return l
			}
		}
		return strings.TrimSpace(lines[0])
	}
	return strings.TrimSpace(s)
}

func isStubPanic(call *ast.CallExpr) (bool, string) {
	ident, ok := call.Fun.(*ast.Ident)
	if !ok || ident.Name != "panic" || len(call.Args) == 0 {
		return false, ""
	}
	found := false
	detail := ""
	for _, arg := range call.Args {
		ast.Inspect(arg, func(n ast.Node) bool {
			if found {
				return false
			}
			lit, ok := n.(*ast.BasicLit)
			if ok && lit.Kind == token.STRING {
				val := strings.Trim(lit.Value, "`\"")
				lower := strings.ToLower(val)
				if strings.Contains(lower, "not implemented") ||
					strings.Contains(lower, "unimplemented") ||
					strings.Contains(lower, "todo") {
					found = true
					detail = val
					return false
				}
			}
			return true
		})
		if found {
			break
		}
	}
	return found, detail
}

type stubCandidate struct {
	pos    token.Pos
	line   int
	symbol string
	span   string
	detail string
}

func inspectStubDebt(fset *token.FileSet, fileNode *ast.File, relPath string, lane *DebtLane, surface SurfaceClass) []FindingProvenance {
	if isGeneratedASTFile(fileNode) {
		return nil
	}

	var candidates []stubCandidate

	// 1. AST comments
	for _, cg := range fileNode.Comments {
		for _, c := range cg.List {
			if stubCommentRegex.MatchString(c.Text) {
				scope := findEnclosingScope(fset, fileNode, c.Pos())
				line := fset.Position(c.Pos()).Line
				detail := cleanComment(c.Text)
				candidates = append(candidates, stubCandidate{
					pos:    c.Pos(),
					line:   line,
					symbol: scope.symbol,
					span:   fmt.Sprintf("%d-%d", scope.startLine, scope.endLine),
					detail: detail,
				})
			}
		}
	}

	// 2. AST panic calls
	ast.Inspect(fileNode, func(n ast.Node) bool {
		call, ok := n.(*ast.CallExpr)
		if !ok {
			return true
		}
		if isPanic, msg := isStubPanic(call); isPanic {
			scope := findEnclosingScope(fset, fileNode, call.Pos())
			line := fset.Position(call.Pos()).Line
			detail := fmt.Sprintf("panic(%q)", msg)
			candidates = append(candidates, stubCandidate{
				pos:    call.Pos(),
				line:   line,
				symbol: scope.symbol,
				span:   fmt.Sprintf("%d-%d", scope.startLine, scope.endLine),
				detail: detail,
			})
		}
		return true
	})

	if len(candidates) == 0 {
		return nil
	}

	// Sort deterministically in source order
	sort.SliceStable(candidates, func(i, j int) bool {
		return candidates[i].pos < candidates[j].pos
	})

	// Deduplicate by detector (stub_debt), symbol, and source span
	laneName := ""
	if lane != nil {
		laneName = lane.Lane
	}

	var findings []FindingProvenance
	seen := make(map[string]bool)

	for _, c := range candidates {
		key := fmt.Sprintf("stub_debt:%s:%s", c.symbol, c.span)
		if seen[key] {
			continue
		}
		seen[key] = true
		findings = append(findings, FindingProvenance{
			Dimension: string(DimStubDebt),
			Surface:   string(surface),
			Lane:      laneName,
			Path:      relPath,
			Severity:  "warning",
			Message:   fmt.Sprintf("stub debt in %s (%s:%d): %s", c.symbol, relPath, c.line, c.detail),
		})
	}

	return findings
}

func countStubMarkers(filePath string) int {
	f, err := os.Open(filePath)
	if err != nil {
		return 0
	}
	defer f.Close()

	count := 0
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 1024*1024), 16*1024*1024)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		lower := strings.ToLower(line)
		if strings.Contains(line, "TODO") || strings.Contains(line, "FIXME") || strings.Contains(line, "XXX") {
			count++
		} else if strings.Contains(lower, `panic("not implemented")`) ||
			strings.Contains(lower, `panic("unimplemented")`) ||
			strings.Contains(lower, `panic("todo")`) {
			count++
		}
	}
	return count
}

var nolintMockRE = regexp.MustCompile(`(?i)(?://|/\*)\s*nolint:(?:[^\n]*\b)?(?:mock_hazard|mock)\b`)

type mockCandidate struct {
	pos    token.Pos
	line   int
	symbol string
	span   string
	detail string
}

func isMockStructName(name string) bool {
	if name == "Mock" || name == "Fake" {
		return true
	}
	if strings.HasPrefix(name, "Mock") && len(name) > 4 && ((name[4] >= 'A' && name[4] <= 'Z') || name[4] == '_') {
		return true
	}
	if strings.HasPrefix(name, "Fake") && len(name) > 4 && ((name[4] >= 'A' && name[4] <= 'Z') || name[4] == '_') {
		return true
	}
	return false
}

func inspectMockHazards(fset *token.FileSet, fileNode *ast.File, relPath string, lane *DebtLane, surface SurfaceClass) []FindingProvenance {
	if fileNode == nil || isGeneratedASTFile(fileNode) {
		return nil
	}

	// Skip if file comment carries //nolint:mock_hazard or //nolint:mock
	var firstDeclStart token.Pos
	if len(fileNode.Decls) > 0 {
		firstDeclStart, _, _, _ = declRange(fset, fileNode.Decls[0])
	}
	for _, cg := range fileNode.Comments {
		for _, c := range cg.List {
			if nolintMockRE.MatchString(c.Text) {
				if c.Pos() < fileNode.Package || (firstDeclStart.IsValid() && c.Pos() < firstDeclStart) {
					return nil
				}
			}
		}
	}

	nolintLines := make(map[int]bool)
	for _, cg := range fileNode.Comments {
		for _, c := range cg.List {
			if nolintMockRE.MatchString(c.Text) {
				line := fset.Position(c.Pos()).Line
				nolintLines[line] = true
			}
		}
	}

	commentGroupHasNolint := func(cg *ast.CommentGroup) bool {
		if cg == nil {
			return false
		}
		for _, c := range cg.List {
			if nolintMockRE.MatchString(c.Text) {
				return true
			}
		}
		return false
	}

	isPosSuppressed := func(pos token.Pos) bool {
		line := fset.Position(pos).Line
		return nolintLines[line] || nolintLines[line-1]
	}

	isDeclCarriesNolint := func(pos token.Pos) bool {
		for _, decl := range fileNode.Decls {
			dStart := decl.Pos()
			dEnd := decl.End()
			if pos >= dStart && pos <= dEnd {
				switch d := decl.(type) {
				case *ast.GenDecl:
					if commentGroupHasNolint(d.Doc) || isPosSuppressed(d.Pos()) {
						return true
					}
				case *ast.FuncDecl:
					if commentGroupHasNolint(d.Doc) || isPosSuppressed(d.Pos()) {
						return true
					}
				}
			}
		}
		return false
	}

	isTypeSpecSuppressed := func(ts *ast.TypeSpec) bool {
		if isPosSuppressed(ts.Pos()) {
			return true
		}
		if commentGroupHasNolint(ts.Doc) || commentGroupHasNolint(ts.Comment) {
			return true
		}
		return isDeclCarriesNolint(ts.Pos())
	}

	isPanicSuppressed := func(call *ast.CallExpr) bool {
		if isPosSuppressed(call.Pos()) {
			return true
		}
		return isDeclCarriesNolint(call.Pos())
	}

	var candidates []mockCandidate

	ast.Inspect(fileNode, func(n ast.Node) bool {
		if n == nil {
			return true
		}
		switch node := n.(type) {
		case *ast.TypeSpec:
			if node.Name != nil {
				if _, isStruct := node.Type.(*ast.StructType); isStruct {
					name := node.Name.Name
					if isMockStructName(name) {
						if isTypeSpecSuppressed(node) {
							return true
						}
						scope := findEnclosingScope(fset, fileNode, node.Pos())
						line := fset.Position(node.Pos()).Line
						detail := fmt.Sprintf("mock struct declaration %s", name)
						candidates = append(candidates, mockCandidate{
							pos:    node.Pos(),
							line:   line,
							symbol: name,
							span:   fmt.Sprintf("%d-%d", scope.startLine, scope.endLine),
							detail: detail,
						})
					}
				}
			}
		case *ast.CallExpr:
			if isPanic, msg := isStubPanic(node); isPanic {
				if isPanicSuppressed(node) {
					return true
				}
				scope := findEnclosingScope(fset, fileNode, node.Pos())
				line := fset.Position(node.Pos()).Line
				detail := fmt.Sprintf("panic(%q)", msg)
				candidates = append(candidates, mockCandidate{
					pos:    node.Pos(),
					line:   line,
					symbol: scope.symbol,
					span:   fmt.Sprintf("%d-%d", scope.startLine, scope.endLine),
					detail: detail,
				})
			}
		}
		return true
	})

	if len(candidates) == 0 {
		return nil
	}

	sort.SliceStable(candidates, func(i, j int) bool {
		return candidates[i].pos < candidates[j].pos
	})

	laneName := ""
	if lane != nil {
		laneName = lane.Lane
	}

	var findings []FindingProvenance
	seen := make(map[string]bool)

	for _, c := range candidates {
		key := fmt.Sprintf("mock_hazard:%s:%s", c.symbol, c.span)
		if seen[key] {
			continue
		}
		seen[key] = true
		findings = append(findings, FindingProvenance{
			Dimension: string(DimMockHazard),
			Surface:   string(surface),
			Lane:      laneName,
			Path:      relPath,
			Severity:  "warning",
			Message:   fmt.Sprintf("mock hazard in %s (%s:%d): %s", c.symbol, relPath, c.line, c.detail),
		})
	}

	return findings
}

func countMockHazardMarkers(filePath string) int {
	fset := token.NewFileSet()
	fileNode, err := parser.ParseFile(fset, filePath, nil, parser.ParseComments)
	if err != nil {
		return 0
	}
	findings := inspectMockHazards(fset, fileNode, filePath, nil, SurfaceInternal)
	return len(findings)
}

func inspectSkillSurface(lane *DebtLane, dir string) []FindingProvenance {
	var findings []FindingProvenance
	skillPath := filepath.Join(dir, "SKILL.md")
	data, err := os.ReadFile(skillPath)
	if err != nil {
		return findings
	}
	content := string(data)

	// Frontmatter check
	if !strings.HasPrefix(content, "---\n") {
		findings = append(findings, FindingProvenance{
			Dimension: string(DimWiringStatus),
			Surface:   string(SurfaceSkills),
			Lane:      lane.Lane,
			Path:      filepath.Join(lane.UnitOfWork, "SKILL.md"),
			Severity:  "critical",
			Message:   "missing YAML frontmatter in SKILL.md",
		})
	}

	// Verification check
	if !strings.Contains(content, "## Verification") && !strings.Contains(content, "## Witness") &&
		!strings.Contains(content, "go test") && !strings.Contains(content, "python tools/") {
		findings = append(findings, FindingProvenance{
			Dimension: string(DimProofStatus),
			Surface:   string(SurfaceSkills),
			Lane:      lane.Lane,
			Path:      filepath.Join(lane.UnitOfWork, "SKILL.md"),
			Severity:  "warning",
			Message:   "missing verification or witness commands in SKILL.md",
		})
	}

	return findings
}

func inspectWorkflowSurface(lane *DebtLane, dir string) []FindingProvenance {
	var findings []FindingProvenance
	entries, err := os.ReadDir(dir)
	if err != nil {
		return findings
	}
	for _, e := range entries {
		if e.IsDir() || (!strings.HasSuffix(e.Name(), ".yml") && !strings.HasSuffix(e.Name(), ".yaml")) {
			continue
		}
		path := filepath.Join(dir, e.Name())
		data, err := os.ReadFile(path)
		if err != nil {
			continue
		}
		content := string(data)
		if !strings.Contains(content, "timeout-minutes:") {
			findings = append(findings, FindingProvenance{
				Dimension: string(DimBlastRadius),
				Surface:   string(SurfaceWorkflows),
				Lane:      lane.Lane,
				Path:      filepath.Join(lane.UnitOfWork, e.Name()),
				Severity:  "warning",
				Message:   "unbounded CI job timeout: workflow job missing timeout-minutes",
			})
		}
	}
	return findings
}

func inspectDocSurface(lane *DebtLane, dir string) []FindingProvenance {
	var findings []FindingProvenance
	entries, err := os.ReadDir(dir)
	if err != nil {
		return findings
	}
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".md") {
			continue
		}
		path := filepath.Join(dir, e.Name())
		data, err := os.ReadFile(path)
		if err != nil {
			continue
		}
		content := strings.TrimSpace(string(data))
		lines := strings.Split(content, "\n")
		if len(lines) < 10 && (strings.Contains(content, "TODO") || strings.Contains(content, "stub")) {
			findings = append(findings, FindingProvenance{
				Dimension: string(DimStubDebt),
				Surface:   string(SurfaceDocs),
				Lane:      lane.Lane,
				Path:      filepath.Join(lane.UnitOfWork, e.Name()),
				Severity:  "warning",
				Message:   "stub doc: documentation file is an unfinished placeholder stub",
			})
		}
	}
	return findings
}

// inspectBenchmarkGate detects benchmark functions lacking benchmark catalog registration,
// declared SLO thresholds, or executable regression gates (#12360).
func inspectBenchmarkGate(lane *DebtLane, fn *ast.FuncDecl, fileNode *ast.File, fset *token.FileSet, relPath string, surface SurfaceClass) *FindingProvenance {
	if fn == nil {
		return nil
	}
	if lane != nil && (!lane.Evidence.Benchmarked || strings.Contains(lane.Lane, "clean")) {
		return nil
	}

	var commentLines []string

	// 1. Doc comments on the function
	if fn.Doc != nil {
		for _, c := range fn.Doc.List {
			commentLines = append(commentLines, c.Text)
		}
	}

	// 2. File header comments and preceding comments from fileNode
	if fileNode != nil {
		var firstDeclPos token.Pos = token.NoPos
		for _, decl := range fileNode.Decls {
			if gen, ok := decl.(*ast.GenDecl); ok && gen.Tok == token.IMPORT {
				continue
			}
			firstDeclPos = decl.Pos()
			break
		}

		var prevEnd token.Pos = fileNode.Package
		for _, decl := range fileNode.Decls {
			if decl == fn {
				break
			}
			if decl.End() > prevEnd {
				prevEnd = decl.End()
			}
		}

		for _, cg := range fileNode.Comments {
			// File header comments: before first non-import declaration or before package
			if (firstDeclPos != token.NoPos && cg.End() <= firstDeclPos) || (cg.End() <= fileNode.Package) {
				for _, c := range cg.List {
					commentLines = append(commentLines, c.Text)
				}
				continue
			}
			// Preceding comments: between previous declaration and fn.Pos()
			if cg.Pos() >= prevEnd && cg.End() <= fn.Pos() {
				for _, c := range cg.List {
					commentLines = append(commentLines, c.Text)
				}
				continue
			}
			// In-body comments: between fn.Pos() and fn.End()
			if cg.Pos() >= fn.Pos() && cg.End() <= fn.End() {
				for _, c := range cg.List {
					commentLines = append(commentLines, c.Text)
				}
				continue
			}
		}
	}

	hasCatalog := false
	if lane != nil && len(lane.Related.BenchmarkWitnesses) > 0 {
		hasCatalog = true
	}

	hasThreshold := false
	hasGate := false

	for _, raw := range commentLines {
		for _, line := range strings.Split(raw, "\n") {
			l := strings.TrimSpace(line)
			l = strings.TrimPrefix(l, "//")
			l = strings.TrimPrefix(l, "/*")
			l = strings.TrimSuffix(l, "*/")
			l = strings.TrimPrefix(l, "*")
			l = strings.TrimSpace(l)
			if l == "" {
				continue
			}

			if !hasCatalog && isCatalogMarker(l) {
				hasCatalog = true
			}
			if !hasThreshold && isThresholdMarker(l) {
				hasThreshold = true
			}
			if !hasGate && isGateMarker(l) {
				hasGate = true
			}
		}
	}

	if hasCatalog && hasThreshold && hasGate {
		return nil
	}

	normPath := filepathToSlash(relPath)
	var msg string
	if !hasCatalog {
		msg = fmt.Sprintf("ungated benchmark: %s in %s is unregistered in benchmark catalog", fn.Name.Name, normPath)
	} else {
		var missing []string
		if !hasThreshold {
			missing = append(missing, "declared SLO threshold")
		}
		if !hasGate {
			missing = append(missing, "executable regression gate reference")
		}
		msg = fmt.Sprintf("ungated benchmark: %s in %s is cataloged but lacks %s", fn.Name.Name, normPath, strings.Join(missing, " and "))
	}

	laneName := ""
	if lane != nil {
		laneName = lane.Lane
	}

	return &FindingProvenance{
		Dimension: string(DimUngatedPerformanceBenchmark),
		Surface:   string(surface),
		Lane:      laneName,
		Path:      normPath,
		Severity:  "warning",
		Message:   msg,
	}
}

func isCatalogMarker(line string) bool {
	lower := strings.ToLower(line)
	clean := strings.ReplaceAll(strings.ReplaceAll(lower, "-", ""), "_", "")
	clean = strings.ReplaceAll(clean, " ", "")
	if strings.HasPrefix(clean, "benchmarkcatalog:") ||
		strings.HasPrefix(clean, "benchmarkauthority:") ||
		strings.HasPrefix(clean, "authority:") ||
		strings.HasPrefix(clean, "catalog:") ||
		strings.HasPrefix(clean, "@catalog") ||
		strings.HasPrefix(clean, "@authority") ||
		strings.Contains(lower, "benchmark catalog") ||
		strings.Contains(lower, "benchmark authority") {
		return true
	}
	if idx := strings.Index(lower, "authority:"); idx >= 0 {
		if idx == 0 || !isAlphaChar(lower[idx-1]) {
			return true
		}
	}
	if idx := strings.Index(lower, "catalog:"); idx >= 0 {
		if idx == 0 || !isAlphaChar(lower[idx-1]) {
			return true
		}
	}
	return false
}

func isThresholdMarker(line string) bool {
	lower := strings.ToLower(line)
	clean := strings.ReplaceAll(strings.ReplaceAll(lower, "-", ""), "_", "")
	clean = strings.ReplaceAll(clean, " ", "")
	if strings.HasPrefix(clean, "threshold:") ||
		strings.HasPrefix(clean, "benchmarkthreshold:") ||
		strings.HasPrefix(clean, "slo:") ||
		strings.HasPrefix(clean, "@threshold") ||
		strings.HasPrefix(clean, "@slo") ||
		strings.HasPrefix(lower, "slo ") ||
		strings.Contains(lower, "slo threshold") {
		return true
	}
	if idx := strings.Index(lower, "threshold:"); idx >= 0 {
		if idx == 0 || !isAlphaChar(lower[idx-1]) {
			return true
		}
	}
	if idx := strings.Index(lower, "slo:"); idx >= 0 {
		if idx == 0 || !isAlphaChar(lower[idx-1]) {
			return true
		}
	}
	return false
}

func isGateMarker(line string) bool {
	lower := strings.ToLower(line)
	clean := strings.ReplaceAll(strings.ReplaceAll(lower, "-", ""), "_", "")
	clean = strings.ReplaceAll(clean, " ", "")
	if strings.HasPrefix(clean, "regressiongate:") ||
		strings.HasPrefix(clean, "benchmarkgate:") ||
		strings.HasPrefix(clean, "gate:") ||
		strings.HasPrefix(clean, "@gate") ||
		strings.HasPrefix(clean, "@regressiongate") ||
		strings.HasPrefix(clean, "@benchmarkgate") ||
		strings.HasPrefix(lower, "gate ") ||
		strings.Contains(lower, "regression gate") ||
		strings.Contains(lower, "benchmark gate") ||
		strings.Contains(lower, "regression_gate") ||
		strings.Contains(clean, "regressiongate:") ||
		strings.Contains(clean, "benchmarkgate:") {
		return true
	}
	if idx := strings.Index(lower, "gate:"); idx >= 0 {
		if idx == 0 || !isAlphaChar(lower[idx-1]) {
			return true
		}
	}
	return false
}

func isAlphaChar(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z')
}
