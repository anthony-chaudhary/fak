package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
)

const (
	ruleCUDAHRActiveMaskRequired   = "CUDA_HR_ACTIVE_MASK_REQUIRED"
	ruleCUDAHRNoStderrInCapture    = "CUDA_HR_NO_STDERR_IN_CAPTURE"
	ruleCUDAHRGraphResetAfterLoad  = "CUDA_HR_GRAPH_RESET_AFTER_LOAD"
	ruleCUDAHRGoActiveMaskGate     = "CUDA_HR_GO_ACTIVE_MASK_GATE"
	ruleCUDAHRGraphGenerationGuard = "CUDA_HR_GRAPH_GENERATION_GUARD"
	ruleHotPathContractTestsFailed = "HOTPATH_CONTRACT_TESTS_FAILED"
)

type hotpathViolation struct {
	Rule   string `json:"rule"`
	File   string `json:"file"`
	Line   int    `json:"line"`
	Detail string `json:"detail"`
}

type hotpathCheckReport struct {
	Passed     bool               `json:"passed"`
	Root       string             `json:"root"`
	Checks     []string           `json:"checks"`
	Violations []hotpathViolation `json:"violations,omitempty"`
	TestsRan   bool               `json:"tests_ran,omitempty"`
}

var tryFuncDefRe = regexp.MustCompile(`^(?:static\s+inline|extern\s+"C")\s+int\s+(fcuda_hotreload_try_[a-zA-Z0-9_]+)\s*\(`)

func runHotpathCheck(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("hotpath-check", flag.ContinueOnError)
	fs.SetOutput(stderr)
	root := fs.String("root", ".", "repository root directory")
	asJSON := fs.Bool("json", false, "emit JSON report")
	runTests := fs.Bool("run-tests", false, "run paired -race contract tests and zero-alloc benchmark")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	if fs.NArg() != 0 {
		fmt.Fprintln(stderr, "usage: fak-dev hotpath-check [--root PATH] [--json] [--run-tests]")
		return 2
	}

	absRoot, err := filepath.Abs(*root)
	if err != nil {
		fmt.Fprintf(stderr, "fak-dev hotpath-check: resolve root: %v\n", err)
		return 2
	}

	rep := runStaticHotpathChecks(absRoot)
	if *runTests && rep.Passed {
		rep.TestsRan = true
		if err := runHotpathContractTests(absRoot); err != nil {
			rep.Passed = false
			rep.Violations = append(rep.Violations, hotpathViolation{
				Rule:   ruleHotPathContractTestsFailed,
				File:   ".",
				Line:   0,
				Detail: err.Error(),
			})
		}
	}

	if *asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(rep); err != nil {
			fmt.Fprintf(stderr, "fak-dev hotpath-check: encode json: %v\n", err)
			return 2
		}
	} else if rep.Passed {
		fmt.Fprintf(stdout, "hotpath-check: PASS (%d checks)\n", len(rep.Checks))
	} else {
		for _, v := range rep.Violations {
			if v.Line > 0 {
				fmt.Fprintf(stderr, "%s:%d: [%s] %s\n", v.File, v.Line, v.Rule, v.Detail)
			} else {
				fmt.Fprintf(stderr, "%s: [%s] %s\n", v.File, v.Rule, v.Detail)
			}
		}
	}

	if !rep.Passed {
		return 1
	}
	return 0
}

func runStaticHotpathChecks(root string) hotpathCheckReport {
	rep := hotpathCheckReport{
		Passed: true,
		Root:   root,
		Checks: []string{
			ruleCUDAHRActiveMaskRequired,
			ruleCUDAHRNoStderrInCapture,
			ruleCUDAHRGraphResetAfterLoad,
			ruleCUDAHRGoActiveMaskGate,
			ruleCUDAHRGraphGenerationGuard,
		},
	}

	cuhRel := filepath.Join("internal", "compute", "cuda", "hotreload_ptx.cuh")
	cuhPath := filepath.Join(root, cuhRel)
	if data, err := os.ReadFile(cuhPath); err != nil {
		rep.Violations = append(rep.Violations, hotpathViolation{
			Rule:   ruleCUDAHRActiveMaskRequired,
			File:   filepath.ToSlash(cuhRel),
			Line:   1,
			Detail: fmt.Sprintf("read %s: %v", cuhRel, err),
		})
	} else {
		rep.Violations = append(rep.Violations, checkHotreloadPTXCUH(filepath.ToSlash(cuhRel), string(data))...)
	}

	cudaGoRel := filepath.Join("internal", "compute", "cuda_hotreload_cuda.go")
	cudaGoPath := filepath.Join(root, cudaGoRel)
	if data, err := os.ReadFile(cudaGoPath); err != nil {
		rep.Violations = append(rep.Violations, hotpathViolation{
			Rule:   ruleCUDAHRGraphResetAfterLoad,
			File:   filepath.ToSlash(cudaGoRel),
			Line:   1,
			Detail: fmt.Sprintf("read %s: %v", cudaGoRel, err),
		})
	} else {
		rep.Violations = append(rep.Violations, checkGraphResetAfterLoad(filepath.ToSlash(cudaGoRel), data)...)
	}

	computeDir := filepath.Join(root, "internal", "compute")
	rep.Violations = append(rep.Violations, checkGoHotreloadTryGates(root, computeDir)...)

	for _, relDir := range []string{
		filepath.Join("internal", "compute"),
		filepath.Join("internal", "ggufload"),
	} {
		rep.Violations = append(rep.Violations, checkGraphGenerationGuard(root, relDir)...)
	}

	if len(rep.Violations) > 0 {
		rep.Passed = false
	}
	return rep
}

func checkHotreloadPTXCUH(relPath, content string) []hotpathViolation {
	var violations []hotpathViolation
	lines := strings.Split(content, "\n")

	inElseStub := false
	inFunc := false
	funcName := ""
	funcStartLine := 0
	braceDepth := 0
	seenBodyOpen := false
	hasMaskGuard := false
	seenSlotOrLaunchBeforeGuard := false
	captureGuardDepth := -1

	for idx, raw := range lines {
		lineNum := idx + 1
		trimmed := strings.TrimSpace(raw)

		if strings.HasPrefix(trimmed, "#else") {
			inElseStub = true
		} else if strings.HasPrefix(trimmed, "#endif") {
			inElseStub = false
		}
		if inElseStub {
			continue
		}

		if !inFunc {
			if m := tryFuncDefRe.FindStringSubmatch(trimmed); m != nil {
				if strings.HasSuffix(trimmed, ";") {
					continue
				}
				inFunc = true
				funcName = m[1]
				funcStartLine = lineNum
				braceDepth = 0
				seenBodyOpen = false
				hasMaskGuard = false
				seenSlotOrLaunchBeforeGuard = false
				captureGuardDepth = -1
			}
		}

		if !inFunc {
			continue
		}

		if strings.Contains(trimmed, "g_hr_active_mask") && strings.Contains(trimmed, "__builtin_expect") {
			hasMaskGuard = true
		}
		if !hasMaskGuard && (strings.Contains(trimmed, "g_hr_slots[") || strings.Contains(trimmed, "g_hr_api.launch_kernel")) {
			seenSlotOrLaunchBeforeGuard = true
		}

		if strings.Contains(trimmed, "!g_capture_open") {
			if captureGuardDepth < 0 {
				captureGuardDepth = braceDepth
			}
		}
		if strings.Contains(trimmed, "fprintf(stderr") {
			if captureGuardDepth < 0 && !strings.Contains(trimmed, "!g_capture_open") {
				violations = append(violations, hotpathViolation{
					Rule:   ruleCUDAHRNoStderrInCapture,
					File:   relPath,
					Line:   lineNum,
					Detail: fmt.Sprintf("%s calls fprintf(stderr without !g_capture_open guard", funcName),
				})
			}
		}

		openBraces := strings.Count(raw, "{")
		closeBraces := strings.Count(raw, "}")
		if openBraces > 0 {
			seenBodyOpen = true
		}
		braceDepth += openBraces - closeBraces
		if captureGuardDepth >= 0 && braceDepth <= captureGuardDepth && !strings.Contains(trimmed, "!g_capture_open") {
			captureGuardDepth = -1
		}

		if seenBodyOpen && braceDepth <= 0 {
			if !hasMaskGuard || seenSlotOrLaunchBeforeGuard {
				violations = append(violations, hotpathViolation{
					Rule:   ruleCUDAHRActiveMaskRequired,
					File:   relPath,
					Line:   funcStartLine,
					Detail: fmt.Sprintf("%s must guard with g_hr_active_mask and __builtin_expect before accessing g_hr_slots or g_hr_api.launch_kernel", funcName),
				})
			}
			inFunc = false
		}
	}

	return violations
}

func checkGraphResetAfterLoad(relPath string, src []byte) []hotpathViolation {
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, relPath, src, 0)
	if err != nil {
		return []hotpathViolation{{
			Rule:   ruleCUDAHRGraphResetAfterLoad,
			File:   relPath,
			Line:   1,
			Detail: fmt.Sprintf("parse go file: %v", err),
		}}
	}

	var violations []hotpathViolation
	for _, decl := range file.Decls {
		fn, ok := decl.(*ast.FuncDecl)
		if !ok || fn.Name == nil || fn.Name.Name != "loadPTXIntoSlot" || fn.Body == nil {
			continue
		}
		var resetLines []int
		loadLine := 0
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			call, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			sel, ok := call.Fun.(*ast.SelectorExpr)
			if !ok {
				return true
			}
			ident, ok := sel.X.(*ast.Ident)
			if !ok || ident.Name != "C" {
				return true
			}
			line := fset.Position(call.Pos()).Line
			switch sel.Sel.Name {
			case "fcuda_graph_reset":
				resetLines = append(resetLines, line)
			case "fcuda_hotreload_load_ptx":
				if loadLine == 0 {
					loadLine = line
				}
			}
			return true
		})

		if loadLine > 0 {
			for _, rl := range resetLines {
				if rl < loadLine {
					violations = append(violations, hotpathViolation{
						Rule:   ruleCUDAHRGraphResetAfterLoad,
						File:   relPath,
						Line:   rl,
						Detail: fmt.Sprintf("C.fcuda_graph_reset() at line %d precedes C.fcuda_hotreload_load_ptx() at line %d", rl, loadLine),
					})
				}
			}
		}
	}
	return violations
}

func checkGoHotreloadTryGates(root, computeDir string) []hotpathViolation {
	entries, err := os.ReadDir(computeDir)
	if err != nil {
		return []hotpathViolation{{
			Rule:   ruleCUDAHRGoActiveMaskGate,
			File:   filepath.ToSlash(filepath.Join("internal", "compute")),
			Line:   1,
			Detail: fmt.Sprintf("read compute dir: %v", err),
		}}
	}

	var violations []hotpathViolation
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		name := entry.Name()
		if !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		absPath := filepath.Join(computeDir, name)
		relPath := filepath.ToSlash(filepath.Join("internal", "compute", name))
		src, err := os.ReadFile(absPath)
		if err != nil {
			violations = append(violations, hotpathViolation{
				Rule:   ruleCUDAHRGoActiveMaskGate,
				File:   relPath,
				Line:   1,
				Detail: fmt.Sprintf("read %s: %v", relPath, err),
			})
			continue
		}
		if !bytes.Contains(src, []byte("fcuda_hotreload_try_")) {
			continue
		}

		fset := token.NewFileSet()
		file, err := parser.ParseFile(fset, relPath, src, 0)
		if err != nil {
			violations = append(violations, hotpathViolation{
				Rule:   ruleCUDAHRGoActiveMaskGate,
				File:   relPath,
				Line:   1,
				Detail: fmt.Sprintf("parse %s: %v", relPath, err),
			})
			continue
		}

		activeVars := collectActiveMaskVars(file)
		var stack []ast.Node
		var visit func(ast.Node) bool
		visit = func(n ast.Node) bool {
			if n == nil {
				if len(stack) > 0 {
					stack = stack[:len(stack)-1]
				}
				return false
			}
			stack = append(stack, n)
			if call, ok := n.(*ast.CallExpr); ok {
				if sel, ok := call.Fun.(*ast.SelectorExpr); ok {
					if ident, ok := sel.X.(*ast.Ident); ok && ident.Name == "C" && strings.HasPrefix(sel.Sel.Name, "fcuda_hotreload_try_") {
						if !isGuardedByActiveMask(stack, activeVars) {
							line := fset.Position(call.Pos()).Line
							violations = append(violations, hotpathViolation{
								Rule:   ruleCUDAHRGoActiveMaskGate,
								File:   relPath,
								Line:   line,
								Detail: fmt.Sprintf("C.%s() must be guarded by isCUDAHotReloadSlotActive(...)", sel.Sel.Name),
							})
						}
					}
				}
			}
			return true
		}
		ast.Inspect(file, visit)
	}
	return violations
}

func collectActiveMaskVars(file *ast.File) map[*ast.Object]bool {
	vars := make(map[*ast.Object]bool)
	ast.Inspect(file, func(n ast.Node) bool {
		switch stmt := n.(type) {
		case *ast.AssignStmt:
			if len(stmt.Lhs) == len(stmt.Rhs) {
				for i, rhs := range stmt.Rhs {
					if exprContainsCall(rhs, "isCUDAHotReloadSlotActive") {
						if id, ok := stmt.Lhs[i].(*ast.Ident); ok && id.Obj != nil {
							vars[id.Obj] = true
						}
					}
				}
			}
		case *ast.ValueSpec:
			if len(stmt.Names) == len(stmt.Values) {
				for i, rhs := range stmt.Values {
					if exprContainsCall(rhs, "isCUDAHotReloadSlotActive") {
						if stmt.Names[i].Obj != nil {
							vars[stmt.Names[i].Obj] = true
						}
					}
				}
			}
		}
		return true
	})
	return vars
}

func isGuardedByActiveMask(stack []ast.Node, activeVars map[*ast.Object]bool) bool {
	for i := len(stack) - 1; i >= 0; i-- {
		ifStmt, ok := stack[i].(*ast.IfStmt)
		if !ok {
			continue
		}
		if exprContainsCall(ifStmt.Cond, "isCUDAHotReloadSlotActive") || exprReferencesAnyVar(ifStmt.Cond, activeVars) {
			return true
		}
	}
	return false
}

func exprReferencesAnyVar(expr ast.Expr, vars map[*ast.Object]bool) bool {
	if expr == nil || len(vars) == 0 {
		return false
	}
	found := false
	ast.Inspect(expr, func(n ast.Node) bool {
		if found {
			return false
		}
		if id, ok := n.(*ast.Ident); ok && id.Obj != nil && vars[id.Obj] {
			found = true
			return false
		}
		return true
	})
	return found
}

func exprContainsCall(expr ast.Expr, fnName string) bool {
	if expr == nil {
		return false
	}
	found := false
	ast.Inspect(expr, func(n ast.Node) bool {
		if found {
			return false
		}
		call, ok := n.(*ast.CallExpr)
		if !ok {
			return true
		}
		if ident, ok := call.Fun.(*ast.Ident); ok && ident.Name == fnName {
			found = true
			return false
		}
		return true
	})
	return found
}

func checkGraphGenerationGuard(root, relDir string) []hotpathViolation {
	absDir := filepath.Join(root, relDir)
	entries, err := os.ReadDir(absDir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return []hotpathViolation{{
			Rule:   ruleCUDAHRGraphGenerationGuard,
			File:   filepath.ToSlash(relDir),
			Line:   1,
			Detail: fmt.Sprintf("read %s: %v", filepath.ToSlash(relDir), err),
		}}
	}

	type launchSite struct {
		file string
		line int
		name string
	}
	var sites []launchSite
	hasGenRef := false

	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		name := entry.Name()
		if !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		absPath := filepath.Join(absDir, name)
		relPath := filepath.ToSlash(filepath.Join(relDir, name))
		src, err := os.ReadFile(absPath)
		if err != nil {
			continue
		}
		hasCallText := bytes.Contains(src, []byte("GraphLaunch")) || bytes.Contains(src, []byte("fcuda_ink2_graph_launch"))
		hasRefText := bytes.Contains(src, []byte("CUDAHotReloadGraphGeneration")) || bytes.Contains(src, []byte("GraphGenerationTracker"))
		if !hasCallText && !hasRefText {
			continue
		}
		fset := token.NewFileSet()
		file, err := parser.ParseFile(fset, relPath, src, 0)
		if err != nil {
			return []hotpathViolation{{
				Rule:   ruleCUDAHRGraphGenerationGuard,
				File:   relPath,
				Line:   1,
				Detail: fmt.Sprintf("parse %s: %v", relPath, err),
			}}
		}
		ast.Inspect(file, func(n ast.Node) bool {
			switch node := n.(type) {
			case *ast.Ident:
				if node.Name == "CUDAHotReloadGraphGeneration" || node.Name == "GraphGenerationTracker" {
					hasGenRef = true
				}
			case *ast.CallExpr:
				var callName string
				switch fun := node.Fun.(type) {
				case *ast.SelectorExpr:
					callName = fun.Sel.Name
				case *ast.Ident:
					callName = fun.Name
				}
				if strings.Contains(callName, "GraphLaunch") || callName == "fcuda_ink2_graph_launch" {
					sites = append(sites, launchSite{
						file: relPath,
						line: fset.Position(node.Pos()).Line,
						name: callName,
					})
				}
			}
			return true
		})
	}

	if len(sites) == 0 || hasGenRef {
		return nil
	}
	var violations []hotpathViolation
	for _, s := range sites {
		violations = append(violations, hotpathViolation{
			Rule:   ruleCUDAHRGraphGenerationGuard,
			File:   s.file,
			Line:   s.line,
			Detail: fmt.Sprintf("%s() called in %s without CUDAHotReloadGraphGeneration or GraphGenerationTracker in package", s.name, filepath.ToSlash(relDir)),
		})
	}
	return violations
}

func runHotpathContractTests(root string) error {
	cmds := [][]string{
		{"go", "test", "-race", "-count=1", "./internal/compute/...", "./pkg/enginekit/...", "./internal/gateway/..."},
		{"go", "test", "-bench", "BenchmarkRunnerExecuteTurn", "-benchmem", "-run", "^$", "./pkg/enginekit/..."},
	}
	for _, args := range cmds {
		cmd := exec.Command(args[0], args[1:]...)
		cmd.Dir = root
		out, err := cmd.CombinedOutput()
		if err != nil {
			return fmt.Errorf("%s failed: %v\n%s", strings.Join(args, " "), err, strings.TrimSpace(string(out)))
		}
	}
	return nil
}
