package model

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
)

// TestArchFanout verifies via AST inspection that the Stage-2 mechanical-axis
// helpers in arch.go (applyRopeScaling, applyQKNormCfg) are wired across the
// forward twins and that no non-test file outside arch.go open-codes RoPE
// scaling schemes or per-head QK-norm dispatch.
func TestArchFanout(t *testing.T) {
	dir, err := os.Getwd()
	if err != nil {
		t.Fatalf("getwd: %v", err)
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("readdir %s: %v", dir, err)
	}

	fset := token.NewFileSet()
	files := make(map[string]*ast.File)
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		f, err := parser.ParseFile(fset, filepath.Join(dir, name), nil, 0)
		if err != nil {
			t.Fatalf("parse %s: %v", name, err)
		}
		files[name] = f
	}

	// 1. arch.go must define applyRopeScaling and applyQKNormCfg.
	archFile, ok := files["arch.go"]
	if !ok {
		t.Fatalf("arch.go not found in %s", dir)
	}
	archDefs := definedFuncs(archFile)
	for _, fn := range []string{"applyRopeScaling", "applyQKNormCfg", "applyLayerQKNorm"} {
		if !archDefs[fn] {
			t.Errorf("arch.go missing expected helper %s", fn)
		}
	}

	// 2. No non-test file outside arch.go may open-code a RopeScaling switch or
	// QKNormPerHeadWeight dispatch branch.
	var driftViolations []string
	for name, f := range files {
		if name == "arch.go" {
			continue
		}
		ast.Inspect(f, func(n ast.Node) bool {
			switch x := n.(type) {
			case *ast.SwitchStmt:
				if sel, ok := x.Tag.(*ast.SelectorExpr); ok && sel.Sel.Name == "RopeScaling" {
					pos := fset.Position(x.Pos())
					driftViolations = append(driftViolations, pos.String()+": open-coded switch on RopeScaling outside arch.go")
				}
			case *ast.SelectorExpr:
				if x.Sel.Name == "QKNormPerHeadWeight" && hasEnclosingCall(f, x.Pos()) {
					// Config derivation and capability checks inspect QKNormPerHeadWeight;
					// only flag if a file outside arch.go also calls applyRMSNormInPlaceCfg
					// or applyNormInPlaceCfg alongside QKNormPerHeadWeight.
					if fileCalls(f, "applyRMSNormInPlaceCfg") || fileCalls(f, "applyNormInPlaceCfg") {
						pos := fset.Position(x.Pos())
						driftViolations = append(driftViolations, pos.String()+": open-coded QKNormPerHeadWeight norm dispatch outside arch.go")
					}
				}
			}
			return true
		})
	}
	sort.Strings(driftViolations)
	if len(driftViolations) > 0 {
		t.Errorf("open-coded arch drift detected:\n  %s", strings.Join(driftViolations, "\n  "))
	}

	// 3. Forward twins must invoke the arch.go RoPE scaling and QK-norm helpers
	// (directly or via their single-source wrappers).
	ropeHelperCallers := []string{
		"rope.go",
	}
	for _, name := range ropeHelperCallers {
		f, ok := files[name]
		if !ok {
			t.Errorf("expected RoPE file %s missing", name)
			continue
		}
		if !fileCalls(f, "applyRopeScaling") {
			t.Errorf("%s does not call applyRopeScaling", name)
		}
	}

	qkNormTwins := []string{
		"forward.go",
		"quant_forward.go",
		"batch_prefill.go",
		"batch_step.go",
		"prefill_batch.go",
		"prefill_q4k.go",
		"tensor_parallel_forward.go",
		"gemma4.go",
		"minimax_m3.go",
	}
	for _, name := range qkNormTwins {
		f, ok := files[name]
		if !ok {
			t.Errorf("expected forward twin %s missing", name)
			continue
		}
		if !fileCallsAny(f, "applyQKNormCfg", "applyLayerQKNorm", "tpApplyQKNormBand") {
			t.Errorf("forward twin %s does not call applyQKNormCfg (or applyLayerQKNorm / tpApplyQKNormBand)", name)
		}
	}
}

func definedFuncs(f *ast.File) map[string]bool {
	out := make(map[string]bool)
	for _, decl := range f.Decls {
		if fn, ok := decl.(*ast.FuncDecl); ok {
			out[fn.Name.Name] = true
		}
	}
	return out
}

func fileCalls(f *ast.File, target string) bool {
	return fileCallsAny(f, target)
}

func fileCallsAny(f *ast.File, targets ...string) bool {
	want := make(map[string]bool, len(targets))
	for _, t := range targets {
		want[t] = true
	}
	found := false
	ast.Inspect(f, func(n ast.Node) bool {
		if found {
			return false
		}
		call, ok := n.(*ast.CallExpr)
		if !ok {
			return true
		}
		switch fn := call.Fun.(type) {
		case *ast.Ident:
			if want[fn.Name] {
				found = true
			}
		case *ast.SelectorExpr:
			if want[fn.Sel.Name] {
				found = true
			}
		}
		return !found
	})
	return found
}

func hasEnclosingCall(f *ast.File, pos token.Pos) bool {
	for _, decl := range f.Decls {
		fn, ok := decl.(*ast.FuncDecl)
		if !ok || fn.Body == nil {
			continue
		}
		if fn.Pos() <= pos && pos <= fn.End() {
			return true
		}
	}
	return false
}
