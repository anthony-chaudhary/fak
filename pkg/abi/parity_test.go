package abi_test

import (
	"go/ast"
	"go/parser"
	"go/token"
	"path/filepath"
	"reflect"
	"runtime"
	"testing"

	internalabi "github.com/anthony-chaudhary/fak/internal/abi"
	pkgabi "github.com/anthony-chaudhary/fak/pkg/abi"
)

func findRepoRoot() string {
	_, file, _, _ := runtime.Caller(0)
	// file is .../pkg/abi/parity_test.go -> repo root is two levels up
	return filepath.Clean(filepath.Join(filepath.Dir(file), "..", ".."))
}

func extractExportedIdents(t *testing.T, path string) map[string]string {
	fset := token.NewFileSet()
	node, err := parser.ParseFile(fset, path, nil, 0)
	if err != nil {
		t.Fatalf("parser.ParseFile(%s): %v", path, err)
	}

	idents := make(map[string]string)
	for _, decl := range node.Decls {
		gen, ok := decl.(*ast.GenDecl)
		if !ok {
			if fn, ok := decl.(*ast.FuncDecl); ok && fn.Name.IsExported() {
				idents[fn.Name.Name] = "func"
			}
			continue
		}
		for _, spec := range gen.Specs {
			switch s := spec.(type) {
			case *ast.ValueSpec:
				kind := "var"
				if gen.Tok == token.CONST {
					kind = "const"
				}
				for _, name := range s.Names {
					if name.IsExported() {
						idents[name.Name] = kind
					}
				}
			case *ast.TypeSpec:
				if s.Name.IsExported() {
					idents[s.Name.Name] = "type"
				}
			}
		}
	}
	return idents
}

func TestABIParityWithInternalABI(t *testing.T) {
	root := findRepoRoot()
	reasonsPath := filepath.Join(root, "internal", "abi", "reasons.go")
	denyrulesPath := filepath.Join(root, "internal", "abi", "denyrules.go")
	pkgAbiPath := filepath.Join(root, "pkg", "abi", "abi.go")

	reasonsIdents := extractExportedIdents(t, reasonsPath)
	denyrulesIdents := extractExportedIdents(t, denyrulesPath)
	pkgAbiIdents := extractExportedIdents(t, pkgAbiPath)

	// 1. Verify AST export parity from reasons.go
	for ident, kind := range reasonsIdents {
		if _, ok := pkgAbiIdents[ident]; !ok {
			t.Errorf("pkg/abi/abi.go missing export %s %s from internal/abi/reasons.go", kind, ident)
		}
	}

	// 2. Verify AST export parity from denyrules.go
	for ident, kind := range denyrulesIdents {
		if _, ok := pkgAbiIdents[ident]; !ok {
			t.Errorf("pkg/abi/abi.go missing export %s %s from internal/abi/denyrules.go", kind, ident)
		}
	}

	// 3. Verify Value & Behavior Parity for Core Reasons
	if pkgabi.CoreReasonCount != internalabi.CoreReasonCount {
		t.Errorf("CoreReasonCount mismatch: pkg/abi=%d, internal/abi=%d", pkgabi.CoreReasonCount, internalabi.CoreReasonCount)
	}
	if !reflect.DeepEqual(pkgabi.ReasonNames(), internalabi.ReasonNames()) {
		t.Errorf("ReasonNames mismatch:\npkg/abi:      %v\ninternal/abi: %v", pkgabi.ReasonNames(), internalabi.ReasonNames())
	}
	for _, name := range internalabi.ReasonNames() {
		pkgCode, pkgOk := pkgabi.ReasonByName(name)
		intCode, intOk := internalabi.ReasonByName(name)
		if !pkgOk || !intOk || pkgCode != intCode {
			t.Errorf("ReasonByName(%q) mismatch: pkg/abi=(%v, %v), internal/abi=(%v, %v)", name, pkgCode, pkgOk, intCode, intOk)
		}
		if pkgabi.ReasonName(pkgCode) != internalabi.ReasonName(intCode) {
			t.Errorf("ReasonName mismatch for code %v: pkg/abi=%q, internal/abi=%q", pkgCode, pkgabi.ReasonName(pkgCode), internalabi.ReasonName(intCode))
		}
	}

	// 4. Verify Value & Behavior Parity for Deny Rules
	if pkgabi.MetaDenyRule != internalabi.MetaDenyRule {
		t.Errorf("MetaDenyRule mismatch: pkg/abi=%q, internal/abi=%q", pkgabi.MetaDenyRule, internalabi.MetaDenyRule)
	}
	if !reflect.DeepEqual(pkgabi.DenyRuleIDs(), internalabi.DenyRuleIDs()) {
		t.Errorf("DenyRuleIDs mismatch:\npkg/abi:      %v\ninternal/abi: %v", pkgabi.DenyRuleIDs(), internalabi.DenyRuleIDs())
	}
	for _, id := range internalabi.DenyRuleIDs() {
		pkgID, pkgOk := pkgabi.DenyRuleID(id)
		intID, intOk := internalabi.DenyRuleID(id)
		if !pkgOk || !intOk || pkgID != intID {
			t.Errorf("DenyRuleID(%q) mismatch: pkg/abi=(%q, %v), internal/abi=(%q, %v)", id, pkgID, pkgOk, intID, intOk)
		}
	}
}
