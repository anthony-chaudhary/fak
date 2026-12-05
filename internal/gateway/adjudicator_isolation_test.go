package gateway

import (
	"go/ast"
	"go/parser"
	"go/token"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

func registerTestAdjudicator(t testing.TB, rank int, adj abi.Adjudicator) {
	t.Helper()
	restore := abi.SaveAdjudicatorsForTest()
	t.Cleanup(restore)
	abi.RegisterAdjudicator(rank, adj)
}

func TestAdjudicatorRegistrationsAreIsolated(t *testing.T) {
	files, err := filepath.Glob("*_test.go")
	if err != nil {
		t.Fatalf("glob test files: %v", err)
	}
	fset := token.NewFileSet()
	for _, f := range files {
		if f == "adjudicator_isolation_test.go" {
			continue
		}
		file, err := parser.ParseFile(fset, f, nil, 0)
		if err != nil {
			t.Fatalf("parse %s: %v", f, err)
		}
		abiNames := abiImportNames(file)
		ast.Inspect(file, func(n ast.Node) bool {
			call, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			sel, ok := call.Fun.(*ast.SelectorExpr)
			if !ok || sel.Sel.Name != "RegisterAdjudicator" {
				return true
			}
			if x, ok := sel.X.(*ast.Ident); ok && abiNames[x.Name] {
				t.Errorf("%s: direct %s.RegisterAdjudicator; use registerTestAdjudicator(t, rank, adj) so the registration is restored on cleanup", fset.Position(call.Pos()), x.Name)
			}
			return true
		})
	}
}

func abiImportNames(file *ast.File) map[string]bool {
	names := map[string]bool{}
	for _, imp := range file.Imports {
		p, err := strconv.Unquote(imp.Path.Value)
		if err != nil || !(p == "internal/abi" || strings.HasSuffix(p, "/internal/abi")) {
			continue
		}
		name := "abi"
		if imp.Name != nil {
			name = imp.Name.Name
		}
		if name == "_" || name == "." {
			continue
		}
		names[name] = true
	}
	return names
}
