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

// registerTestAdjudicator registers adj on the process-global abi chain for the
// lifetime of t. The chain is snapshotted before the registration and restored on
// t's cleanup (#3948), so the registration cannot leak into a sibling test and test
// order cannot change adjudicator state. See abi.SaveAdjudicatorsForTest for why the
// restore is a snapshot rather than abi.ResetForTest.
func registerTestAdjudicator(t testing.TB, rank int, adj abi.Adjudicator) {
	t.Helper()
	restore := abi.SaveAdjudicatorsForTest()
	t.Cleanup(restore)
	abi.RegisterAdjudicator(rank, adj)
}

// TestAdjudicatorRegistrationsAreIsolated is the grep gate for #3948, tightened to
// per registration: every abi.RegisterAdjudicator call in a gateway test file must be
// the one inside registerTestAdjudicator. A direct call anywhere else is reported by
// line, so a new unisolated registration fails even in a file that already contains a
// reset elsewhere. The check walks the AST, so comments and strings cannot satisfy it.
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
			// Alias-aware: the receiver is matched against the identifiers this file binds
			// to internal/abi, so `ab.RegisterAdjudicator` is caught like `abi.RegisterAdjudicator`.
			if x, ok := sel.X.(*ast.Ident); ok && abiNames[x.Name] {
				t.Errorf("%s: direct %s.RegisterAdjudicator; use registerTestAdjudicator(t, rank, adj) so the registration is restored on cleanup", fset.Position(call.Pos()), x.Name)
			}
			return true
		})
	}
}

// abiImportNames returns the identifiers under which file binds the internal/abi package:
// the package name for an unaliased import, or the alias for an aliased one. Dot and blank
// imports bind no selector and are skipped. Resolution is by import path, mirroring
// architest's abiImportNames, so renaming the import cannot dodge the gate.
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
