package abi

import (
	"bytes"
	"context"
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestSaveAdjudicatorsForTestHasNoProductionCallers (#3948) is the architest rule that
// keeps SaveAdjudicatorsForTest test-only in effect. Only _test.go files may call it, and
// the walk covers the whole module, not just internal/: a production caller under cmd/,
// pkg/ or tools/ is as much a bypass as one under internal/. The definition in registry.go
// is the single allowed non-test mention. Hidden directories (.git, .worktrees, .claude)
// and testdata are not module source and are skipped. The check walks the AST, so comments
// and strings cannot satisfy it. The runtime guard (testing.Testing()) is the second line of
// defence for any caller the walk does not reach.
func TestSaveAdjudicatorsForTestHasNoProductionCallers(t *testing.T) {
	const name = "SaveAdjudicatorsForTest"
	moduleRoot, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatalf("resolve module root: %v", err)
	}
	fset := token.NewFileSet()
	err = filepath.WalkDir(moduleRoot, func(path string, d fs.DirEntry, werr error) error {
		if werr != nil {
			return werr
		}
		if d.IsDir() {
			if d.Name() == "testdata" || strings.HasPrefix(d.Name(), ".") {
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
			return nil
		}
		if filepath.Base(path) == "registry.go" && filepath.Base(filepath.Dir(path)) == "abi" {
			return nil // the definition itself
		}
		src, rerr := os.ReadFile(path)
		if rerr != nil {
			return rerr
		}
		if !bytes.Contains(src, []byte(name)) {
			return nil // cheap prefilter; the AST walk below decides
		}
		file, perr := parser.ParseFile(fset, path, src, 0)
		if perr != nil {
			return perr
		}
		ast.Inspect(file, func(n ast.Node) bool {
			switch x := n.(type) {
			case *ast.Ident:
				if x.Name == name {
					t.Errorf("%s: non-test reference to %s; it is test-only (see abi/registry.go)", fset.Position(x.Pos()), name)
				}
			case *ast.SelectorExpr:
				if x.Sel.Name == name {
					t.Errorf("%s: non-test reference to %s; it is test-only (see abi/registry.go)", fset.Position(x.Pos()), name)
				}
			}
			return true
		})
		return nil
	})
	if err != nil {
		t.Fatalf("walk internal tree: %v", err)
	}
}

// TestSaveAdjudicatorsForTestRestoresChain documents the contract the test-only helper
// keeps: a save/restore pair undoes exactly the registrations made between them.
func TestSaveAdjudicatorsForTestRestoresChain(t *testing.T) {
	before := len(Adjudicators())
	restore := SaveAdjudicatorsForTest()
	RegisterAdjudicator(500, noopTestAdj{})
	if got := len(Adjudicators()); got != before+1 {
		t.Fatalf("after register: %d adjudicators, want %d", got, before+1)
	}
	restore()
	if got := len(Adjudicators()); got != before {
		t.Fatalf("after restore: %d adjudicators, want %d", got, before)
	}
}

type noopTestAdj struct{}

func (noopTestAdj) Caps() []Capability { return nil }
func (noopTestAdj) Adjudicate(_ context.Context, _ *ToolCall) Verdict {
	return Verdict{Kind: VerdictDefer, By: "noop-test"}
}
