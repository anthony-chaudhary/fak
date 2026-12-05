package gateway

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const gatewayGrammarForbiddenName = "Router"

var forwardingBoundaryMethods = []string{"Complete", "Model"}

var retiredGatewayNames = []string{"Router", "RouterConfig", "NewRouter", "DefaultRouterConfig", "ReplicaRouter", "NewReplicaRouter"}

func TestGatewayGrammarNoForwardingBoundaryNamedRouter(t *testing.T) {
	dir := gatewayPackageDir(t)
	fset := token.NewFileSet()

	fileOf := map[string]string{} // type name -> declaring file
	methods := map[string]map[string]bool{}
	constructors := map[string]string{} // func name -> declaring file

	pkgs, err := parser.ParseDir(fset, dir, func(fi os.FileInfo) bool {
		return !strings.HasSuffix(fi.Name(), "_test.go")
	}, 0)
	if err != nil {
		t.Fatalf("parse %s: %v", dir, err)
	}
	for _, pkg := range pkgs {
		for fileName, file := range pkg.Files {
			base := filepath.Base(fileName)
			for _, decl := range file.Decls {
				switch d := decl.(type) {
				case *ast.GenDecl:
					if d.Tok != token.TYPE {
						continue
					}
					for _, spec := range d.Specs {
						ts, ok := spec.(*ast.TypeSpec)
						if !ok {
							continue
						}
						fileOf[ts.Name.Name] = base
					}
				case *ast.FuncDecl:
					if d.Recv == nil {
						constructors[d.Name.Name] = base
						continue
					}
					for _, field := range d.Recv.List {
						for _, name := range receiverTypeNames(field.Type) {
							if methods[name] == nil {
								methods[name] = map[string]bool{}
							}
							methods[name][d.Name.Name] = true
						}
					}
				}
			}
		}
	}
	if len(fileOf) == 0 {
		t.Fatalf("parsed no type declarations in %s — the witness would pass vacuously", dir)
	}

	forwarding := 0
	for name := range fileOf {
		if !implementsForwardingBoundary(methods[name]) {
			continue
		}
		forwarding++
		if name == gatewayGrammarForbiddenName || strings.HasSuffix(name, gatewayGrammarForbiddenName) {
			t.Errorf("%s declares forwarding boundary %s: it implements the agent.Planner dispatch contract (Complete+Model) yet is named with the decision noun `%s`. Rule 1: a type that forwards a live request is a boundary — name it proxy/front/boundary/dispatch, never router",
				fileOf[name], name, gatewayGrammarForbiddenName)
		}
	}
	if forwarding == 0 {
		t.Fatalf("found no forwarding boundary in package gateway — the rule-1 half of this witness would pass vacuously; expected at least ReplicaDispatch")
	}

	for _, retired := range retiredGatewayNames {
		if _, ok := fileOf[retired]; ok {
			t.Errorf("%s re-declares type %s, a name this sweep retired: a bare `Router`-family type must not live in `package gateway` (rule 3) and a forwarding boundary must not be named `ReplicaRouter` (rule 1)",
				fileOf[retired], retired)
		}
		if _, ok := constructors[retired]; ok {
			t.Errorf("%s re-declares constructor %s, a name this sweep retired", constructors[retired], retired)
		}
	}

	if _, ok := fileOf["ReplicaDispatch"]; !ok {
		t.Errorf("type ReplicaDispatch is missing: rule 1 names the replica forwarding boundary for its dispatch role, and deleting it would make this witness vacuous rather than green")
	}
	if !implementsForwardingBoundary(methods["ReplicaDispatch"]) {
		t.Errorf("ReplicaDispatch does not implement the agent.Planner dispatch contract (Complete+Model) — it is no longer the forwarding boundary the taxonomy names")
	}
	if _, ok := fileOf["TierPolicy"]; !ok {
		t.Errorf("type TierPolicy is missing: rule 3 names the pure tier-selection decision for the decision it makes")
	}
	if implementsForwardingBoundary(methods["TierPolicy"]) {
		t.Errorf("TierPolicy implements the agent.Planner dispatch contract (Complete+Model): a type that forwards live turns is a boundary under rule 1, not a decision")
	}
}

func implementsForwardingBoundary(methodSet map[string]bool) bool {
	for _, m := range forwardingBoundaryMethods {
		if !methodSet[m] {
			return false
		}
	}
	return true
}

func receiverTypeNames(expr ast.Expr) []string {
	switch e := expr.(type) {
	case *ast.StarExpr:
		return receiverTypeNames(e.X)
	case *ast.IndexExpr:
		return receiverTypeNames(e.X)
	case *ast.IndexListExpr:
		return receiverTypeNames(e.X)
	case *ast.Ident:
		return []string{e.Name}
	case *ast.SelectorExpr:
		return []string{e.Sel.Name}
	}
	return nil
}

func gatewayPackageDir(t *testing.T) string {
	t.Helper()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatalf("getwd: %v", err)
	}
	return wd
}
