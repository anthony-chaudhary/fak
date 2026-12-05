package gateway

import (
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"sort"
	"strings"
	"testing"
)

var nativeEntryPoints = []string{"serveNativeMessages", "serveNativeMessagesStream", "handleFakAgentSessions"}

var proseNoteHelpers = []string{
	"adjudicationNote",
	"prependAdjudicationContentNote",
	"denySummary",
	"livelockInBandNote",
	"renderRefusalNotes",
	"prependTextBlock",
}

type callGraph map[string]map[string]bool

func buildGatewayCallGraph(t *testing.T) callGraph {
	t.Helper()
	fset := token.NewFileSet()
	pkgs, err := parser.ParseDir(fset, ".", func(fi fs.FileInfo) bool {
		return !strings.HasSuffix(fi.Name(), "_test.go")
	}, 0)
	if err != nil {
		t.Fatalf("parse package sources: %v", err)
	}
	pkg, ok := pkgs["gateway"]
	if !ok {
		t.Fatalf("package gateway not found in parsed sources")
	}

	local := map[string]bool{}
	for _, file := range pkg.Files {
		for _, decl := range file.Decls {
			if fn, ok := decl.(*ast.FuncDecl); ok {
				local[fn.Name.Name] = true
			}
		}
	}

	g := callGraph{}
	for _, file := range pkg.Files {
		imports := importNames(file)
		for _, decl := range file.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok || fn.Body == nil {
				continue
			}
			if g[fn.Name.Name] == nil {
				g[fn.Name.Name] = map[string]bool{}
			}
			ast.Inspect(fn.Body, func(n ast.Node) bool {
				call, ok := n.(*ast.CallExpr)
				if !ok {
					return true
				}
				switch callee := call.Fun.(type) {
				case *ast.Ident:
					if local[callee.Name] {
						g[fn.Name.Name][callee.Name] = true
					}
				case *ast.SelectorExpr:
					if x, ok := callee.X.(*ast.Ident); ok && imports[x.Name] {
						return true
					}
					if local[callee.Sel.Name] {
						g[fn.Name.Name][callee.Sel.Name] = true
					}
				}
				return true
			})
		}
	}
	return g
}

func importNames(file *ast.File) map[string]bool {
	names := map[string]bool{}
	for _, imp := range file.Imports {
		name := ""
		if imp.Name != nil {
			name = imp.Name.Name
		} else {
			path := strings.Trim(imp.Path.Value, `"`)
			if i := strings.LastIndex(path, "/"); i >= 0 {
				name = path[i+1:]
			} else {
				name = path
			}
		}
		names[name] = true
	}
	return names
}

func sortedCallees(m map[string]bool) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func reachPath(g callGraph, start, target string) []string {
	if start == target {
		return []string{start}
	}
	prev := map[string]string{start: ""}
	queue := []string{start}
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		for _, next := range sortedCallees(g[cur]) {
			if _, seen := prev[next]; seen {
				continue
			}
			prev[next] = cur
			if next == target {
				chain := []string{next}
				for at := cur; at != ""; at = prev[at] {
					chain = append([]string{at}, chain...)
				}
				return chain
			}
			queue = append(queue, next)
		}
	}
	return nil
}

func TestNativePathHasNoProseAdjudicationNote(t *testing.T) {
	g := buildGatewayCallGraph(t)

	for _, entry := range nativeEntryPoints {
		callees, ok := g[entry]
		if !ok {
			t.Fatalf("native entry point %q not found in the package call graph — "+
				"the owned loop was renamed and this witness no longer guards it", entry)
		}
		if len(callees) == 0 {
			t.Fatalf("native entry point %q has no package-local callees — buildGatewayCallGraph "+
				"did not read its body, so the unreachability assertions below are vacuous", entry)
		}
		for _, helper := range proseNoteHelpers {
			if path := reachPath(g, entry, helper); path != nil {
				t.Errorf("owned loop reaches the proxy-only prose note helper %q:\n\t%s\n"+
					"the native path must author a typed agent.ToolReceipt on the originating "+
					"call ID (#2414), never splice a \"[fak] ...\" note into the model's own voice",
					helper, strings.Join(path, " -> "))
			}
		}
	}
}

func TestProxyPathStillReachesAdjudicationNote(t *testing.T) {
	g := buildGatewayCallGraph(t)
	if path := reachPath(g, "completeAnthropicTurn", "adjudicationNote"); path == nil {
		t.Fatalf("the proxy buffered turn no longer reaches adjudicationNote — either the " +
			"compatibility shim was dropped or buildGatewayCallGraph is broken, which would " +
			"make TestNativePathHasNoProseAdjudicationNote pass vacuously")
	}
}

func TestNativeNoteIsolationRefusalNotesNoRunnableGuardCommands(t *testing.T) {
	cases := []struct {
		reason string
		tool   string
	}{
		{"DEFAULT_DENY", "exec_command"},
		{"POLICY_BLOCK", "rm_rf"},
	}
	for _, tc := range cases {
		adj := ToolAdjudication{
			Tool:     tc.tool,
			Admitted: false,
			Verdict: WireVerdict{
				Kind:        "DENY",
				Reason:      tc.reason,
				Disposition: "TERMINAL",
			},
		}

		notes, _ := renderRefusalNotes(adj)
		if strings.Contains(notes, "fak guard allow") {
			t.Errorf("renderRefusalNotes(%s) contains runnable 'fak guard allow': %q", tc.reason, notes)
		}
		if strings.Contains(notes, "`fak guard") {
			t.Errorf("renderRefusalNotes(%s) contains backtick 'fak guard': %q", tc.reason, notes)
		}

		result := deniedToolResult(adj)
		if strings.Contains(result, "fak guard allow") {
			t.Errorf("deniedToolResult(%s) contains runnable 'fak guard allow': %q", tc.reason, result)
		}
		if strings.Contains(result, "`fak guard") {
			t.Errorf("deniedToolResult(%s) contains backtick 'fak guard': %q", tc.reason, result)
		}
	}
}
