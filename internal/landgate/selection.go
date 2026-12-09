package landgate

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

type ReaderRun struct {
	Pkg   string
	Tests []string
	Run   string
	Why   string
}

const maxRunPattern = 8000

// ReaderRuns pins each reader package to the tests that read a changed path.
func ReaderRuns(dir string, paths []string, pkgs []string) ([]ReaderRun, error) {
	needles := readerNeedles(paths)
	runs := make([]ReaderRun, 0, len(pkgs))
	for _, pkg := range pkgs {
		sel, err := packageSelection(dir, pkg, needles)
		if err != nil {
			return nil, err
		}
		switch {
		case sel.whole != "":
			runs = append(runs, ReaderRun{Pkg: pkg, Why: sel.whole})
		case len(sel.tests) > 0:
			runs = append(runs, ReaderRun{Pkg: pkg, Tests: sel.tests, Run: runPattern(sel.tests)})
		}
	}
	return runs, nil
}

func budgetPlan(plan []ReaderRun, budget int) ([]ReaderRun, []string) {
	if len(plan) <= budget {
		return plan, nil
	}
	kept := make([]ReaderRun, 0, budget)
	keep := map[string]bool{}
	for _, wantWhole := range []bool{false, true} {
		for _, r := range plan {
			if len(kept) < budget && (len(r.Tests) == 0) == wantWhole {
				kept = append(kept, r)
				keep[r.Pkg] = true
			}
		}
	}
	var unchecked []string
	for _, r := range plan {
		if !keep[r.Pkg] {
			unchecked = append(unchecked, r.Pkg)
		}
	}
	sort.Slice(kept, func(i, j int) bool { return kept[i].Pkg < kept[j].Pkg })
	sort.Strings(unchecked)
	return kept, unchecked
}

// readerNeedles is the full path plus a distinctive basename for each path.
func readerNeedles(paths []string) []string {
	seen := map[string]bool{}
	var out []string
	add := func(s string) {
		if !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	for _, p := range paths {
		add(p)
		if b := path.Base(p); len(b) >= minBasenameNeedle && path.Ext(b) != "" {
			add(b)
		}
	}
	return out
}

type selection struct {
	tests []string
	whole string
}

type declNode struct {
	file     string
	test     bool
	testFunc string
	names    []string
	refs     map[string]bool
	hit      bool
}

func packageSelection(dir, pkg string, needles []string) (selection, error) {
	pkgDir := filepath.Join(dir, filepath.FromSlash(strings.TrimPrefix(pkg, "./")))
	entries, err := os.ReadDir(pkgDir)
	if err != nil {
		return selection{}, fmt.Errorf("read reader package %s: %w", pkg, err)
	}
	fset := token.NewFileSet()
	var nodes []*declNode
	files := map[string]bool{}
	constrained := map[string]bool{}
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".go") {
			continue
		}
		src, err := os.ReadFile(filepath.Join(pkgDir, name))
		if err != nil {
			return selection{}, fmt.Errorf("read %s/%s: %w", pkg, name, err)
		}
		files[name] = true
		f, err := parser.ParseFile(fset, name, src, parser.ParseComments|parser.SkipObjectResolution)
		if err != nil {
			if containsAny(string(src), needles) {
				return selection{whole: name + " names the path and does not parse"}, nil
			}
			continue
		}
		for _, cg := range f.Comments {
			for _, c := range cg.List {
				if c.Pos() < f.Package && (strings.HasPrefix(c.Text, "//go:build") || strings.HasPrefix(c.Text, "// +build")) {
					constrained[name] = true
				}
				if strings.HasPrefix(c.Text, "//go:embed") && containsAny(c.Text, needles) {
					return selection{whole: name + " embeds the path"}, nil
				}
			}
		}
		nodes = append(nodes, fileDecls(f, name, needles)...)
	}
	return closeOver(nodes, files, constrained), nil
}

func fileDecls(f *ast.File, name string, needles []string) []*declNode {
	test := strings.HasSuffix(name, "_test.go")
	var out []*declNode
	for _, d := range f.Decls {
		n := &declNode{file: name, test: test, refs: map[string]bool{}}
		switch d := d.(type) {
		case *ast.FuncDecl:
			n.names = []string{d.Name.Name}
			if test && d.Recv == nil && isTestName(d.Name.Name) {
				n.testFunc = d.Name.Name
			}
		case *ast.GenDecl:
			if d.Tok == token.IMPORT {
				continue
			}
			for _, s := range d.Specs {
				switch s := s.(type) {
				case *ast.ValueSpec:
					for _, id := range s.Names {
						if id.Name != "_" {
							n.names = append(n.names, id.Name)
						}
					}
				case *ast.TypeSpec:
					if s.Name.Name != "_" {
						n.names = append(n.names, s.Name.Name)
					}
				}
			}
		}
		ast.Inspect(d, func(x ast.Node) bool {
			switch x := x.(type) {
			case *ast.Ident:
				n.refs[x.Name] = true
			case *ast.BasicLit:
				if x.Kind == token.STRING && containsAny(x.Value, needles) {
					n.hit = true
				}
			}
			return true
		})
		out = append(out, n)
	}
	return out
}

func isTestName(name string) bool {
	if name == "TestMain" || !strings.HasPrefix(name, "Test") {
		return false
	}
	return len(name) == 4 || name[4] < 'a' || name[4] > 'z'
}

func closeOver(nodes []*declNode, files, constrained map[string]bool) selection {
	seeds := map[string]bool{}
	selected := map[string]bool{}
	firstHit := ""
	for _, n := range nodes {
		if !n.hit {
			continue
		}
		if firstHit == "" {
			firstHit = n.file
		}
		if constrained[n.file] {
			return selection{whole: n.file + " names the path under a build constraint"}
		}
		if n.testFunc != "" {
			selected[n.testFunc] = true
			continue
		}
		if len(n.names) == 0 || n.names[0] == "TestMain" || n.names[0] == "init" {
			return selection{whole: n.file + " names the path in TestMain, init or an unnamed declaration"}
		}
		for _, name := range n.names {
			seeds[name] = true
		}
		if sib := strings.TrimSuffix(n.file, ".go") + "_test.go"; !n.test && files[sib] {
			for _, m := range nodes {
				if m.file == sib && m.testFunc != "" {
					selected[m.testFunc] = true
				}
			}
		}
	}
	if firstHit == "" {
		return selection{}
	}
	for changed := true; changed; {
		changed = false
		for _, n := range nodes {
			if n.testFunc != "" || !refsAny(n.refs, seeds) {
				continue
			}
			if len(n.names) == 0 || n.names[0] == "TestMain" || n.names[0] == "init" {
				return selection{whole: n.file + " reaches the path from TestMain, init or an unnamed declaration"}
			}
			for _, name := range n.names {
				if !seeds[name] {
					seeds[name] = true
					changed = true
				}
			}
		}
	}
	for _, n := range nodes {
		if n.testFunc != "" && refsAny(n.refs, seeds) {
			selected[n.testFunc] = true
		}
	}
	if len(selected) == 0 {
		return selection{whole: firstHit + " names the path but no test reaches it by name"}
	}
	for _, n := range nodes {
		if n.testFunc != "" && selected[n.testFunc] && constrained[n.file] {
			return selection{whole: n.file + " holds a selected test under a build constraint"}
		}
	}
	tests := make([]string, 0, len(selected))
	for t := range selected {
		tests = append(tests, t)
	}
	sort.Strings(tests)
	return selection{tests: tests}
}

func refsAny(refs, seeds map[string]bool) bool {
	for s := range seeds {
		if refs[s] {
			return true
		}
	}
	return false
}

func containsAny(s string, needles []string) bool {
	for _, n := range needles {
		if strings.Contains(s, n) {
			return true
		}
	}
	return false
}

// runPattern is an anchored -run regexp naming exactly the given tests.
func runPattern(names []string) string {
	quoted := make([]string, 0, len(names))
	for _, n := range names {
		quoted = append(quoted, regexp.QuoteMeta(n))
	}
	return "^(?:" + strings.Join(quoted, "|") + ")$"
}

func runReaders(goTest GoTestFunc, dir string, plan []ReaderRun) (bool, string) {
	ok := true
	var transcript strings.Builder
	run := func(pkgs []string, pattern string) {
		pass, out := goTest(dir, pkgs, pattern)
		ok = ok && pass
		transcript.WriteString(out)
	}
	var whole, batch, names []string
	flush := func() {
		if len(batch) > 0 {
			run(batch, runPattern(uniqueStrings(names)))
		}
		batch, names = nil, nil
	}
	for _, r := range plan {
		if len(r.Tests) == 0 {
			whole = append(whole, r.Pkg)
			continue
		}
		if len(batch) > 0 && len(runPattern(uniqueStrings(append(append([]string(nil), names...), r.Tests...)))) > maxRunPattern {
			flush()
		}
		batch = append(batch, r.Pkg)
		names = append(names, r.Tests...)
	}
	flush()
	if len(whole) > 0 {
		run(whole, "")
	}
	return ok, transcript.String()
}

// planPkgs lists the packages of a plan in plan order.
func planPkgs(plan []ReaderRun) []string {
	out := make([]string, 0, len(plan))
	for _, r := range plan {
		out = append(out, r.Pkg)
	}
	return out
}

func boundedList(names []string, limit int) string {
	if len(names) <= limit {
		return strings.Join(names, ", ")
	}
	return strings.Join(names[:limit], ", ") + fmt.Sprintf(", ... (+%d more)", len(names)-limit)
}
