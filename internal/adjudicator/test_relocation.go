package adjudicator

import (
	"go/ast"
	"go/build"
	"go/parser"
	"go/scanner"
	"go/token"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

// testDeclPattern matches a top-level Go test declaration and captures its name.
var testDeclPattern = regexp.MustCompile(`(?m)^func (Test[A-Za-z0-9_]*)\s*\(`)

// fragmentHeader lets a snippet of top-level declarations parse as a Go file.
const fragmentHeader = "package fragment\n"

// testTamperRollbackFix is the model-facing refusal hint for a test-immunity refusal. A
// test move is two edits: create the copy, then delete the original. When the second edit
// is refused, the first must be rolled back, or the package holds the symbol twice and does
// not build.
const testTamperRollbackFix = "If this is one step of moving a test to another _test.go file, roll back the partial step: remove the duplicate test you just created so the package builds, then stop and report the blocker. A deletion is admitted only when the same test, unchanged, already exists with a body in another _test.go file of the same directory."

// relocatedTestDeletion reports whether an edit is one step of moving tests to another file.
// The edit must delete whole top-level Test functions and change nothing else: the new text
// must equal the old text with exactly those functions removed. Each deleted function must
// already exist, byte-for-byte up to tokens, with a non-empty body in another _test.go file
// of the same directory, and the deleted text must really be in the target on disk. Any
// other shape (a write, a shell command, a replace-all, a deletion with no surviving copy,
// a target that is not a _test.go file) stays refused.
func relocatedTestDeletion(lowerTool string, args map[string]any, target string) bool {
	_, ok := relocatedTestCopies(lowerTool, args, target)
	return ok
}

// relocatedTestCopies is relocatedTestDeletion that also names the surviving copy of each
// deleted test. A move admitted here leaves those copies as the only tests left to run, so
// the caller binds them: the session that authored a copy may not gut it afterwards.
func relocatedTestCopies(lowerTool string, args map[string]any, target string) ([]string, bool) {
	if _, isCmd := commandArg(args); isCmd || !isWriteOrEditTool(lowerTool) {
		return nil, false
	}
	if !strings.HasSuffix(strings.ToLower(filepath.Base(target)), "_test.go") {
		return nil, false
	}
	pair, ok := readEditPair(args)
	if !ok || !pair.hasOld || !pair.hasNew || pair.all {
		return nil, false
	}
	deleted := deletedTestNames(pair.old, pair.repl)
	if len(deleted) == 0 {
		return nil, false
	}
	resolved := workspaceResolvedPath(target)
	if resolved == "" {
		return nil, false
	}
	onDisk, err := os.ReadFile(resolved)
	if err != nil || !strings.Contains(normalizeNewlines(string(onDisk)), normalizeNewlines(pair.old)) {
		return nil, false
	}
	targetInfo, err := os.Stat(resolved)
	if err != nil {
		return nil, false
	}
	targetPkg, ok := packageClauseName(normalizeNewlines(string(onDisk)))
	if !ok {
		return nil, false
	}
	oldFuncs, ok := testFuncSpans(pair.old, fragmentHeader)
	if !ok {
		return nil, false
	}
	vanished := make(map[string]bool, len(deleted))
	for _, name := range deleted {
		vanished[name] = true
	}
	var removed []testFuncSpan
	found := make(map[string]bool, len(vanished))
	for _, sp := range oldFuncs {
		if vanished[sp.name] {
			removed = append(removed, sp)
			found[sp.name] = true
		}
	}
	if len(found) != len(vanished) {
		return nil, false
	}
	expected, okExpected := tokenKey(withoutSpans(pair.old, removed))
	actual, okActual := tokenKey(pair.repl)
	if !okExpected || !okActual || expected != actual {
		return nil, false
	}
	dir := filepath.Dir(resolved)
	copies := make([]string, 0, len(removed))
	for _, sp := range removed {
		if !sp.hasBody {
			return nil, false
		}
		want, ok := tokenKey(pair.old[sp.start:sp.end])
		if !ok {
			return nil, false
		}
		survivor, ok := testCopyInDir(dir, targetInfo, targetPkg, sp.name, want)
		if !ok {
			return nil, false
		}
		copies = append(copies, survivor)
	}
	return copies, true
}

// deletedTestNames lists the test functions declared in oldText that repl does not declare.
func deletedTestNames(oldText, repl string) []string {
	kept := make(map[string]bool)
	for _, m := range testDeclPattern.FindAllStringSubmatch(repl, -1) {
		kept[m[1]] = true
	}
	var out []string
	seen := make(map[string]bool)
	for _, m := range testDeclPattern.FindAllStringSubmatch(oldText, -1) {
		if name := m[1]; !kept[name] && !seen[name] {
			seen[name] = true
			out = append(out, name)
		}
	}
	return out
}

// unconstrainedBuildTargets are the platforms a relocated test must still build on. The host
// default is checked as well, separately, in copyIsUnconstrained.
var unconstrainedBuildTargets = []struct{ goos, goarch string }{
	{"linux", "amd64"},
	{"darwin", "arm64"},
	{"windows", "amd64"},
}

// testCopyInDir returns the path of another _test.go file in dir that declares test func name
// with a non-empty body whose tokens equal want, with ok true. The copy must be unconstrained
// (see copyIsUnconstrained), carry no build constraint line in its header, import no cgo
// pseudo-package "C" (a cgo file breaks the whole test package), and declare the package pkg
// of the target. The target is skipped by file identity, not by name, so a
// case-variant path cannot count as its own copy. Any read or parse error refuses the copy.
func testCopyInDir(dir string, target os.FileInfo, pkg, name, want string) (string, bool) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return "", false
	}
	for _, e := range entries {
		n := e.Name()
		if e.IsDir() || !strings.HasSuffix(strings.ToLower(n), "_test.go") {
			continue
		}
		// A copy that some platform would not compile (a //go:build constraint or a GOOS/GOARCH
		// filename suffix) does not run everywhere, so it cannot relocate a test.
		if !copyIsUnconstrained(dir, n) {
			continue
		}
		path := filepath.Join(dir, n)
		info, err := os.Stat(path)
		if err != nil || os.SameFile(info, target) {
			continue
		}
		data, err := os.ReadFile(path)
		if err != nil {
			continue
		}
		file, err := parser.ParseFile(token.NewFileSet(), path, data, parser.ParseComments)
		if err != nil || file.Name.Name != pkg || carriesBuildConstraint(file) || importsCgo(file) {
			continue
		}
		spans, ok := testFuncSpans(string(data), "")
		if !ok {
			continue
		}
		for _, sp := range spans {
			if sp.name != name || !sp.hasBody {
				continue
			}
			if key, ok := tokenKey(string(data[sp.start:sp.end])); ok && key == want {
				return path, true
			}
		}
	}
	return "", false
}

// copyIsUnconstrained reports whether dir/name is compiled by the host build context and by
// every platform in unconstrainedBuildTargets. A GOOS or GOARCH filename suffix or a build
// constraint excludes a file from some platform, so such a file fails for at least one of them.
// Any error fails closed.
func copyIsUnconstrained(dir, name string) bool {
	if matched, err := build.Default.MatchFile(dir, name); err != nil || !matched {
		return false
	}
	for _, t := range unconstrainedBuildTargets {
		bc := build.Default
		bc.GOOS = t.goos
		bc.GOARCH = t.goarch
		if matched, err := bc.MatchFile(dir, name); err != nil || !matched {
			return false
		}
	}
	return true
}

// carriesBuildConstraint reports whether a //go:build or // +build line sits in the file header,
// before the package clause, where the go command reads its constraints.
func carriesBuildConstraint(file *ast.File) bool {
	for _, group := range file.Comments {
		if group.Pos() >= file.Package {
			break
		}
		for _, c := range group.List {
			text := strings.TrimSpace(strings.TrimPrefix(c.Text, "//"))
			if strings.HasPrefix(text, "go:build") || strings.HasPrefix(text, "+build") {
				return true
			}
		}
	}
	return false
}

// importsCgo reports whether file imports the cgo pseudo-package "C", in any spelling (plain,
// aliased, or raw string). A test file that uses cgo fails the whole test package to build, so it
// cannot stand in for a relocated test.
func importsCgo(file *ast.File) bool {
	for _, imp := range file.Imports {
		if strings.Trim(imp.Path.Value, "\"`") == "C" {
			return true
		}
	}
	return false
}

// packageClauseName returns the package name that src declares. ok is false when src has no
// readable package clause.
func packageClauseName(src string) (string, bool) {
	f, err := parser.ParseFile(token.NewFileSet(), "", src, parser.PackageClauseOnly)
	if err != nil || f.Name == nil {
		return "", false
	}
	return f.Name.Name, true
}

// testFuncSpan is one top-level, receiver-free Test function: its name, its byte range in
// the parsed text (header excluded), and whether its body holds at least one statement.
type testFuncSpan struct {
	name       string
	start, end int
	hasBody    bool
}

// testFuncSpans parses src (a complete file when header is empty, otherwise a fragment
// after header) and returns its top-level Test functions. ok is false when src does not parse.
func testFuncSpans(src, header string) ([]testFuncSpan, bool) {
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "", header+src, parser.SkipObjectResolution)
	if err != nil {
		return nil, false
	}
	var out []testFuncSpan
	for _, d := range f.Decls {
		fd, isFunc := d.(*ast.FuncDecl)
		if !isFunc || fd.Recv != nil || fd.Body == nil || !strings.HasPrefix(fd.Name.Name, "Test") {
			continue
		}
		out = append(out, testFuncSpan{
			name:    fd.Name.Name,
			start:   fset.Position(fd.Pos()).Offset - len(header),
			end:     fset.Position(fd.End()).Offset - len(header),
			hasBody: len(fd.Body.List) > 0,
		})
	}
	return out, true
}

// withoutSpans returns src with the byte ranges of spans removed. spans must be in source order.
func withoutSpans(src string, spans []testFuncSpan) string {
	var b strings.Builder
	prev := 0
	for _, sp := range spans {
		b.WriteString(src[prev:sp.start])
		prev = sp.end
	}
	b.WriteString(src[prev:])
	return b.String()
}

// tokenKey is the token stream of src with layout, comments, and automatic semicolons
// dropped. Equal keys differ only in formatting, so a reformatted move matches while any
// changed identifier, operator, or literal does not. ok is false when src has scan errors.
func tokenKey(src string) (string, bool) {
	fset := token.NewFileSet()
	file := fset.AddFile("", fset.Base(), len(src))
	var s scanner.Scanner
	bad := false
	s.Init(file, []byte(src), func(token.Position, string) { bad = true }, 0)
	var b strings.Builder
	for {
		_, tok, lit := s.Scan()
		if tok == token.EOF {
			break
		}
		if tok == token.SEMICOLON {
			lit = ""
		}
		b.WriteString(tok.String())
		b.WriteString(lit)
		b.WriteByte(0)
	}
	return b.String(), !bad
}

func normalizeNewlines(s string) string {
	return strings.ReplaceAll(s, "\r\n", "\n")
}
