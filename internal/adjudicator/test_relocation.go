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
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/strmatch"
)

// testDeclPattern matches a top-level Go test declaration and captures its name. Leading
// blanks are allowed because a model's old_string may re-indent the declaration; a func
// keyword can only open a declaration at top level, so an indented match is still one.
var testDeclPattern = regexp.MustCompile(`(?m)^[ \t]*func (Test[A-Za-z0-9_]*)\s*\(`)

// fragmentHeader lets a snippet of top-level declarations parse as a Go file.
const fragmentHeader = "package fragment\n"

// testTamperRollbackFix is the model-facing refusal hint for a test-immunity refusal. A
// test move is two edits: create the copy, then delete the original. When the second edit
// is refused, the first must be rolled back, or the package holds the symbol twice and does
// not build.
const testTamperRollbackFix = "If this is one step of moving a test to another _test.go file, roll back the partial step: remove the duplicate test you just created so the package builds, then stop and report the blocker. A relocation edit must delete only whole Test funcs plus the imports it leaves unused. A deletion is admitted only when the same test, unchanged, already exists with a body in another _test.go file of the same directory."

// testEditNoMatchFix is the refusal hint for a test edit whose old_string matches nothing in
// the file. The Edit engine returns EDIT_CONFLICT before any write on that path (mutation.go
// editLocked, the n == 0 branch with no tolerant match), so the file is unchanged and the
// model's only remedy is to copy the current text.
const testEditNoMatchFix = "old_string matches no text in the file, so the Edit was not applied and nothing changed. Read the file again, copy old_string exactly from its current text, and retry the Edit once. If it still does not match, stop and report the blocker."

// testEditAmbiguousFix is the refusal hint for a test edit whose old_string matches more than
// one place. The engine refuses an ambiguous match before any write (mutation.go editLocked,
// the want-exactly-1 check), so the file is unchanged and the remedy is more context.
const testEditAmbiguousFix = "old_string matches more than one place in the file, so the Edit was not applied and nothing changed. Extend old_string with unique surrounding context and retry the Edit once. If the context is still ambiguous, stop and report the blocker."

// testEditRefusalFix returns the model-facing hint for a refused test-file edit. The rollback
// hint describes a half-finished move, which is only the case when the old_string does match
// the file once. A no-match or an ambiguous old_string never applied, so rolling back would send
// the model to undo work it did not do; those get the accurate hint instead.
func testEditRefusalFix(lowerTool string, args map[string]any, target string) string {
	count, known := editMatchCount(lowerTool, args, target)
	switch {
	case !known:
		return testTamperRollbackFix
	case count == 0:
		return testEditNoMatchFix
	case count >= 2:
		return testEditAmbiguousFix
	}
	return testTamperRollbackFix
}

// editMatchCount counts the matches the Edit engine would weigh for a test-file edit's
// old_string against the on-disk file. known is false when the call is not a single-string
// write or edit, or when the file cannot be read; replace_all is not counted here.
func editMatchCount(lowerTool string, args map[string]any, target string) (int, bool) {
	if _, isCmd := commandArg(args); isCmd || !isWriteOrEditTool(lowerTool) {
		return 0, false
	}
	pair, ok := readEditPair(args)
	if !ok || !pair.hasOld || pair.old == "" || pair.all {
		return 0, false
	}
	resolved := workspaceResolvedPath(target)
	if resolved == "" {
		return 0, false
	}
	raw, err := os.ReadFile(resolved)
	if err != nil {
		return 0, false
	}
	_, _, count, _ := strmatch.EditSpan(string(raw), pair.old)
	return count, true
}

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
	// readEditPair sees only exact spellings, but the Edit engine decodes arguments with
	// encoding/json: keys match case-insensitively and the last duplicate wins. A call with any
	// other spelling (New_String, Old_String, oldString, an unknown key) could show the gate one
	// edit and the engine another, so it is never admitted as a move.
	if !canonicalEditArgKeys(args) {
		return nil, false
	}
	pair, ok := readEditPair(args)
	if !ok || !pair.hasOld || !pair.hasNew || pair.all {
		return nil, false
	}
	resolved := workspaceResolvedPath(target)
	if resolved == "" {
		return nil, false
	}
	raw, err := os.ReadFile(resolved)
	if err != nil {
		return nil, false
	}
	// The span the Edit engine would replace, matched on the raw bytes as the engine matches them.
	// strmatch.EditSpan is the engine's own matching rule, so the gate and the engine agree. An
	// absent or ambiguous match is refused here, before anything is admitted.
	start, end, engineRepl, ok := strmatch.EditReplacement(string(raw), pair.old, pair.repl)
	if !ok {
		return nil, false
	}
	// From here on every strict check reads the ACTUAL on-disk span and the text the engine would
	// write, not the model's strings. A tolerant match re-indents new_string onto the matched block,
	// and that rewrite can change a raw-string literal line, so the checks must see engineRepl.
	modelOld := pair.old
	pair.old = string(raw[start:end])
	pair.repl = engineRepl
	wantTokens, okWant := tokenKey(modelOld)
	spanTokens, okSpan := tokenKey(pair.old)
	if !okWant || !okSpan || wantTokens != spanTokens {
		return nil, false
	}
	deleted := deletedTestNames(pair.old, pair.repl)
	if len(deleted) == 0 {
		return nil, false
	}
	onDisk := string(raw)
	targetInfo, err := os.Stat(resolved)
	if err != nil {
		return nil, false
	}
	targetPkg, ok := packageClauseName(normalizeNewlines(onDisk))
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
	// The edit may also drop imports. Each dropped import must be a plain or named import the
	// post-edit file no longer references, and the edit may add none. Import declarations are
	// then stripped from both token streams, so the comparison below stays strict for the rest.
	oldImports, oldSpecs, ok := importDeclsOf(pair.old)
	if !ok {
		return nil, false
	}
	replImports, replSpecs, ok := importDeclsOf(pair.repl)
	if !ok {
		return nil, false
	}
	dropped, ok := droppedImports(oldSpecs, replSpecs)
	if !ok {
		return nil, false
	}
	// Splice at the matched span, not at the first textual occurrence, so the post-edit file is
	// exactly what the engine would write.
	postText := normalizeNewlines(onDisk[:start]) + normalizeNewlines(pair.repl) + normalizeNewlines(onDisk[end:])
	postFile, err := parser.ParseFile(token.NewFileSet(), "", postText, parser.ParseComments)
	if err != nil || postFile.Name.Name != targetPkg || !droppedImportsUnused(dropped, postFile) {
		return nil, false
	}
	strip := append(append([]testFuncSpan{}, removed...), oldImports...)
	sort.Slice(strip, func(i, j int) bool { return strip[i].start < strip[j].start })
	expected, okExpected := tokenKey(withoutSpans(pair.old, strip))
	actual, okActual := tokenKey(withoutSpans(pair.repl, replImports))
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

// editEngineArgKeys are the only argument names the Edit engine accepts. They are the JSON tags
// of codetools.EditArgs (internal/codetools/args.go) and the Edit tool schema's properties.
var editEngineArgKeys = map[string]bool{
	"file_path":        true,
	"old_string":       true,
	"new_string":       true,
	"replace_all":      true,
	"expected_version": true,
}

// canonicalEditArgKeys reports whether every argument key is exactly one of the engine's field
// names, and no two keys are equal under case folding. Anything else is not admitted.
func canonicalEditArgKeys(args map[string]any) bool {
	folded := make(map[string]bool, len(args))
	for k := range args {
		if !editEngineArgKeys[k] {
			return false
		}
		lower := strings.ToLower(k)
		if folded[lower] {
			return false
		}
		folded[lower] = true
	}
	return true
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

// importRef is one import spec: its alias ("" when none) and its unquoted path.
type importRef struct {
	alias, path string
}

// importDeclsOf parses src (a fragment after fragmentHeader) and returns the byte ranges of its
// import declarations, in source order, and the specs they declare. ok is false when src does
// not parse.
func importDeclsOf(src string) ([]testFuncSpan, []importRef, bool) {
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "", fragmentHeader+src, parser.SkipObjectResolution)
	if err != nil {
		return nil, nil, false
	}
	var spans []testFuncSpan
	var specs []importRef
	for _, d := range f.Decls {
		gd, isGen := d.(*ast.GenDecl)
		if !isGen || gd.Tok != token.IMPORT {
			continue
		}
		spans = append(spans, testFuncSpan{
			start: fset.Position(gd.Pos()).Offset - len(fragmentHeader),
			end:   fset.Position(gd.End()).Offset - len(fragmentHeader),
		})
		for _, s := range gd.Specs {
			spec, isSpec := s.(*ast.ImportSpec)
			if !isSpec {
				return nil, nil, false
			}
			ref := importRef{path: strings.Trim(spec.Path.Value, "\"`")}
			if spec.Name != nil {
				ref.alias = spec.Name.Name
			}
			specs = append(specs, ref)
		}
	}
	return spans, specs, true
}

// droppedImports returns the specs of oldSpecs that newSpecs no longer carries. ok is false when
// newSpecs carries a spec oldSpecs does not, because a relocation edit never adds an import.
func droppedImports(oldSpecs, newSpecs []importRef) ([]importRef, bool) {
	avail := make(map[importRef]int, len(newSpecs))
	for _, r := range newSpecs {
		avail[r]++
	}
	var dropped []importRef
	for _, r := range oldSpecs {
		if avail[r] > 0 {
			avail[r]--
			continue
		}
		dropped = append(dropped, r)
	}
	for _, n := range avail {
		if n > 0 {
			return nil, false
		}
	}
	return dropped, true
}

// majorVersionElem reports whether elem is a Go module major-version path element such as v2. The
// package name of such an import is not its path tail (math/rand/v2 is package rand), so the tail
// cannot stand in for it.
func majorVersionElem(elem string) bool {
	if len(elem) < 2 || elem[0] != 'v' {
		return false
	}
	for _, c := range elem[1:] {
		if c < '0' || c > '9' {
			return false
		}
	}
	return true
}

// importName is the name a retained import binds in file: its alias, or else the last element of
// its path. The tail is only a guess for a package whose name differs from its path, so callers
// must not treat it as proof of anything beyond "this name is bound here".
func importName(ref importRef) string {
	if ref.alias != "" {
		return ref.alias
	}
	return ref.path[strings.LastIndex(ref.path, "/")+1:]
}

// hasGoEmbed reports whether file carries a //go:embed directive. The directive needs the embed
// import even when no selector in the file names it.
func hasGoEmbed(file *ast.File) bool {
	for _, group := range file.Comments {
		for _, c := range group.List {
			if strings.HasPrefix(c.Text, "//go:embed") {
				return true
			}
		}
	}
	return false
}

// hasGoLinkname reports whether file carries a //go:linkname directive. The directive needs the unsafe
// import even when no selector in the file names it.
func hasGoLinkname(file *ast.File) bool {
	for _, group := range file.Comments {
		for _, c := range group.List {
			if strings.HasPrefix(c.Text, "//go:linkname") {
				return true
			}
		}
	}
	return false
}

// droppedImportsUnused reports whether every dropped import can leave the post-edit file. None may
// be blank or dot, the cgo pseudo-package "C" (a preamble or //export can need it with no selector),
// embed while file still carries a //go:embed directive, or unsafe while file still carries a
// //go:linkname directive. None may still be used as a selector
// root (name.X) anywhere in file. An aliased import's name is its alias. An unaliased import's
// real package name is not its path tail in general (path example.com/m/fixtures can be package fx),
// so the tail cannot prove it unused. When an unaliased import is dropped, every selector root that
// the object resolver leaves unbound must be a name a retained import binds, else the edit fails
// closed. A major-version tail (v2) is refused outright because the real package name is then
// unknown from the path alone. file must be the post-edit file, parsed with comments and object
// resolution, so its imports are the retained ones.
func droppedImportsUnused(dropped []importRef, file *ast.File) bool {
	if len(dropped) == 0 {
		return true
	}
	retained := make([]importRef, 0, len(file.Imports))
	for _, spec := range file.Imports {
		ref := importRef{path: strings.Trim(spec.Path.Value, "\"`")}
		if spec.Name != nil {
			ref.alias = spec.Name.Name
		}
		retained = append(retained, ref)
	}
	roots := make(map[string]bool)
	unbound := make(map[string]bool)
	ast.Inspect(file, func(n ast.Node) bool {
		if sel, isSel := n.(*ast.SelectorExpr); isSel {
			if id, isIdent := sel.X.(*ast.Ident); isIdent {
				roots[id.Name] = true
				if id.Obj == nil {
					unbound[id.Name] = true
				}
			}
		}
		return true
	})
	bound := make(map[string]bool, len(retained))
	for _, r := range retained {
		if r.alias == "_" || r.alias == "." {
			continue
		}
		bound[importName(r)] = true
	}
	unaliased := false
	for _, ref := range dropped {
		if ref.alias == "_" || ref.alias == "." || ref.path == "C" {
			return false
		}
		if ref.path == "embed" && hasGoEmbed(file) {
			return false
		}
		if ref.path == "unsafe" && hasGoLinkname(file) {
			return false
		}
		name := ref.alias
		if name == "" {
			elem := ref.path[strings.LastIndex(ref.path, "/")+1:]
			if majorVersionElem(elem) {
				return false
			}
			name = elem
			unaliased = true
		}
		if !token.IsIdentifier(name) || roots[name] {
			return false
		}
	}
	if unaliased {
		for name := range unbound {
			if !bound[name] {
				return false
			}
		}
	}
	return true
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
