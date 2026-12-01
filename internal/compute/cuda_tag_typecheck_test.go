package compute

import (
	"errors"
	"fmt"
	"go/ast"
	"go/build"
	"go/parser"
	"go/token"
	"go/types"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"testing"
)

// cudaTagTypeChecker type-checks module packages from source as
// `GOOS=<goos> go build -tags cuda` would select them, with no cgo, gcc or nvcc.
// `import "C"` is faked (types.Config.FakeImportC): every C.x reference is
// accepted unchecked, and so is any Go expression that consumes a C value
// (go/types suppresses errors on invalid operands). Go-to-Go declarations,
// signatures and call sites are checked for real, in the package and in its
// cuda-tagged tests. That covers the Go half of the cuda build (duplicate or
// undefined symbols, wrong arity, wrong argument types) that otherwise first
// shows up post-push in cuda-build.yml. C prototypes, Go/C value types and
// .cu/.cuh kernels stay with tools/cuda_abi_parity.py, cgo and nvcc.
//
// Every module package reached is checked with function bodies, as the cuda
// build compiles them. The standard library and required modules are checked
// bodiless with cgo off; their pure-Go fallbacks carry the same exported API,
// and nothing outside the module is reported.
type cudaTagTypeChecker struct {
	root, modPath, goVersion string
	goroot                   string
	requires                 map[string]string // module path -> version, from go.mod
	fset                     *token.FileSet
	modCtxt, extCtxt         build.Context
	noBodies                 bool                      // re-check of external-test dependents
	pkgs                     map[string]*types.Package // by package dir; nil while in progress
	report                   func(error)
}

func newCUDATagTypeChecker(root, goos string, report func(error)) (*cudaTagTypeChecker, error) {
	modPath, goVersion, requires, err := cudaTagReadGoMod(filepath.Join(root, "go.mod"))
	if err != nil {
		return nil, err
	}
	goroot, err := cudaTagGOROOT()
	if err != nil {
		return nil, err
	}
	if goroot == "" {
		return nil, errors.New("go env GOROOT is empty")
	}
	modCtxt := build.Default
	modCtxt.GOROOT = goroot
	modCtxt.GOOS, modCtxt.GOARCH, modCtxt.CgoEnabled = goos, "amd64", true
	modCtxt.BuildTags = []string{"cuda"}
	extCtxt := modCtxt
	extCtxt.CgoEnabled, extCtxt.BuildTags = false, nil
	return &cudaTagTypeChecker{
		root: root, modPath: modPath, goVersion: goVersion,
		goroot: goroot, requires: requires,
		fset: token.NewFileSet(), modCtxt: modCtxt, extCtxt: extCtxt,
		pkgs: map[string]*types.Package{}, report: report,
	}, nil
}

// cudaTagReadGoMod returns the module path, the go directive as a go/types
// version ("go1.26.0") and every required module version.
func cudaTagReadGoMod(path string) (modPath, goVersion string, requires map[string]string, err error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return "", "", nil, err
	}
	requires = map[string]string{}
	inBlock := false
	for _, line := range strings.Split(string(b), "\n") {
		if i := strings.Index(line, "//"); i >= 0 {
			line = line[:i]
		}
		f := strings.Fields(line)
		switch {
		case len(f) == 0:
		case inBlock && f[0] == ")":
			inBlock = false
		case inBlock && len(f) == 2:
			requires[f[0]] = f[1]
		case f[0] == "require" && len(f) == 2 && f[1] == "(":
			inBlock = true
		case f[0] == "require" && len(f) == 3:
			requires[f[1]] = f[2]
		case f[0] == "module" && len(f) == 2:
			modPath = strings.Trim(f[1], `"`)
		case f[0] == "go" && len(f) == 2:
			goVersion = "go" + f[1]
		}
	}
	if modPath == "" {
		return "", "", nil, errors.New(path + ": no module directive")
	}
	return modPath, goVersion, requires, nil
}

// cudaTagGoEnv returns a lookup that asks the go command for key at most once
// per test binary, preferring the environment variable when it is set.
func cudaTagGoEnv(key string) func() (string, error) {
	return sync.OnceValues(func() (string, error) {
		if v := os.Getenv(key); v != "" {
			return v, nil
		}
		out, err := exec.Command("go", "env", key).Output()
		if err != nil {
			return "", fmt.Errorf("go env %s: %w", key, err)
		}
		return strings.TrimSpace(string(out)), nil
	})
}

// cudaTagModCache is only consulted when a required module is imported.
// cudaTagGOROOT comes from the go command: build.Default.GOROOT is empty in a
// test binary built with -trimpath.
var (
	cudaTagModCache = cudaTagGoEnv("GOMODCACHE")
	cudaTagGOROOT   = cudaTagGoEnv("GOROOT")
)

func (c *cudaTagTypeChecker) inModule(path string) bool {
	return path == c.modPath || strings.HasPrefix(path, c.modPath+"/")
}

// resolve finds the directory for an import path without invoking the go
// command per package: the module itself, then required modules in the module
// cache, then GOROOT (with GOROOT's vendor tree for standard-library importers).
func (c *cudaTagTypeChecker) resolve(path, srcDir string) (*build.Package, error) {
	ctxt := &c.extCtxt
	dir := ""
	if c.inModule(path) {
		ctxt = &c.modCtxt
		dir = filepath.Join(c.root, filepath.FromSlash(strings.TrimPrefix(path, c.modPath)))
	} else {
		best := ""
		for mod := range c.requires {
			if (path == mod || strings.HasPrefix(path, mod+"/")) && len(mod) > len(best) {
				best = mod
			}
		}
		if best != "" {
			modCache, err := cudaTagModCache()
			if err != nil {
				return nil, err
			}
			rest := cudaTagEscapeModPath(best) + "@" + cudaTagEscapeModPath(c.requires[best]) + strings.TrimPrefix(path, best)
			dir = filepath.Join(modCache, filepath.FromSlash(rest))
		}
	}
	if dir == "" {
		std := filepath.Join(c.goroot, "src")
		dir = filepath.Join(std, filepath.FromSlash(path))
		if rel, err := filepath.Rel(std, srcDir); err == nil && !strings.HasPrefix(rel, "..") {
			v := filepath.Join(std, "vendor", filepath.FromSlash(path))
			if st, err := os.Stat(v); err == nil && st.IsDir() {
				dir, path = v, "vendor/"+path
			}
		}
	}
	bp, err := ctxt.ImportDir(dir, 0)
	if bp != nil {
		bp.ImportPath = path
	}
	return bp, err
}

// cudaTagEscapeModPath applies the module cache's case encoding ("A" -> "!a")
// to a module path or version.
func cudaTagEscapeModPath(p string) string {
	var b strings.Builder
	for _, r := range p {
		if 'A' <= r && r <= 'Z' {
			b.WriteByte('!')
			r += 'a' - 'A'
		}
		b.WriteRune(r)
	}
	return b.String()
}

func (c *cudaTagTypeChecker) Import(path string) (*types.Package, error) {
	return c.ImportFrom(path, c.root, 0)
}

func (c *cudaTagTypeChecker) ImportFrom(path, srcDir string, _ types.ImportMode) (*types.Package, error) {
	if path == "unsafe" {
		return types.Unsafe, nil
	}
	bp, err := c.resolve(path, srcDir)
	if err != nil {
		return nil, err
	}
	return c.check(bp)
}

// check type-checks one selected package once, as importers see it (no test
// files). Module packages are checked with function bodies and report errors.
func (c *cudaTagTypeChecker) check(bp *build.Package) (*types.Package, error) {
	if p, ok := c.pkgs[bp.Dir]; ok {
		if p == nil {
			return nil, errors.New("import cycle through " + bp.ImportPath)
		}
		return p, nil
	}
	c.pkgs[bp.Dir] = nil
	pkg, err := c.checkFiles(c, bp.ImportPath, bp.Dir, c.inModule(bp.ImportPath) && !c.noBodies, bp.GoFiles, bp.CgoFiles)
	if err != nil {
		return nil, err
	}
	c.pkgs[bp.Dir] = pkg
	return pkg, nil
}

// checkTests type-checks the test variants `go vet -tags cuda` also checks:
// the package with its in-package _test.go files, and the external _test
// package. As in the go tool, every package the external test reaches that
// itself imports the package under test is re-checked against the test
// variant (bodiless; its own errors were already reported).
func (c *cudaTagTypeChecker) checkTests(bp *build.Package) error {
	if len(bp.TestGoFiles) == 0 && len(bp.XTestGoFiles) == 0 {
		return nil
	}
	ptest, err := c.checkFiles(c, bp.ImportPath, bp.Dir, true, bp.GoFiles, bp.CgoFiles, bp.TestGoFiles)
	if err != nil || len(bp.XTestGoFiles) == 0 {
		return err
	}
	tc := *c
	tc.noBodies = true
	tc.pkgs = map[string]*types.Package{bp.Dir: ptest}
	reaches := map[*types.Package]bool{}
	var reach func(p *types.Package) bool
	reach = func(p *types.Package) bool {
		if v, ok := reaches[p]; ok {
			return v
		}
		reaches[p] = false
		for _, imp := range p.Imports() {
			if imp.Path() == bp.ImportPath || reach(imp) {
				reaches[p] = true
				break
			}
		}
		return reaches[p]
	}
	for dir, p := range c.pkgs {
		if p != nil && dir != bp.Dir && !reach(p) {
			tc.pkgs[dir] = p
		}
	}
	_, err = c.checkFiles(&tc, bp.ImportPath+"_test", bp.Dir, true, bp.XTestGoFiles)
	return err
}

// checkFiles type-checks the listed files of dir as package path, resolving
// imports through imp.
func (c *cudaTagTypeChecker) checkFiles(imp types.Importer, path, dir string, full bool, lists ...[]string) (*types.Package, error) {
	var names []string
	for _, l := range lists {
		names = append(names, l...)
	}
	sort.Strings(names)
	mode := parser.SkipObjectResolution
	if full {
		mode |= parser.ParseComments
	}
	var files []*ast.File
	for _, n := range names {
		f, err := parser.ParseFile(c.fset, filepath.Join(dir, n), nil, mode)
		if err != nil {
			return nil, err
		}
		files = append(files, f)
	}
	own := c.inModule(path)
	var errs []types.Error
	conf := types.Config{
		Importer:         imp,
		FakeImportC:      true,
		IgnoreFuncBodies: !full,
		Sizes:            types.SizesFor("gc", "amd64"),
		Error: func(err error) {
			var te types.Error
			if own && errors.As(err, &te) {
				errs = append(errs, te)
			}
		},
	}
	if own {
		conf.GoVersion = c.goVersion
	}
	pkg, _ := conf.Check(path, c.fset, files, nil)
	// A type declared over a C type (`type Status C.int`) has an invalid
	// underlying type under FakeImportC, so go/types rejects constants and
	// conversions that cgo accepts. Drop errors that name such a type.
	var cTyped []string
	for _, name := range pkg.Scope().Names() {
		if tn, ok := pkg.Scope().Lookup(name).(*types.TypeName); ok && tn.Type().Underlying() == types.Typ[types.Invalid] {
			cTyped = append(cTyped, name)
		}
	}
	for _, te := range errs {
		if !cudaTagMentionsAny(te.Msg, cTyped) {
			c.report(te)
		}
	}
	return pkg, nil
}

// cudaTagMentionsAny reports whether msg contains any of names as a whole
// identifier.
func cudaTagMentionsAny(msg string, names []string) bool {
	isIdent := func(r byte) bool {
		return r == '_' || r >= '0' && r <= '9' || r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= 0x80
	}
	for _, n := range names {
		for i := 0; ; {
			j := strings.Index(msg[i:], n)
			if j < 0 {
				break
			}
			j += i
			end := j + len(n)
			if (j == 0 || !isIdent(msg[j-1])) && (end == len(msg) || !isIdent(msg[end])) {
				return true
			}
			i = end
		}
	}
	return false
}

// cudaTagTypeErrors type-checks the module packages at rels (slash paths under
// root), with their test variants, as `GOOS=goos go vet -tags cuda` would and
// returns every type error once, with positions relative to root.
func cudaTagTypeErrors(root, goos string, rels ...string) ([]string, error) {
	var errs []string
	seen := map[string]bool{}
	c, err := newCUDATagTypeChecker(root, goos, func(err error) {
		msg := err.Error()
		var te types.Error
		if errors.As(err, &te) {
			pos := te.Fset.Position(te.Pos)
			if r, rerr := filepath.Rel(root, pos.Filename); rerr == nil {
				pos.Filename = filepath.ToSlash(r)
			}
			msg = pos.String() + ": " + te.Msg
		}
		// FakeImportC gives C.x an invalid type, and go/types still reports a
		// few follow-on uses of such values (an element of a []C.uint32_t).
		// A genuine invalid type always has its own primary error.
		if strings.Contains(msg, "invalid type") || seen[msg] {
			return
		}
		seen[msg] = true
		errs = append(errs, msg)
	})
	if err != nil {
		return nil, err
	}
	for _, rel := range rels {
		bp, err := c.resolve(c.modPath+"/"+rel, root)
		if err != nil {
			return nil, err
		}
		if _, err := c.check(bp); err != nil {
			return nil, err
		}
		if err := c.checkTests(bp); err != nil {
			return nil, err
		}
	}
	return errs, nil
}

// TestCUDATagGoTypeCheck is the pre-land stand-in for the Go half of
// cuda-build.yml (`go vet -tags cuda ./internal/compute/ ./internal/model/`):
// it type-checks both packages as the cuda build selects them for linux and
// windows, with no cgo toolchain or CUDA toolkit on the host.
//
// fak-test:runtime slow est=35s lane=default
func TestCUDATagGoTypeCheck(t *testing.T) {
	t.Parallel()

	root, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	for _, goos := range []string{"linux", "windows"} {
		t.Run(goos, func(t *testing.T) {
			t.Parallel()
			errs, err := cudaTagTypeErrors(root, goos, "internal/compute", "internal/model")
			if err != nil {
				t.Fatalf("type-check -tags cuda (%s): %v", goos, err)
			}
			for _, e := range errs {
				t.Errorf("GOOS=%s go build -tags cuda breaks: %s", goos, e)
			}
		})
	}
}

// TestCUDATagTypeCheckCatchesGoBreaks pins the break classes the checker
// exists for on a throwaway module: each mutation must be reported, cgo
// references must not be, and tag/GOOS selection must match the go tool.
//
// fak-test:runtime medium est=10s lane=default
func TestCUDATagTypeCheckCatchesGoBreaks(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	write := func(name, body string) {
		p := filepath.Join(dir, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("go.mod", "module example.com/m\n\ngo 1.26.0\n")
	write("q/q.go", "package q\n\nfunc Q(n int) int { return n }\n")
	// A cgo file in the shape of cuda.go: C types, C calls, and a Go wrapper.
	// It imports no standard library, so each check below stays sub-second;
	// TestCUDATagGoTypeCheck covers GOROOT and module-cache resolution.
	write("p/cuda.go", `//go:build cuda

package p

/*
#include <stdint.h>
int fcuda_rows(uint32_t* ids, int n);
*/
import "C"

import "example.com/m/q"

func cudaRun(n int, name string) error {
	ids := make([]C.uint32_t, n)
	got := int(C.fcuda_rows(&ids[0], C.int(n)))
	_ = uint32(ids[0])
	_ = name
	_ = q.Q(got)
	return nil
}

// A Go type over a C type: cgo accepts untyped constants for it.
type cudaStatus C.int

func cudaOK() cudaStatus { return 0 }
`)
	// The non-cuda stub has a different signature and must not be selected.
	write("p/stub.go", "//go:build !cuda\n\npackage p\n\nfunc cudaRun() {}\n")
	write("p/use.go", "//go:build cuda\n\npackage p\n\nfunc use() error { return cudaRun(1, \"x\") }\n")

	check := func(goos string) []string {
		t.Helper()
		errs, err := cudaTagTypeErrors(dir, goos, "p")
		if err != nil {
			t.Fatalf("type-check %s: %v", goos, err)
		}
		return errs
	}
	if errs := check("linux"); len(errs) != 0 {
		t.Fatalf("clean cuda package reported %v", errs)
	}

	breaks := []struct{ name, body, want string }{
		{"arity", "func brokenArity() error { return cudaRun(1) }", "not enough arguments"},
		{"argtype", "func brokenType() error { return cudaRun(\"1\", \"x\") }", "cannot use"},
		{"undefined", "func brokenUndef() error { return cudaMissing(1) }", "undefined: cudaMissing"},
		{"dup", "func cudaRun(n int, name string) error { return nil }", "cudaRun redeclared"},
		{"depsig", "import \"example.com/m/q\"\n\nfunc brokenDep() int { return q.Q(\"x\") }", "cannot use"},
	}
	for _, b := range breaks {
		write("p/broken.go", "//go:build cuda\n\npackage p\n\n"+b.body+"\n")
		errs := check("linux")
		if len(errs) == 0 || !strings.Contains(strings.Join(errs, "\n"), b.want) {
			t.Errorf("%s: errors %v, want one containing %q", b.name, errs, b.want)
		}
	}
	if err := os.Remove(filepath.Join(dir, "p", "broken.go")); err != nil {
		t.Fatal(err)
	}

	// A body-level break in a cuda-tagged file of an imported module package
	// fails `go build -tags cuda` of the importer too.
	write("q/q_cuda.go", "//go:build cuda\n\npackage q\n\nfunc qCUDA() { unused := 1 }\n")
	if errs := check("linux"); !strings.Contains(strings.Join(errs, "\n"), "declared and not used: unused") {
		t.Errorf("dependency body break: errors %v, want declared and not used", errs)
	}
	if err := os.Remove(filepath.Join(dir, "q", "q_cuda.go")); err != nil {
		t.Fatal(err)
	}

	// cuda-tagged tests are part of `go vet -tags cuda`: a stale call in an
	// in-package test and in an external test package are both reported.
	for _, tc := range []struct{ name, body, want string }{
		{"p/broken_test.go", "//go:build cuda\n\npackage p\n\nfunc helper() error { return cudaRenamed(1, \"x\") }\n", "undefined: cudaRenamed"},
		{"p/x_test.go", "//go:build cuda\n\npackage p_test\n\nimport \"example.com/m/p\"\n\nvar _ = p.Exported(1)\n", "not enough arguments"},
	} {
		write("p/export_test.go", "//go:build cuda\n\npackage p\n\nfunc Exported(n int, s string) error { return cudaRun(n, s) }\n")
		write(tc.name, tc.body)
		errs := check("linux")
		if !strings.Contains(strings.Join(errs, "\n"), tc.want) {
			t.Errorf("%s: errors %v, want one containing %q", tc.name, errs, tc.want)
		}
		if err := os.Remove(filepath.Join(dir, filepath.FromSlash(tc.name))); err != nil {
			t.Fatal(err)
		}
	}
	if errs := check("linux"); len(errs) != 0 {
		t.Fatalf("clean cuda package with tests reported %v", errs)
	}

	// A windows-only cuda file is checked for windows and skipped for linux.
	write("p/cuda_windows.go", "//go:build cuda\n\npackage p\n\nfunc winOnly() error { return cudaRun(1) }\n")
	if errs := check("linux"); len(errs) != 0 {
		t.Errorf("linux selected the windows-only file: %v", errs)
	}
	if errs := check("windows"); !strings.Contains(strings.Join(errs, "\n"), "not enough arguments") {
		t.Errorf("windows missed the broken windows-only cuda file: %v", errs)
	}
}
