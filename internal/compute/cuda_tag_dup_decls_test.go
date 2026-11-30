package compute

import (
	"go/ast"
	"go/build"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"
)

// dupGoDecls parses the named Go files (all in one directory) and returns one
// message per top-level identifier or method declared more than once in the same
// package. It needs no cgo, no nvcc and no CUDA headers, so it can stand in for the
// post-push `-tags cuda` compile on any host.
func dupGoDecls(dir string, names []string) ([]string, error) {
	fset := token.NewFileSet()
	type site struct{ pkg, key string }
	first := map[site]string{}
	var dups []string
	sort.Strings(names)
	for _, n := range names {
		f, err := parser.ParseFile(fset, filepath.Join(dir, n), nil, parser.SkipObjectResolution)
		if err != nil {
			return nil, err
		}
		pkg := f.Name.Name
		note := func(key string, pos token.Pos) {
			if key == "_" || key == "init" {
				return
			}
			s := site{pkg, key}
			where := n + ":" + strconv.Itoa(fset.Position(pos).Line)
			if prev, ok := first[s]; ok {
				dups = append(dups, key+" declared at "+prev+" and "+where)
				return
			}
			first[s] = where
		}
		for _, d := range f.Decls {
			switch d := d.(type) {
			case *ast.FuncDecl:
				key := d.Name.Name
				if d.Recv != nil && len(d.Recv.List) == 1 {
					key = recvName(d.Recv.List[0].Type) + "." + key
				}
				if d.Name.Name == "init" && d.Recv == nil {
					continue
				}
				note(key, d.Name.Pos())
			case *ast.GenDecl:
				for _, sp := range d.Specs {
					switch sp := sp.(type) {
					case *ast.TypeSpec:
						note(sp.Name.Name, sp.Name.Pos())
					case *ast.ValueSpec:
						for _, id := range sp.Names {
							note(id.Name, id.Pos())
						}
					}
				}
			}
		}
	}
	return dups, nil
}

func recvName(e ast.Expr) string {
	switch t := e.(type) {
	case *ast.StarExpr:
		return recvName(t.X)
	case *ast.IndexExpr:
		return recvName(t.X)
	case *ast.IndexListExpr:
		return recvName(t.X)
	case *ast.Ident:
		return t.Name
	}
	return "?"
}

// taggedGoFiles lists the .go files in dir that the go tool would select for the given
// GOOS and build tags, with cgo treated as available.
func taggedGoFiles(dir, goos string, tags []string) ([]string, error) {
	ctxt := build.Default
	ctxt.GOOS, ctxt.GOARCH, ctxt.CgoEnabled, ctxt.BuildTags = goos, "amd64", true, tags
	ents, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var out []string
	for _, e := range ents {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".go") {
			continue
		}
		ok, err := ctxt.MatchFile(dir, e.Name())
		if err != nil {
			return nil, err
		}
		if ok {
			out = append(out, e.Name())
		}
	}
	return out, nil
}

// fak-test:runtime fast est=300ms lane=default
func TestCUDATagNoDuplicateGoDeclarations(t *testing.T) {
	t.Parallel()

	for _, goos := range []string{"linux", "windows"} {
		files, err := taggedGoFiles(".", goos, []string{"cuda"})
		if err != nil {
			t.Fatalf("select cuda-tagged files (%s): %v", goos, err)
		}
		dups, err := dupGoDecls(".", files)
		if err != nil {
			t.Fatalf("parse cuda-tagged files (%s): %v", goos, err)
		}
		for _, d := range dups {
			t.Errorf("-tags cuda (%s) build breaks: %s", goos, d)
		}
	}
}

// fak-test:runtime fast est=20ms lane=default
func TestCUDATagDuplicateDeclDetectorCatchesReintroducedDup(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	write := func(name, body string) {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	// The shape of the f0c7fbb07e break: one function defined in two cuda-tagged
	// files of the same package, plus an untagged file that must not be selected.
	write("a.go", "//go:build cuda\n\npackage p\n\nfunc ink2NVFP4SlabEnabled() bool { return true }\n")
	write("b.go", "//go:build cuda\n\npackage p\n\nfunc ink2NVFP4SlabEnabled() bool { return false }\n")
	write("c.go", "//go:build !cuda\n\npackage p\n\nfunc ink2NVFP4SlabEnabled() bool { return false }\n")
	write("d.go", "//go:build cuda\n\npackage p\n\ntype T struct{}\n\nfunc (t *T) M() {}\nfunc (t T) N() {}\n")

	files, err := taggedGoFiles(dir, "linux", []string{"cuda"})
	if err != nil {
		t.Fatal(err)
	}
	if len(files) != 3 {
		t.Fatalf("tag selection = %v, want a.go b.go d.go", files)
	}
	dups, err := dupGoDecls(dir, files)
	if err != nil {
		t.Fatal(err)
	}
	if len(dups) != 1 || !strings.HasPrefix(dups[0], "ink2NVFP4SlabEnabled declared at a.go:") {
		t.Fatalf("dups = %v, want exactly the reintroduced ink2NVFP4SlabEnabled", dups)
	}

	// Methods on the same type with the same name are duplicates too.
	write("e.go", "//go:build cuda\n\npackage p\n\nfunc (t *T) N() {}\n")
	files, _ = taggedGoFiles(dir, "linux", []string{"cuda"})
	dups, _ = dupGoDecls(dir, files)
	if len(dups) != 2 {
		t.Fatalf("dups = %v, want the function and the method duplicate", dups)
	}
}
