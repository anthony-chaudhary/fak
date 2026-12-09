package workerworktree

import (
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"
)

func writeTestFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func runRealGit(t *testing.T, dir string, args ...string) string {
	t.Helper()
	cmd := exec.Command("git", args...)
	cmd.Dir = dir
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("git %v in %s failed: %v\n%s", args, dir, err, string(out))
	}
	return strings.TrimSpace(string(out))
}

func TestResolveSparseConeClosureGoAndNonGo(t *testing.T) {
	root := t.TempDir()
	writeTestFile(t, filepath.Join(root, "go.mod"), "module example.com/demo\n\ngo 1.22\n\nreplace example.com/localmod => ./third_party/localmod\n")
	writeTestFile(t, filepath.Join(root, "pkg", "app", "app.go"), "package app\nimport (\n\t\"example.com/demo/internal/a\"\n\t\"example.com/localmod/sub\"\n)\nvar _ = a.V\nvar _ = sub.S\n")
	writeTestFile(t, filepath.Join(root, "pkg", "app", "app_test.go"), "package app_test\nimport \"example.com/demo/internal/testhelp\"\nvar _ = testhelp.T\n")
	writeTestFile(t, filepath.Join(root, "pkg", "app", "ignored.go"), "//go:build ignore\n\npackage main\nimport \"example.com/demo/internal/ignoreddep\"\nvar _ = ignoreddep.X\n")
	writeTestFile(t, filepath.Join(root, "internal", "a", "a.go"), "package a\nimport \"example.com/demo/internal/a/nested\"\nconst V = nested.N\n")
	writeTestFile(t, filepath.Join(root, "internal", "a", "a_test.go"), "package a\nimport \"example.com/demo/internal/a_only_test\"\nvar _ = a_only_test.X\n")
	writeTestFile(t, filepath.Join(root, "internal", "a", "nested", "n.go"), "package nested\nconst N = 1\n")
	writeTestFile(t, filepath.Join(root, "internal", "testhelp", "t.go"), "package testhelp\nconst T = 1\n")
	writeTestFile(t, filepath.Join(root, "internal", "a_only_test", "x.go"), "package a_only_test\nconst X = 1\n")
	writeTestFile(t, filepath.Join(root, "internal", "ignoreddep", "x.go"), "package ignoreddep\nconst X = 1\n")
	writeTestFile(t, filepath.Join(root, "internal", "unrelated", "u.go"), "package unrelated\nconst U = 1\n")
	writeTestFile(t, filepath.Join(root, "third_party", "localmod", "sub", "s.go"), "package sub\nconst S = 1\n")
	writeTestFile(t, filepath.Join(root, "docs", "guide", "intro.md"), "# guide\n")

	t.Run("go file derives minimal transitive and target-test closure with ancestor pruning", func(t *testing.T) {
		got, err := ResolveSparseConeClosure(root, []string{"pkg/app/app.go"})
		if err != nil {
			t.Fatalf("ResolveSparseConeClosure error: %v", err)
		}
		want := []string{"internal/a", "internal/testhelp", "pkg/app", "third_party/localmod/sub"}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("got %v, want %v", got, want)
		}
	})

	t.Run("non-go doc path resolves to parent dir only", func(t *testing.T) {
		got, err := ResolveSparseConeClosure(root, []string{"docs/guide/intro.md"})
		if err != nil {
			t.Fatalf("ResolveSparseConeClosure error: %v", err)
		}
		want := []string{"docs/guide"}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("got %v, want %v", got, want)
		}
	})

	t.Run("mixed go and non-go paths combine cleanly", func(t *testing.T) {
		got, err := ResolveSparseConeClosure(root, []string{"pkg/app/new_file.go", "docs/guide/new.md"})
		if err != nil {
			t.Fatalf("ResolveSparseConeClosure error: %v", err)
		}
		want := []string{"docs/guide", "internal/a", "internal/testhelp", "pkg/app", "third_party/localmod/sub"}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("got %v, want %v", got, want)
		}
	})

	t.Run("path traversal returns error", func(t *testing.T) {
		if _, err := ResolveSparseConeClosure(root, []string{"../escape.go"}); err == nil {
			t.Fatalf("expected error for escaping path")
		}
	})
}

func TestResolvePrepareOptionsSparseConePrecedence(t *testing.T) {
	root := t.TempDir()
	writeTestFile(t, filepath.Join(root, "go.mod"), "module example.com/prec\n\ngo 1.22\n")
	writeTestFile(t, filepath.Join(root, ".worktreeinclude"), "*.go\n/go.mod\n")
	writeTestFile(t, filepath.Join(root, "pkg", "x", "x.go"), "package x\nimport \"example.com/prec/internal/y\"\nvar _ = y.V\n")
	writeTestFile(t, filepath.Join(root, "internal", "y", "y.go"), "package y\nconst V = 1\n")

	t.Run("paths auto-derive sparse cone over .worktreeinclude", func(t *testing.T) {
		got := resolvePrepareOptions(root, PrepareOptions{Paths: []string{"pkg/x/x.go"}})
		want := []string{"internal/y", "pkg/x"}
		if !reflect.DeepEqual(got.SparseCone, want) || got.Sparse {
			t.Fatalf("got %+v, want SparseCone=%v Sparse=false", got, want)
		}
	})

	t.Run("explicit SparseCone overrides Paths", func(t *testing.T) {
		got := resolvePrepareOptions(root, PrepareOptions{
			SparseCone: []string{"pkg/x"},
			Paths:      []string{"pkg/x/x.go"},
		})
		if !reflect.DeepEqual(got.SparseCone, []string{"pkg/x"}) {
			t.Fatalf("got %+v, want explicit SparseCone", got)
		}
	})

	t.Run("NoSparse disables auto-derived cone", func(t *testing.T) {
		got := resolvePrepareOptions(root, PrepareOptions{
			NoSparse: true,
			Paths:    []string{"pkg/x/x.go"},
		})
		if len(got.SparseCone) != 0 || got.Sparse {
			t.Fatalf("expected NoSparse to disable sparse, got %+v", got)
		}
	})

	t.Run("invalid path falls back safely to .worktreeinclude", func(t *testing.T) {
		got := resolvePrepareOptions(root, PrepareOptions{
			Paths: []string{"../outside.go"},
		})
		if len(got.SparseCone) != 0 || !got.Sparse {
			t.Fatalf("expected fallback to .worktreeinclude, got %+v", got)
		}
	})
}

func TestPrepareWithPathsAutoSparseConeRealGit(t *testing.T) {
	t.Setenv(PoolCapEnv, "0")
	repo := t.TempDir()
	wtRoot := t.TempDir()

	writeTestFile(t, filepath.Join(repo, "go.mod"), "module example.com/sparsegit\n\ngo 1.22\n")
	writeTestFile(t, filepath.Join(repo, "pkg", "target", "target.go"), "package target\nimport \"example.com/sparsegit/internal/dep\"\nfunc Answer() int { return dep.Value() + 1 }\n")
	writeTestFile(t, filepath.Join(repo, "pkg", "target", "target_test.go"), "package target\nimport (\n\t\"testing\"\n\t\"example.com/sparsegit/internal/testutil\"\n)\nfunc TestAnswer(t *testing.T) {\n\tif got := Answer(); got != testutil.Want() {\n\t\tt.Fatalf(\"got %d want %d\", got, testutil.Want())\n\t}\n}\n")
	writeTestFile(t, filepath.Join(repo, "internal", "dep", "dep.go"), "package dep\nimport \"example.com/sparsegit/internal/leaf\"\nfunc Value() int { return leaf.Base }\n")
	writeTestFile(t, filepath.Join(repo, "internal", "dep", "dep_test.go"), "package dep\nimport \"example.com/sparsegit/internal/unuseddeptest\"\nvar _ = unuseddeptest.X\n")
	writeTestFile(t, filepath.Join(repo, "internal", "leaf", "leaf.go"), "package leaf\nconst Base = 41\n")
	writeTestFile(t, filepath.Join(repo, "internal", "testutil", "testutil.go"), "package testutil\nfunc Want() int { return 42 }\n")
	writeTestFile(t, filepath.Join(repo, "internal", "unuseddeptest", "u.go"), "package unuseddeptest\nconst X = 1\n")
	for i := 0; i < 12; i++ {
		writeTestFile(t, filepath.Join(repo, "internal", fmt.Sprintf("unrelated%02d", i), "u.go"), fmt.Sprintf("package unrelated%02d\nconst V = %d\n", i, i))
		writeTestFile(t, filepath.Join(repo, "docs", fmt.Sprintf("bulk%02d", i), "note.md"), "# bulk doc\n")
	}

	runRealGit(t, repo, "init", "-b", "main")
	runRealGit(t, repo, "config", "user.email", "test@example.com")
	runRealGit(t, repo, "config", "user.name", "Test User")
	runRealGit(t, repo, "add", ".")
	runRealGit(t, repo, "commit", "-m", "initial")
	headSHA := runRealGit(t, repo, "rev-parse", "HEAD")

	res := PrepareOwnedBoundedWithOptions(
		repo,
		"sparse",
		"closure-e2e",
		headSHA,
		wtRoot,
		OwnerStamp{PID: os.Getpid(), LeaseID: "test-sparse-closure", CreatedAt: time.Now().UTC()},
		30*time.Second,
		PrepareOptions{Paths: []string{"pkg/target/target.go"}},
	)
	if !res.OK {
		t.Fatalf("PrepareOwnedBoundedWithOptions failed: %+v", res)
	}
	if res.SparseMode != "cone" {
		t.Fatalf("expected SparseMode=cone, got %q", res.SparseMode)
	}
	wantCone := []string{"internal/dep", "internal/leaf", "internal/testutil", "pkg/target"}
	if !reflect.DeepEqual(res.SparseCone, wantCone) {
		t.Fatalf("SparseCone = %v, want %v", res.SparseCone, wantCone)
	}

	fullCount := countRegularFiles(t, repo)
	wtCount := countRegularFiles(t, res.Path)
	if wtCount >= fullCount/2 {
		t.Fatalf("expected sparse worktree to materialize dramatically fewer files: wt=%d full=%d", wtCount, fullCount)
	}
	if _, err := os.Stat(filepath.Join(res.Path, "go.mod")); err != nil {
		t.Fatalf("expected go.mod materialized in sparse worktree: %v", err)
	}
	for _, omitted := range []string{"internal/unrelated00", "docs/bulk00", "internal/unuseddeptest"} {
		if _, err := os.Stat(filepath.Join(res.Path, filepath.FromSlash(omitted))); !os.IsNotExist(err) {
			t.Fatalf("expected %s to be omitted from sparse worktree, stat err=%v", omitted, err)
		}
	}

	testCmd := exec.Command("go", "test", "./pkg/target")
	testCmd.Dir = res.Path
	testCmd.Env = append(os.Environ(), "GOWORK=off")
	out, err := testCmd.CombinedOutput()
	if err != nil {
		t.Fatalf("go test ./pkg/target in sparse worktree failed: %v\n%s", err, string(out))
	}
	if !slices.Contains(res.SparseCone, "pkg/target") {
		t.Fatalf("expected pkg/target in cone: %v", res.SparseCone)
	}
}

func countRegularFiles(t *testing.T, root string) int {
	t.Helper()
	count := 0
	_ = filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.IsDir() {
			name := d.Name()
			if name == ".git" || name == ".fak" {
				return filepath.SkipDir
			}
			return nil
		}
		if d.Type().IsRegular() && !strings.HasPrefix(d.Name(), ".fak-") {
			count++
		}
		return nil
	})
	return count
}
