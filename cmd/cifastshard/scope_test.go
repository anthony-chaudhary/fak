package main

import (
	"bytes"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func sampleScopePkgs() []GoPackage {
	return []GoPackage{
		{
			ImportPath: "example.com/m/leaf",
			Dir:        "pkg/leaf",
		},
		{
			ImportPath: "example.com/m/mid",
			Dir:        "pkg/mid",
			Imports:    []string{"example.com/m/leaf"},
		},
		{
			ImportPath:  "example.com/m/top",
			Dir:         "pkg/top",
			TestImports: []string{"example.com/m/mid"},
		},
		{
			ImportPath:   "example.com/m/xtop",
			Dir:          "pkg/xtop",
			XTestImports: []string{"example.com/m/mid"},
		},
		{
			ImportPath: "example.com/m/unrelated",
			Dir:        "pkg/unrelated",
		},
	}
}

// fak-test:runtime fast est=10ms
func TestScopePackagesLeafAndReverseDeps(t *testing.T) {
	pkgs := sampleScopePkgs()
	got, mode := ScopePackages(pkgs, ".", []string{"pkg/leaf/leaf.go"}, false)
	want := []string{"example.com/m/leaf", "example.com/m/mid", "example.com/m/top", "example.com/m/xtop"}
	if mode != "scoped" || !reflect.DeepEqual(got, want) {
		t.Fatalf("leaf edit: mode=%q got=%v, want=%v", mode, got, want)
	}

	got, mode = ScopePackages(pkgs, ".", []string{"pkg/top/top_test.go"}, false)
	if mode != "scoped" || !reflect.DeepEqual(got, []string{"example.com/m/top"}) {
		t.Fatalf("top test edit: mode=%q got=%v", mode, got)
	}

	got, mode = ScopePackages(pkgs, ".", []string{"pkg/leaf/testdata/case.json"}, false)
	if mode != "scoped" || !reflect.DeepEqual(got, want) {
		t.Fatalf("testdata edit: mode=%q got=%v, want=%v", mode, got, want)
	}
}

// fak-test:runtime fast est=10ms
func TestScopePackagesDocsOnlyReturnsEmpty(t *testing.T) {
	pkgs := sampleScopePkgs()
	docs := []string{
		"docs/architecture.md",
		"README.md",
		".agents/skills/ci/SKILL.md",
		".claude/rules.md",
		"llms.txt",
	}
	got, mode := ScopePackages(pkgs, ".", docs, false)
	if mode != "scoped" || len(got) != 0 {
		t.Fatalf("docs-only edit: mode=%q got=%v, want empty", mode, got)
	}
}

// fak-test:runtime fast est=10ms
func TestScopePackagesFailClosedTriggers(t *testing.T) {
	pkgs := sampleScopePkgs()
	all := []string{
		"example.com/m/leaf",
		"example.com/m/mid",
		"example.com/m/top",
		"example.com/m/unrelated",
		"example.com/m/xtop",
	}
	triggers := [][]string{
		{"go.mod"},
		{"go.work"},
		{".github/workflows/ci-fast.yml"},
		{".github/ci-fast-package-weights.json"},
		{"Makefile"},
		{"pkg/unknown/new.go"},
		{"pkg/leaf/leaf.go", "go.mod"},
	}
	for _, changed := range triggers {
		got, mode := ScopePackages(pkgs, ".", changed, false)
		if mode != "full" || !reflect.DeepEqual(got, all) {
			t.Errorf("changed=%v: mode=%q got=%v, want full=%v", changed, mode, got, all)
		}
	}
	got, mode := ScopePackages(pkgs, ".", nil, true)
	if mode != "full" || !reflect.DeepEqual(got, all) {
		t.Fatalf("forceFull: mode=%q got=%v, want full=%v", mode, got, all)
	}
}

func runGit(t *testing.T, dir string, args ...string) string {
	t.Helper()
	cmd := exec.Command("git", append([]string{"-C", dir}, args...)...)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("git %v: %v\n%s", args, err, out)
	}
	return strings.TrimSpace(string(out))
}

func writeRepoFile(t *testing.T, dir, rel, content string) {
	t.Helper()
	p := filepath.Join(dir, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

// fak-test:runtime fast est=500ms
func TestRunScopeWithRealGitRepo(t *testing.T) {
	repo := t.TempDir()
	runGit(t, repo, "init")
	runGit(t, repo, "config", "user.email", "test@example.com")
	runGit(t, repo, "config", "user.name", "Test")

	writeRepoFile(t, repo, "go.mod", "module example.com/m\n\ngo 1.22\n")
	writeRepoFile(t, repo, "a/a.go", "package a\nfunc A() int { return 1 }\n")
	writeRepoFile(t, repo, "b/b.go", "package b\nimport \"example.com/m/a\"\nfunc B() int { return a.A() }\n")
	writeRepoFile(t, repo, "c/c.go", "package c\nfunc C() int { return 3 }\n")
	runGit(t, repo, "add", ".")
	runGit(t, repo, "commit", "-m", "base")
	baseSHA := runGit(t, repo, "rev-parse", "HEAD")

	writeRepoFile(t, repo, "a/a.go", "package a\nfunc A() int { return 2 }\n")
	runGit(t, repo, "add", "a/a.go")
	runGit(t, repo, "commit", "-m", "edit a")
	editASHA := runGit(t, repo, "rev-parse", "HEAD")

	writeRepoFile(t, repo, "docs/note.md", "# note\n")
	runGit(t, repo, "add", "docs/note.md")
	runGit(t, repo, "commit", "-m", "docs only")
	docsSHA := runGit(t, repo, "rev-parse", "HEAD")

	writeRepoFile(t, repo, "go.mod", "module example.com/m\n\ngo 1.23\n")
	runGit(t, repo, "add", "go.mod")
	runGit(t, repo, "commit", "-m", "bump go.mod")
	gomodSHA := runGit(t, repo, "rev-parse", "HEAD")

	var goListBuf bytes.Buffer
	for _, p := range []GoPackage{
		{ImportPath: "example.com/m/a", Dir: filepath.Join(repo, "a")},
		{ImportPath: "example.com/m/b", Dir: filepath.Join(repo, "b"), Imports: []string{"example.com/m/a"}},
		{ImportPath: "example.com/m/c", Dir: filepath.Join(repo, "c")},
	} {
		b, _ := json.Marshal(p)
		goListBuf.Write(b)
		goListBuf.WriteByte('\n')
	}
	goListJSON := goListBuf.String()

	runCase := func(base, head string) ([]string, string) {
		modeFile := filepath.Join(t.TempDir(), "mode.txt")
		var out bytes.Buffer
		err := runScope([]string{"-base", base, "-head", head, "-repo", repo, "-mode-file", modeFile}, strings.NewReader(goListJSON), &out)
		if err != nil {
			t.Fatal(err)
		}
		modeBytes, err := os.ReadFile(modeFile)
		if err != nil {
			t.Fatal(err)
		}
		return strings.Fields(out.String()), strings.TrimSpace(string(modeBytes))
	}

	got, mode := runCase(baseSHA, editASHA)
	if mode != "scoped" || !reflect.DeepEqual(got, []string{"example.com/m/a", "example.com/m/b"}) {
		t.Fatalf("a.go edit: mode=%q got=%v", mode, got)
	}

	got, mode = runCase(editASHA, docsSHA)
	if mode != "scoped" || len(got) != 0 {
		t.Fatalf("docs edit: mode=%q got=%v, want empty", mode, got)
	}

	all := []string{"example.com/m/a", "example.com/m/b", "example.com/m/c"}
	got, mode = runCase(docsSHA, gomodSHA)
	if mode != "full" || !reflect.DeepEqual(got, all) {
		t.Fatalf("go.mod edit: mode=%q got=%v, want=%v", mode, got, all)
	}

	got, mode = runCase("0000000000000000000000000000000000000000", gomodSHA)
	if mode != "full" || !reflect.DeepEqual(got, all) {
		t.Fatalf("zero base SHA: mode=%q got=%v, want=%v", mode, got, all)
	}

	got, mode = runCase("deadbeefdeadbeefdeadbeefdeadbeefdeadbeef", gomodSHA)
	if mode != "full" || !reflect.DeepEqual(got, all) {
		t.Fatalf("unknown base SHA: mode=%q got=%v, want=%v", mode, got, all)
	}
}
