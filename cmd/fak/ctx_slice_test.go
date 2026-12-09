package main

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestCtxSliceCLI(t *testing.T) {
	src := `package sample

type Unrelated struct {
	X int
}

type Config struct {
	Limit int
}

type Service struct {
	cfg Config
}

func helper(c Config) int {
	return c.Limit + twoHop()
}

func twoHop() int {
	return 42
}

func (s *Service) Run(n int) int {
	return helper(s.cfg) + n
}
`
	file := filepath.Join(t.TempDir(), "sample.go")
	if err := os.WriteFile(file, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}

	t.Run("slices target symbol with referenced type and 1-hop skeleton", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		code := runCtx(&stdout, &stderr, []string{"slice", "--file", file, "--symbol", "(*Service).Run"})
		if code != 0 {
			t.Fatalf("runCtx exit=%d stderr=%q", code, stderr.String())
		}
		out := stdout.String()
		for _, want := range []string{
			"package sample",
			"type Service struct",
			"type Config struct",
			"func helper(c Config) int",
			"func (s *Service) Run(n int) int",
		} {
			if !strings.Contains(out, want) {
				t.Errorf("slice output missing %q:\n%s", want, out)
			}
		}
		for _, unwanted := range []string{"Unrelated", "return c.Limit + twoHop()"} {
			if strings.Contains(out, unwanted) {
				t.Errorf("slice output unexpectedly contained %q:\n%s", unwanted, out)
			}
		}
	})

	t.Run("max-lines bounds output", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		code := runCtx(&stdout, &stderr, []string{"slice", "--file", file, "--symbol", "(*Service).Run", "--max-lines", "5"})
		if code != 0 {
			t.Fatalf("runCtx exit=%d stderr=%q", code, stderr.String())
		}
		lines := strings.Split(strings.TrimRight(stdout.String(), "\n"), "\n")
		if len(lines) > 5 {
			t.Fatalf("got %d lines, want <= 5:\n%s", len(lines), stdout.String())
		}
	})

	t.Run("missing required flags returns exit 2", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		if code := runCtx(&stdout, &stderr, []string{"slice", "--file", file}); code != 2 {
			t.Fatalf("missing --symbol exit=%d, want 2", code)
		}
		stdout.Reset()
		stderr.Reset()
		if code := runCtx(&stdout, &stderr, []string{"slice", "--symbol", "Run"}); code != 2 {
			t.Fatalf("missing --file exit=%d, want 2", code)
		}
		stdout.Reset()
		stderr.Reset()
		if code := runCtx(&stdout, &stderr, []string{"slice", "--file", file, "--symbol", "Run", "--max-lines", "0"}); code != 2 {
			t.Fatalf("non-positive --max-lines exit=%d, want 2", code)
		}
	})

	t.Run("unknown symbol returns exit 1", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		if code := runCtx(&stdout, &stderr, []string{"slice", "--file", file, "--symbol", "DoesNotExist"}); code != 1 {
			t.Fatalf("unknown symbol exit=%d, want 1", code)
		}
	})
}

func TestCtxSliceMarkdown(t *testing.T) {
	dir := t.TempDir()
	mdFile := filepath.Join(dir, "cli-reference.md")
	src := "# CLI Reference\n\n## fak serve\n\nStarts inference.\n\n## fak guard\n\nGuards tools.\n"
	if err := os.WriteFile(mdFile, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}

	var stdout, stderr bytes.Buffer
	code := runCtx(&stdout, &stderr, []string{"slice", "--file", mdFile, "--symbol", "fak serve"})
	if code != 0 {
		t.Fatalf("runCtx exit=%d stderr=%q", code, stderr.String())
	}
	out := stdout.String()
	if !strings.Contains(out, "L3: ## fak serve") || !strings.Contains(out, "L5: Starts inference.") {
		t.Errorf("unexpected markdown slice:\n%s", out)
	}
	if strings.Contains(out, "fak guard") {
		t.Errorf("markdown slice leaked next section:\n%s", out)
	}

	stdout.Reset()
	stderr.Reset()
	if code := runCtx(&stdout, &stderr, []string{"slice", "--file", mdFile, "--symbol", "missing"}); code != 1 {
		t.Fatalf("missing markdown section exit=%d, want 1", code)
	}
}

func TestValidateCompressesBuildErrorsByDefaultAndSupportsRawErrors(t *testing.T) {
	root := t.TempDir()
	runGit := func(args ...string) {
		t.Helper()
		cmd := exec.Command("git", append([]string{"-C", root}, args...)...)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
	}
	writeFile := func(rel, content string) {
		t.Helper()
		p := filepath.Join(root, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	runGit("init")
	runGit("config", "user.name", "Test")
	runGit("config", "user.email", "test@example.com")
	writeFile("go.mod", "module validateerr.test\n\ngo 1.26\n")
	writeFile("p/p.go", "package p\n\nfunc Value() int { return 1 }\n")
	runGit("add", "go.mod", "p/p.go")
	runGit("commit", "-m", "initial")

	// Introduce a build error in the uncommitted owned path.
	writeFile("p/p.go", "package p\n\nfunc Value() int { return missingBuildSym }\n")

	var compressedOut, compressedErr bytes.Buffer
	code := runValidate(&compressedOut, &compressedErr, []string{
		"--root", root,
		"--mine", "p/p.go",
		"--wsl-tests=false",
	})
	if code == 0 {
		t.Fatalf("expected non-zero exit for broken build, got 0; stdout=%s", compressedOut.String())
	}
	if !strings.Contains(compressedOut.String(), "p/p.go:3 | missingBuildSym | undefined") {
		t.Fatalf("expected compressed build error in stdout, got:\n%s", compressedOut.String())
	}

	var rawOut, rawErr bytes.Buffer
	code = runValidate(&rawOut, &rawErr, []string{
		"--root", root,
		"--mine", "p/p.go",
		"--wsl-tests=false",
		"--raw-errors",
	})
	if code == 0 {
		t.Fatalf("expected non-zero exit with --raw-errors, got 0; stdout=%s", rawOut.String())
	}
	if !strings.Contains(rawOut.String(), "undefined: missingBuildSym") {
		t.Fatalf("expected raw compiler error in stdout with --raw-errors, got:\n%s", rawOut.String())
	}
	if strings.Contains(rawOut.String(), " | missingBuildSym | undefined") {
		t.Fatalf("--raw-errors should not emit compressed error format, got:\n%s", rawOut.String())
	}
}
