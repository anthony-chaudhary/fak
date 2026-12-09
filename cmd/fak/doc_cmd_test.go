package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/mddoc"
)

func TestDocOutline(t *testing.T) {
	dir := t.TempDir()
	docPath := filepath.Join(dir, "guide.md")
	src := "# Guide\n\nIntro.\n\n## Install\n\nRun `go install`.\n\n## Usage\n\nUse `fak`.\n"
	if err := os.WriteFile(docPath, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}

	t.Run("text outline", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		code := runDocCmd(&stdout, &stderr, strings.NewReader(""), []string{"outline", docPath})
		if code != 0 {
			t.Fatalf("exit=%d stderr=%q", code, stderr.String())
		}
		out := stdout.String()
		for _, want := range []string{"Outline: 3 sections", "[1]", "[2]", "[3]", "Guide > Install", "Guide > Usage"} {
			if !strings.Contains(out, want) {
				t.Errorf("outline missing %q:\n%s", want, out)
			}
		}
	})

	t.Run("json outline with flag before file", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		code := runDocCmd(&stdout, &stderr, strings.NewReader(""), []string{"outline", "--json", docPath})
		if code != 0 {
			t.Fatalf("exit=%d stderr=%q", code, stderr.String())
		}
		var sections []mddoc.Section
		if err := json.Unmarshal(stdout.Bytes(), &sections); err != nil {
			t.Fatalf("unmarshal: %v\n%s", err, stdout.String())
		}
		if len(sections) != 3 || sections[1].Title != "Install" {
			t.Fatalf("unexpected sections: %+v", sections)
		}
	})
}

func TestDocRead(t *testing.T) {
	dir := t.TempDir()
	docPath := filepath.Join(dir, "cli.md")
	src := "# CLI\n\n## fak serve\n\nLine 1\nLine 2\nLine 3\nLine 4\n\n## fak guard\n\nGuard.\n"
	if err := os.WriteFile(docPath, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}

	t.Run("line numbers and max lines", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		code := runDocCmd(&stdout, &stderr, strings.NewReader(""), []string{
			"read", docPath, "--section", "fak serve", "--line-numbers", "--max-lines", "3",
		})
		if code != 0 {
			t.Fatalf("exit=%d stderr=%q", code, stderr.String())
		}
		out := stdout.String()
		if !strings.Contains(out, "L3: ## fak serve") {
			t.Errorf("expected line numbers in:\n%s", out)
		}
		lines := strings.Split(strings.TrimRight(out, "\n"), "\n")
		if len(lines) != 3 {
			t.Fatalf("got %d lines, want 3:\n%s", len(lines), out)
		}
		if !strings.Contains(lines[2], "truncated to 3 lines") {
			t.Errorf("expected truncation marker on line 3, got %q", lines[2])
		}
	})

	t.Run("json output", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		code := runDocCmd(&stdout, &stderr, strings.NewReader(""), []string{
			"read", "--section", "fak guard", "--json", docPath,
		})
		if code != 0 {
			t.Fatalf("exit=%d stderr=%q", code, stderr.String())
		}
		var slice mddoc.SectionSlice
		if err := json.Unmarshal(stdout.Bytes(), &slice); err != nil {
			t.Fatalf("unmarshal: %v\n%s", err, stdout.String())
		}
		if slice.Section.Title != "fak guard" || !strings.Contains(slice.Content, "Guard.") {
			t.Fatalf("unexpected slice: %+v", slice)
		}
	})

	t.Run("missing section flag", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		if code := runDocCmd(&stdout, &stderr, strings.NewReader(""), []string{"read", docPath}); code != 2 {
			t.Fatalf("exit=%d, want 2", code)
		}
	})
}

func TestDocEdit(t *testing.T) {
	t.Run("dry-run does not modify file", func(t *testing.T) {
		dir := t.TempDir()
		docPath := filepath.Join(dir, "doc.md")
		orig := "# Title\n\n## Alpha\n\nOld body.\n\n## Beta\n\nKeep.\n"
		if err := os.WriteFile(docPath, []byte(orig), 0o644); err != nil {
			t.Fatal(err)
		}

		var stdout, stderr bytes.Buffer
		code := runDocCmd(&stdout, &stderr, strings.NewReader(""), []string{
			"edit", docPath, "--section", "Alpha", "--op", "replace_body", "--text", "\nNew body.\n", "--dry-run",
		})
		if code != 0 {
			t.Fatalf("exit=%d stderr=%q", code, stderr.String())
		}
		if !strings.Contains(stdout.String(), "(dry-run)") {
			t.Errorf("expected dry-run marker in %q", stdout.String())
		}
		got, err := os.ReadFile(docPath)
		if err != nil {
			t.Fatal(err)
		}
		if string(got) != orig {
			t.Fatalf("dry-run modified file:\n%s", string(got))
		}
	})

	t.Run("append via stdin writes atomically and emits lint warnings", func(t *testing.T) {
		dir := t.TempDir()
		docPath := filepath.Join(dir, "doc.md")
		orig := "# Title\n\n## Alpha\n\nHello.\n"
		if err := os.WriteFile(docPath, []byte(orig), 0o644); err != nil {
			t.Fatal(err)
		}

		var stdout, stderr bytes.Buffer
		code := runDocCmd(&stdout, &stderr, strings.NewReader("See [missing](missing.md).\n```go\nunclosed"), []string{
			"edit", docPath, "--section", "Alpha", "--op", "append", "--stdin",
		})
		if code != 0 {
			t.Fatalf("exit=%d stderr=%q", code, stderr.String())
		}
		out := stdout.String()
		if !strings.Contains(out, "warning:") || !strings.Contains(out, "broken relative link") || !strings.Contains(out, "unclosed fenced code block") {
			t.Errorf("expected lint warnings in stdout:\n%s", out)
		}
		got, err := os.ReadFile(docPath)
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(string(got), "See [missing](missing.md).") {
			t.Fatalf("file was not updated:\n%s", string(got))
		}
	})

	t.Run("delete op via json", func(t *testing.T) {
		dir := t.TempDir()
		docPath := filepath.Join(dir, "doc.md")
		orig := "# Title\n\n## Alpha\n\nGone.\n\n## Beta\n\nStay.\n"
		if err := os.WriteFile(docPath, []byte(orig), 0o644); err != nil {
			t.Fatal(err)
		}

		var stdout, stderr bytes.Buffer
		code := runDocCmd(&stdout, &stderr, strings.NewReader(""), []string{
			"edit", docPath, "--section", "Alpha", "--op", "delete", "--json",
		})
		if code != 0 {
			t.Fatalf("exit=%d stderr=%q", code, stderr.String())
		}
		got, err := os.ReadFile(docPath)
		if err != nil {
			t.Fatal(err)
		}
		if strings.Contains(string(got), "Alpha") || !strings.Contains(string(got), "Beta") {
			t.Fatalf("unexpected file contents after delete:\n%s", string(got))
		}
	})
}

func TestDocCheck(t *testing.T) {
	dir := t.TempDir()
	target := filepath.Join(dir, "linked.md")
	if err := os.WriteFile(target, []byte("# Linked\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	cleanDoc := filepath.Join(dir, "clean.md")
	if err := os.WriteFile(cleanDoc, []byte("# Clean\n\nSee [linked](linked.md).\n\n```sh\necho ok\n```\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	brokenDoc := filepath.Join(dir, "broken.md")
	if err := os.WriteFile(brokenDoc, []byte("# Broken\n\nSee [nope](nope.md).\n\n```go\nfunc f() {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	t.Run("clean doc exits 0", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		code := runDocCmd(&stdout, &stderr, strings.NewReader(""), []string{"check", "--workspace", dir, cleanDoc})
		if code != 0 {
			t.Fatalf("exit=%d stderr=%q stdout=%q", code, stderr.String(), stdout.String())
		}
	})

	t.Run("broken link and unclosed fence exit 1", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		code := runDocCmd(&stdout, &stderr, strings.NewReader(""), []string{"check", "--workspace", dir, brokenDoc})
		if code != 1 {
			t.Fatalf("exit=%d, want 1; stdout=%q", code, stdout.String())
		}
		out := stdout.String()
		if !strings.Contains(out, "broken relative link") || !strings.Contains(out, "unclosed fenced code block") {
			t.Errorf("expected both warnings in:\n%s", out)
		}
	})

	t.Run("json check", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		code := runDocCmd(&stdout, &stderr, strings.NewReader(""), []string{"check", "--json", cleanDoc, brokenDoc})
		if code != 1 {
			t.Fatalf("exit=%d, want 1", code)
		}
		var res struct {
			Files    int      `json:"files"`
			OK       bool     `json:"ok"`
			Warnings []string `json:"warnings"`
		}
		if err := json.Unmarshal(stdout.Bytes(), &res); err != nil {
			t.Fatalf("unmarshal: %v\n%s", err, stdout.String())
		}
		if res.Files != 2 || res.OK || len(res.Warnings) < 2 {
			t.Fatalf("unexpected json result: %+v", res)
		}
	})
}
