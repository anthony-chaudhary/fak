package codetools

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestReadArgsMarkdownValidation(t *testing.T) {
	cases := []struct {
		name string
		args ReadArgs
	}{
		{"outline_with_section", ReadArgs{FilePath: "a.md", Outline: true, Section: "Intro"}},
		{"outline_with_batch", ReadArgs{FilePaths: []string{"a.md"}, Outline: true}},
		{"section_with_batch", ReadArgs{FilePaths: []string{"a.md"}, Section: "Intro"}},
	}
	for _, tc := range cases {
		if r := tc.args.Validate(); r == nil || r.Code != CodeMalformed {
			t.Fatalf("%s: Validate() = %+v, want %s", tc.name, r, CodeMalformed)
		}
	}
}

func TestEditArgsModeValidation(t *testing.T) {
	cases := []struct {
		name string
		args EditArgs
	}{
		{"no_mode", EditArgs{FilePath: "a.md", ExpectedVersion: "v1"}},
		{"old_with_section", EditArgs{FilePath: "a.md", OldString: "x", Section: "Intro", ExpectedVersion: "v1"}},
		{"old_with_section_op", EditArgs{FilePath: "a.md", OldString: "x", SectionOp: "append", ExpectedVersion: "v1"}},
		{"old_with_start_line", EditArgs{FilePath: "a.md", OldString: "x", StartLine: 1, EndLine: 1, ExpectedVersion: "v1"}},
		{"section_with_start_line", EditArgs{FilePath: "a.md", Section: "Intro", StartLine: 1, EndLine: 2, ExpectedVersion: "v1"}},
		{"invalid_section_op", EditArgs{FilePath: "a.md", Section: "Intro", SectionOp: "bogus", ExpectedVersion: "v1"}},
		{"end_before_start", EditArgs{FilePath: "a.md", StartLine: 5, EndLine: 3, ExpectedVersion: "v1"}},
		{"section_missing_version", EditArgs{FilePath: "a.md", Section: "Intro", NewString: "x"}},
		{"line_missing_version", EditArgs{FilePath: "a.md", StartLine: 1, EndLine: 1, NewString: "x"}},
	}
	for _, tc := range cases {
		if r := tc.args.Validate(); r == nil || r.Code != CodeMalformed {
			t.Fatalf("%s: Validate() = %+v, want %s", tc.name, r, CodeMalformed)
		}
	}
	if r := (EditArgs{FilePath: "a.md", Section: "Intro", SectionOp: "delete", ExpectedVersion: "v1"}).Validate(); r != nil {
		t.Fatalf("delete section Validate() = %+v, want nil", r)
	}
}

func TestReadOutlineSectionAndLineNumbers(t *testing.T) {
	ts, root := newTestToolset(t)
	doc := "# Title\n\nIntro line.\n\n## Setup\n\nStep 1.\nStep 2.\n\n## Usage\n\nRun it.\n"
	mustWrite(t, filepath.Join(root, "doc.md"), doc)
	fullVer := observedVersion(t, ts, "doc.md")

	out, bad := ts.read(context.Background(), argsOf(t, ReadArgs{FilePath: "doc.md", Outline: true}))
	if bad {
		t.Fatalf("outline read failed: %s", out)
	}
	res := decodeResult(t, out)
	if res["version"] != fullVer {
		t.Fatalf("outline version = %v, want %v", res["version"], fullVer)
	}
	if int(res["sections"].(float64)) != 3 {
		t.Fatalf("sections = %v, want 3", res["sections"])
	}
	if !strings.Contains(res["content"].(string), "Title > Setup") {
		t.Fatalf("outline content = %q, want Title > Setup", res["content"])
	}

	out, bad = ts.read(context.Background(), argsOf(t, ReadArgs{FilePath: "doc.md", Section: "Setup", LineNumbers: true}))
	if bad {
		t.Fatalf("section read failed: %s", out)
	}
	res = decodeResult(t, out)
	if res["version"] != fullVer {
		t.Fatalf("section version = %v, want %v", res["version"], fullVer)
	}
	if res["section_path"] != "Title > Setup" {
		t.Fatalf("section_path = %v, want Title > Setup", res["section_path"])
	}
	if int(res["start_line"].(float64)) != 5 || int(res["end_line"].(float64)) != 9 {
		t.Fatalf("lines = %v..%v, want 5..9", res["start_line"], res["end_line"])
	}
	if !strings.Contains(res["content"].(string), "L5: ## Setup\n") || !strings.Contains(res["content"].(string), "L7: Step 1.") {
		t.Fatalf("section content = %q", res["content"])
	}

	out, bad = ts.read(context.Background(), argsOf(t, ReadArgs{FilePath: "doc.md", Section: "Missing"}))
	if !bad {
		t.Fatalf("missing section unexpectedly succeeded: %s", out)
	}
	if code := errorCode(t, out); code != CodeEditConflict {
		t.Fatalf("missing section code = %v, want %s", code, CodeEditConflict)
	}

	out, bad = ts.read(context.Background(), argsOf(t, ReadArgs{FilePath: "doc.md", Offset: 5, Limit: 3, LineNumbers: true}))
	if bad {
		t.Fatalf("windowed line_numbers read failed: %s", out)
	}
	got := decodeResult(t, out)["content"].(string)
	want := "L5: ## Setup\nL6: \nL7: Step 1."
	if got != want {
		t.Fatalf("windowed line_numbers = %q, want %q", got, want)
	}
}

func TestReadLargeMarkdownDocHint(t *testing.T) {
	ts, root := newTestToolset(t)
	large := "# Big\n\n" + strings.Repeat("word ", 4000) + "\n"
	mustWrite(t, filepath.Join(root, "big.md"), large)
	mustWrite(t, filepath.Join(root, "big.txt"), large)

	out, bad := ts.read(context.Background(), argsOf(t, ReadArgs{FilePath: "big.md"}))
	if bad {
		t.Fatalf("plain read failed: %s", out)
	}
	if hint, _ := decodeResult(t, out)["doc_hint"].(string); !strings.Contains(hint, "Read(outline=true)") {
		t.Fatalf("expected doc_hint on large .md, got %q", hint)
	}

	out, bad = ts.read(context.Background(), argsOf(t, ReadArgs{FilePath: "big.md", Outline: true}))
	if bad {
		t.Fatalf("outline read failed: %s", out)
	}
	if _, ok := decodeResult(t, out)["doc_hint"]; ok {
		t.Fatalf("outline read should not emit doc_hint")
	}

	out, bad = ts.read(context.Background(), argsOf(t, ReadArgs{FilePath: "big.md", Offset: 1, Limit: 2}))
	if bad {
		t.Fatalf("windowed read failed: %s", out)
	}
	if _, ok := decodeResult(t, out)["doc_hint"]; ok {
		t.Fatalf("windowed read should not emit doc_hint")
	}

	out, bad = ts.read(context.Background(), argsOf(t, ReadArgs{FilePath: "big.txt"}))
	if bad {
		t.Fatalf("txt read failed: %s", out)
	}
	if _, ok := decodeResult(t, out)["doc_hint"]; ok {
		t.Fatalf("non-markdown read should not emit doc_hint")
	}
}

func TestEditSectionOpsLineRangeAndCAS(t *testing.T) {
	ts, root := newTestToolset(t)
	path := filepath.Join(root, "guide.md")
	initial := "# Guide\n\n## Alpha\n\nalpha body\n\n## Beta\n\nbeta body\n"
	mustWrite(t, path, initial)

	out, bad := ts.read(context.Background(), argsOf(t, ReadArgs{FilePath: "guide.md", Outline: true}))
	if bad {
		t.Fatalf("outline read failed: %s", out)
	}
	ver := decodeResult(t, out)["version"].(string)

	out, bad = ts.edit(context.Background(), argsOf(t, EditArgs{
		FilePath:        "guide.md",
		Section:         "Alpha",
		NewString:       "## Alpha\n\nreplaced alpha\n",
		ExpectedVersion: ver,
	}))
	if bad {
		t.Fatalf("default replace failed: %s", out)
	}
	staleVer := ver
	ver = decodeResult(t, out)["version"].(string)

	out, bad = ts.edit(context.Background(), argsOf(t, EditArgs{
		FilePath:        "guide.md",
		Section:         "Alpha",
		SectionOp:       "append",
		NewString:       "appended line",
		ExpectedVersion: staleVer,
	}))
	if !bad || errorCode(t, out) != CodeStaleVersion {
		t.Fatalf("stale CAS = (%v, %s), want %s", bad, out, CodeStaleVersion)
	}

	steps := []struct {
		op, sec, content, expect string
	}{
		{"replace_body", "Alpha", "new alpha body\n", "new alpha body"},
		{"prepend", "Alpha", "prepended line", "prepended line\nnew alpha body"},
		{"append", "Alpha", "appended line", "new alpha body\nappended line"},
		{"insert_after", "Alpha", "## Middle\n\nmid body", "## Middle\n\nmid body"},
		{"delete", "Middle", "", ""},
	}
	for _, s := range steps {
		out, bad = ts.edit(context.Background(), argsOf(t, EditArgs{
			FilePath:        "guide.md",
			Section:         s.sec,
			SectionOp:       s.op,
			NewString:       s.content,
			ExpectedVersion: ver,
		}))
		if bad {
			t.Fatalf("op %s failed: %s", s.op, out)
		}
		ver = decodeResult(t, out)["version"].(string)
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		if s.expect != "" && !strings.Contains(string(data), s.expect) {
			t.Fatalf("after %s: %q missing %q", s.op, string(data), s.expect)
		}
		if s.op == "delete" && strings.Contains(string(data), "## Middle") {
			t.Fatalf("after delete: ## Middle still present in %q", string(data))
		}
	}

	out, bad = ts.edit(context.Background(), argsOf(t, EditArgs{
		FilePath:        "guide.md",
		StartLine:       1,
		EndLine:         1,
		NewString:       "# Updated Guide",
		ExpectedVersion: ver,
	}))
	if bad {
		t.Fatalf("line-range edit failed: %s", out)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(string(data), "# Updated Guide\n") {
		t.Fatalf("after line-range edit: %q", string(data))
	}
}

func TestMarkdownWitnessWarningsOnWriteAndEdit(t *testing.T) {
	ts, root := newTestToolset(t)
	badMD := "# Doc\n\nSee [missing](no-such-file.md).\n\n```go\nx := 1\n"
	out, bad := ts.write(context.Background(), argsOf(t, WriteArgs{
		FilePath: "bad.md",
		Content:  badMD,
		Mode:     "create",
	}))
	if bad {
		t.Fatalf("write failed: %s", out)
	}
	ws := resultWarnings(t, out)
	joined := strings.Join(ws, "\n")
	if !strings.Contains(joined, "no-such-file.md") || !strings.Contains(joined, "unclosed fenced code block") {
		t.Fatalf("write warnings = %q, want broken link and unclosed fence", ws)
	}

	mustWrite(t, filepath.Join(root, "edit.md"), "# Doc\n\n## Section\n\nok\n")
	ver := observedVersion(t, ts, "edit.md")
	out, bad = ts.edit(context.Background(), argsOf(t, EditArgs{
		FilePath:        "edit.md",
		Section:         "Section",
		SectionOp:       "replace_body",
		NewString:       "\nSee [broken](nope.md).\n\n```\nunclosed\n",
		ExpectedVersion: ver,
	}))
	if bad {
		t.Fatalf("edit failed: %s", out)
	}
	ws = resultWarnings(t, out)
	joined = strings.Join(ws, "\n")
	if !strings.Contains(joined, "nope.md") || !strings.Contains(joined, "unclosed fenced code block") {
		t.Fatalf("edit warnings = %q, want broken link and unclosed fence", ws)
	}
}

func errorCode(t *testing.T, out []byte) string {
	t.Helper()
	errObj, _ := decodeResult(t, out)["error"].(map[string]any)
	code, _ := errObj["code"].(string)
	return code
}
