package mddoc

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestParseOutlineFrontmatterFencesAndHierarchy(t *testing.T) {
	src := strings.Join([]string{
		"---",
		"title: Test Doc",
		"# yaml comment should be ignored",
		"---",
		"",
		"# Quick Start ###",
		"Intro line.",
		"",
		"```bash",
		"# bash comment not a heading",
		"echo hi",
		"```",
		"",
		"## macOS",
		"brew install fak",
		"",
		"~~~~markdown",
		"```",
		"# nested fence heading ignored",
		"```",
		"~~~~",
		"",
		"## Linux",
		"apt install fak",
		"",
		"# Build",
		"## macOS",
		"xcode-select --install",
	}, "\n") + "\n"

	sections := ParseOutline([]byte(src))
	want := []struct {
		index       int
		level       int
		title       string
		slug        string
		path        string
		startLine   int
		endLine     int
		bodyEndLine int
	}{
		{1, 1, "Quick Start", "quick-start", "Quick Start", 6, 25, 13},
		{2, 2, "macOS", "macos", "Quick Start > macOS", 14, 22, 22},
		{3, 2, "Linux", "linux", "Quick Start > Linux", 23, 25, 25},
		{4, 1, "Build", "build", "Build", 26, 28, 26},
		{5, 2, "macOS", "macos", "Build > macOS", 27, 28, 28},
	}

	if len(sections) != len(want) {
		t.Fatalf("got %d sections, want %d: %+v", len(sections), len(want), sections)
	}
	for i, w := range want {
		g := sections[i]
		if g.Index != w.index || g.Level != w.level || g.Title != w.title ||
			g.Slug != w.slug || g.Path != w.path ||
			g.StartLine != w.startLine || g.EndLine != w.endLine || g.BodyEndLine != w.bodyEndLine {
			t.Errorf("section[%d] = %+v, want %+v", i, g, w)
		}
		if g.Bytes <= 0 || g.EstTokens != (g.Bytes+3)/4 {
			t.Errorf("section[%d] invalid bytes/tokens: bytes=%d tokens=%d", i, g.Bytes, g.EstTokens)
		}
	}

	out := FormatOutline(sections, len(src))
	if !strings.Contains(out, "Outline: 5 sections") {
		t.Errorf("unexpected FormatOutline header: %s", out)
	}
	if !strings.Contains(out, "[2] L14-L22") || !strings.Contains(out, "## Quick Start > macOS") {
		t.Errorf("unexpected FormatOutline body: %s", out)
	}
}

func TestResolveSectionAndExtract(t *testing.T) {
	src := []byte("# Alpha\nbody a\n## Setup\na setup\n# Beta\n## Setup\nb setup\n### Deep Dive\ndetails\n")
	sections := ParseOutline(src)

	tests := []struct {
		name      string
		query     string
		wantIndex int
		wantErr   string
	}{
		{name: "index bare", query: "2", wantIndex: 2},
		{name: "index hash", query: "#4", wantIndex: 4},
		{name: "exact path case-insensitive", query: "beta > setup", wantIndex: 4},
		{name: "exact title with hashes", query: "### deep dive", wantIndex: 5},
		{name: "exact slug", query: "deep-dive", wantIndex: 5},
		{name: "unique substring", query: "deep", wantIndex: 5},
		{name: "ambiguous title", query: "Setup", wantErr: "ambiguous section query"},
		{name: "not found", query: "nonexistent", wantErr: "not found"},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ResolveSection(sections, tc.query)
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("err = %v, want substring %q", err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected err: %v", err)
			}
			if got.Index != tc.wantIndex {
				t.Errorf("got index %d, want %d", got.Index, tc.wantIndex)
			}
		})
	}

	slice, err := ExtractSection(src, "Beta > Setup", true)
	if err != nil {
		t.Fatalf("ExtractSection err: %v", err)
	}
	wantContent := "L6: ## Setup\nL7: b setup\nL8: ### Deep Dive\nL9: details"
	if slice.Content != wantContent {
		t.Errorf("ExtractSection content:\n%s\nwant:\n%s", slice.Content, wantContent)
	}
}

func TestApplySectionEditModesAndCRLF(t *testing.T) {
	base := "# One\nline 1\n\n# Two\nline 2\n"

	tests := []struct {
		name    string
		src     string
		query   string
		op      EditOp
		content string
		want    string
	}{
		{
			name:    "replace",
			src:     base,
			query:   "One",
			op:      OpReplace,
			content: "# One Updated\nnew line",
			want:    "# One Updated\nnew line\n# Two\nline 2\n",
		},
		{
			name:    "replace_body",
			src:     base,
			query:   "One",
			op:      OpReplaceBody,
			content: "replaced body\n",
			want:    "# One\nreplaced body\n# Two\nline 2\n",
		},
		{
			name:    "append",
			src:     base,
			query:   "One",
			op:      OpAppend,
			content: "appended line",
			want:    "# One\nline 1\nappended line\n\n# Two\nline 2\n",
		},
		{
			name:    "prepend",
			src:     base,
			query:   "One",
			op:      OpPrepend,
			content: "prepended line",
			want:    "# One\nprepended line\nline 1\n\n# Two\nline 2\n",
		},
		{
			name:    "insert_after",
			src:     "# One\nline 1\n# Two\nline 2\n",
			query:   "One",
			op:      OpInsertAfter,
			content: "# Inserted\nhi",
			want:    "# One\nline 1\n\n# Inserted\nhi\n\n# Two\nline 2\n",
		},
		{
			name:    "delete",
			src:     base,
			query:   "One",
			op:      OpDelete,
			content: "",
			want:    "# Two\nline 2\n",
		},
		{
			name:    "crlf preservation",
			src:     "# One\r\nline 1\r\n# Two\r\nline 2\r\n",
			query:   "One",
			op:      OpAppend,
			content: "line 1b\nline 1c",
			want:    "# One\r\nline 1\r\nline 1b\r\nline 1c\r\n# Two\r\nline 2\r\n",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, _, err := ApplySectionEdit([]byte(tc.src), tc.query, tc.op, tc.content)
			if err != nil {
				t.Fatalf("ApplySectionEdit err: %v", err)
			}
			if string(got) != tc.want {
				t.Errorf("got:\n%q\nwant:\n%q", string(got), tc.want)
			}
		})
	}
}

func TestApplyLineRangeEdit(t *testing.T) {
	src := []byte("a\r\nb\r\nc\r\nd\r\n")
	got, err := ApplyLineRangeEdit(src, 2, 3, "x\ny")
	if err != nil {
		t.Fatalf("ApplyLineRangeEdit err: %v", err)
	}
	want := "a\r\nx\r\ny\r\nd\r\n"
	if string(got) != want {
		t.Errorf("got %q, want %q", string(got), want)
	}

	for _, rng := range [][2]int{{0, 1}, {3, 2}, {1, 5}} {
		if _, err := ApplyLineRangeEdit(src, rng[0], rng[1], "z"); err == nil {
			t.Errorf("expected bounds error for range %v", rng)
		}
	}
}

func TestLintMarkdown(t *testing.T) {
	root := t.TempDir()
	if err := os.MkdirAll(filepath.Join(root, "docs"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "docs", "ok.md"), []byte("# OK\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "README.md"), []byte("# Root\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name     string
		rel      string
		src      string
		wantSubs []string
		wantZero bool
	}{
		{
			name: "unclosed fence",
			rel:  "docs/guide.md",
			src:  "# Title\n```go\nfmt.Println(1)\n",
			wantSubs: []string{
				"docs/guide.md:2: unclosed fenced code block (```)",
			},
		},
		{
			name: "broken and valid links",
			rel:  "docs/guide.md",
			src: strings.Join([]string{
				"# Links",
				"[ok](ok.md#sec)",
				"[root](../README.md?foo=1)",
				"[web](https://example.com)",
				"[mail](mailto:a@b.com)",
				"[anchor](#local)",
				"[placeholder](<path>)",
				"`[inline](missing.md)`",
				"```",
				"[fenced](missing.md)",
				"```",
				"[broken](does-not-exist.md#top)",
			}, "\n"),
			wantSubs: []string{
				"docs/guide.md:12: broken relative link \"does-not-exist.md#top\"",
			},
		},
		{
			name: "duplicate heading path",
			rel:  "docs/guide.md",
			src:  "# A\n## Sub\n## Sub\n",
			wantSubs: []string{
				"docs/guide.md:3: duplicate heading path \"A > Sub\"",
			},
		},
		{
			name: "claims missing status tag",
			rel:  "CLAIMS.md",
			src: strings.Join([]string{
				"| Claim | Status |",
				"| --- | --- |",
				"| Fast path | [SHIPPED] |",
				"| Missing tag | pending |",
				"| [Link only](README.md) | none |",
			}, "\n"),
			wantSubs: []string{
				"CLAIMS.md:4: CLAIMS.md table row missing bracketed status tag",
				"CLAIMS.md:5: CLAIMS.md table row missing bracketed status tag",
			},
		},
		{
			name:     "clean doc",
			rel:      "docs/clean.md",
			src:      "# Clean\n[ok](ok.md)\n",
			wantZero: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			issues := LintMarkdown(tc.rel, []byte(tc.src), root)
			if tc.wantZero {
				if len(issues) != 0 {
					t.Fatalf("expected 0 issues, got %v", issues)
				}
				return
			}
			if len(issues) != len(tc.wantSubs) {
				t.Fatalf("got %d issues %v, want %d %v", len(issues), issues, len(tc.wantSubs), tc.wantSubs)
			}
			for i, sub := range tc.wantSubs {
				if !strings.Contains(issues[i], sub) {
					t.Errorf("issue[%d] = %q, want substring %q", i, issues[i], sub)
				}
			}
		})
	}
}
