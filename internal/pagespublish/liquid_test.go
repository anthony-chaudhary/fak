package pagespublish

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// ptxLevel3 reproduces docs/explainers/hardware-isa/level-3 before e91409393e:
// PTX inline-asm operand lists outside a {% raw %} block, with no `%}` later in
// the file, which aborted the Pages build with "Tag '{%' was not properly
// terminated".
const ptxLevel3 = `---
title: "The GPU instruction set"
date: 2026-11-18
---

# The GPU instruction set

` + "```cpp" + `
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
` + "```" + `

**The operands** — ` + "`{%0,%1,%2,%3}`" + ` is the output.
`

// goLiteral reproduces docs/integrations/native-harness-dynamic-instructions
// before e91409393e: a multi-line Go composite literal whose `{{ ... }}` Liquid
// silently swallowed.
const goLiteral = "# Dynamic instructions\n\n```go\n" +
	"    return harnesskit.InstructionSnapshot{Fragments: []harnesskit.InstructionFragment{{\n" +
	"        ID:   \"repo-rules\",\n" +
	"        Text: rules,\n" +
	"    }}}, nil\n```\n"

func TestCheckLiquidSyntax(t *testing.T) {
	cases := []struct {
		name    string
		content string
		want    string // "" = must pass; else error substring
	}{
		{"ptx level-3 pre-fix", ptxLevel3, ":10: unterminated Liquid tag '{%'"},
		{"ptx level-3 wrapped in raw", strings.Replace(ptxLevel3, "---\n\n#", "---\n{% raw %}\n\n#", 1) + "{% endraw %}\n", ""},
		{"ptx operand closed later by a real tag", "asm(\"{%0, %1}\");\n{% include x.html %}\n", `unknown Liquid tag "0"`},
		{"tag without a name", "a {% %} b\n", "not followed by a tag name"},
		{"tag starting with punctuation", "a {%, x %} b\n", "not followed by a tag name"},
		{"unknown tag", "{% frobnicate %}\n", `unknown Liquid tag "frobnicate"`},
		{"unterminated variable", "value {{ page.title\n", "unterminated Liquid tag '{{' (no closing }})"},
		{"variable closed by single brace", "x {{Kind: Foo} y\n", "closed by a single '}'"},
		{"go composite literal spans lines", goLiteral, "spans a Go composite literal"},
		{"go literal wrapped in raw", "{% raw %}\n" + goLiteral + "{% endraw %}\n", ""},
		{"unterminated raw block", "{% raw %}\n{%0}\n", "no {% endraw %}"},
		{"valid tags and variables", "{% if page.x %}{{ page.title | escape }}{% endif %}\n{%- seo -%}\n{% include_relative a.md %}\n", ""},
		{"single-line go literal is a terminated variable", "`[]T{{Kind: Foo}}`\n", ""},
		{"multi-line liquid expression", "{{ page.title\n   | escape }}\n", ""},
		{"comment ignores unknown tags", "{% comment %}{% frobnicate %}{% endcomment %}\n", ""},
		{"front matter is not liquid", "---\ntitle: \"{% bad\"\n---\nbody\n", ""},
		{"no liquid at all", "# plain { % } { { } }\n", ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := checkLiquidSyntax("page.md", []byte(tc.content))
			if tc.want == "" {
				if err != nil {
					t.Fatalf("want pass, got %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("want error containing %q, got %v", tc.want, err)
			}
		})
	}
}

func TestAuditSourceLiquidRespectsJekyllRendering(t *testing.T) {
	bad := []byte("asm(\"{%0, %1}\");\n")
	cases := []struct {
		name   string
		file   string
		config string
		body   []byte
		fail   bool
	}{
		{"published markdown", "explainers/level-3.md", "", []byte(ptxLevel3), true},
		{"excluded directory", "notes/level-3.md", "exclude:\n  - notes/\n", bad, false},
		{"excluded glob", "deep/x.md", "exclude:\n  - \"deep/*.md\"\n", bad, false},
		{"excluded file", "dispatch-status.md", "exclude:\n  - dispatch-status.md\n", bad, false},
		{"other config list not excluded", "notes/level-3.md", "plugins:\n  - notes/\n", bad, true},
		{"underscore data dir", "_drafts/x.md", "", bad, false},
		{"layouts are rendered", "_layouts/default.html", "", bad, true},
		{"static html without front matter", "static.html", "", bad, false},
		{"html with front matter", "page.html", "", append([]byte("---\n---\n"), bad...), true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			d := t.TempDir()
			if tc.config != "" {
				if err := os.WriteFile(filepath.Join(d, "_config.yml"), []byte(tc.config), 0o644); err != nil {
					t.Fatal(err)
				}
			}
			p := filepath.Join(d, filepath.FromSlash(tc.file))
			if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(p, tc.body, 0o644); err != nil {
				t.Fatal(err)
			}
			_, err := AuditSource(d)
			if tc.fail && err == nil {
				t.Fatal("want Liquid error, got pass")
			}
			if !tc.fail && err != nil {
				t.Fatalf("want pass, got %v", err)
			}
		})
	}
}
