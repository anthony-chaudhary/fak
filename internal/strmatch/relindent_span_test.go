package strmatch

import (
	"strings"
	"testing"
)

// TestEditSpanAgreesWithEngineMatcher pins EditSpan to MatchAndReplaceRelativeIndent, the matcher the
// Edit engine applies. Whenever EditSpan reports one match, the engine's rewrite must keep the text
// before start and after end byte-for-byte, so the gate's on-disk span is the span the engine replaces.
// Whenever EditSpan reports no unique match and the engine has no exact occurrence to fall back on, the
// engine must refuse too.
func TestEditSpanAgreesWithEngineMatcher(t *testing.T) {
	goBlock := "package x\n\nfunc TestLimits(t *testing.T) {\n\tfor name, limit := range want {\n\t\tif limit <= 0 {\n\t\t\tt.Fatalf(\"%s\", name)\n\t\t}\n\t}\n}\n"
	cases := []struct {
		name    string
		content string
		old     string
		repl    string
		count   int
		ok      bool
	}{
		{"exact unique", goBlock, "\tif limit <= 0 {\n", "\tif limit < 0 {\n", 1, true},
		{"spaces for tabs", goBlock, "    for name, limit := range want {\n        if limit <= 0 {\n            t.Fatalf(\"%s\", name)\n        }\n    }\n", "", 1, true},
		{"different leading indent", goBlock, "  if limit <= 0 {\n    t.Fatalf(\"%s\", name)\n  }\n", "  if limit < 0 {\n    t.Fatalf(\"%s\", name)\n  }\n", 1, true},
		{"crlf content, lf old", strings.ReplaceAll(goBlock, "\n", "\r\n"), "    if limit <= 0 {\n", "    if limit < 0 {\n", 1, true},
		{"no match", goBlock, "    func TestAbsent(t *testing.T) {\n    }\n", "", 0, false},
		{"ambiguous tolerant", "a {\n\tx()\n}\nb {\n\tx()\n}\n", "    x()\n", "", 2, false},
		{"ambiguous exact", "x()\nx()\n", "x()\n", "", 2, false},
		{"blank old", goBlock, "   \n", "", 0, false},
		{"empty old", goBlock, "", "", 0, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			start, end, count, ok := EditSpan(tc.content, tc.old)
			if count != tc.count || ok != tc.ok {
				t.Fatalf("EditSpan count=%d ok=%v, want count=%d ok=%v", count, ok, tc.count, tc.ok)
			}
			if !ok {
				return
			}
			if start < 0 || end < start || end > len(tc.content) {
				t.Fatalf("EditSpan span [%d,%d) outside content of %d bytes", start, end, len(tc.content))
			}
			got, engineOK := MatchAndReplaceRelativeIndent(tc.content, tc.old, tc.repl)
			if !engineOK {
				t.Fatalf("engine refused a span EditSpan reports as the unique match")
			}
			if !strings.HasPrefix(got, tc.content[:start]) || !strings.HasSuffix(got, tc.content[end:]) {
				t.Fatalf("engine rewrite does not keep the text outside the EditSpan [%d,%d)", start, end)
			}
		})
	}
}

// TestEditSpanRefusesWhatEngineRefuses pins the non-unique side: where EditSpan reports no unique
// tolerant match, the engine's tolerant matcher must not apply either.
func TestEditSpanRefusesWhatEngineRefuses(t *testing.T) {
	content := "a {\n\tx()\n}\nb {\n\tx()\n}\n"
	if _, _, count, ok := EditSpan(content, "    x()\n"); ok || count != 2 {
		t.Fatalf("ambiguous tolerant old: want count 2 and not ok, got count=%d ok=%v", count, ok)
	}
	if _, engineOK := MatchAndReplaceRelativeIndent(content, "    x()\n", ""); engineOK {
		t.Fatalf("engine applied an ambiguous tolerant match")
	}
}

// TestEditReplacementMatchesEngineWrite pins EditReplacement to the text MatchAndReplaceRelativeIndent
// writes. An exact occurrence writes new_string unchanged. A tolerant match re-indents new_string, and
// the rewrite can change a raw-string literal line, which the gate must see in repl.
func TestEditReplacementMatchesEngineWrite(t *testing.T) {
	content := "package x\n\nfunc TestB(t *testing.T) {\n\ts := `\n  b`\n}\n"
	oldStr := "    func TestB(t *testing.T) {\n        s := `\n    b`\n    }\n"
	newStr := "  func TestB(t *testing.T) {\n        s := `\n  b`\n  }\n"
	start, end, repl, ok := EditReplacement(content, oldStr, newStr)
	if !ok {
		t.Fatalf("EditReplacement refused a unique tolerant match")
	}
	if repl == newStr {
		t.Fatalf("a tolerant match must write the re-indented replacement, not new_string verbatim")
	}
	if !strings.Contains(repl, "\nb`") || strings.Contains(repl, "\n  b`") {
		t.Fatalf("the literal line should be rewritten by the engine's re-indent, got %q", repl)
	}
	engine, engineOK := MatchAndReplaceRelativeIndent(content, oldStr, newStr)
	if !engineOK || engine != content[:start]+repl+content[end:] {
		t.Fatalf("EditReplacement does not match the engine write:\nengine %q\ngate   %q", engine, content[:start]+repl+content[end:])
	}
	exact := "x()\n"
	if _, _, got, ok := EditReplacement("a\nx()\nb\n", exact, "y()\n"); !ok || got != "y()\n" {
		t.Fatalf("an exact match must write new_string verbatim, got %q ok=%v", got, ok)
	}
	if _, _, _, ok := EditReplacement("x()\nx()\n", exact, "y()\n"); ok {
		t.Fatalf("an ambiguous exact match must be refused")
	}
}
