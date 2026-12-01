package codetools

import (
	"context"
	"path/filepath"
	"strings"
	"testing"
)

func resultWarnings(t *testing.T, out []byte) []string {
	t.Helper()
	raw, _ := decodeResult(t, out)["warnings"].([]any)
	var ws []string
	for _, w := range raw {
		s, _ := w.(string)
		ws = append(ws, s)
	}
	return ws
}

func TestWriteGoWitnessWarnsOnUnformattedAndBrokenGo(t *testing.T) {
	ts, _ := newTestToolset(t)
	cases := []struct {
		path, content, want string
	}{
		{"clean.go", "package p\n\nfunc F() int { return 1 }\n", ""},
		{"unfmt.go", "package p\nfunc F() int {\nreturn 1\n}\n", "not gofmt-clean"},
		{"broken.go", "package p\n\nfunc F( {\n", "no longer parses as Go (first syntax error near line 3)"},
		{"notes.md", "package p\nfunc F( {\n", ""},
	}
	for _, c := range cases {
		out, bad := ts.write(context.Background(), argsOf(t, WriteArgs{FilePath: c.path, Content: c.content, Mode: "create"}))
		if bad {
			t.Fatalf("%s: write refused: %s", c.path, out)
		}
		ws := resultWarnings(t, out)
		if c.want == "" {
			if len(ws) != 0 {
				t.Fatalf("%s: warnings = %q, want none", c.path, ws)
			}
			continue
		}
		if len(ws) != 1 || !strings.Contains(ws[0], c.want) {
			t.Fatalf("%s: warnings = %q, want one containing %q", c.path, ws, c.want)
		}
	}
}

func TestEditGoWitnessWarnsAfterEditBreaksFormatting(t *testing.T) {
	ts, root := newTestToolset(t)
	mustWrite(t, filepath.Join(root, "a.go"), "package p\n\nfunc F() int { return 1 }\n")
	version := observedVersion(t, ts, "a.go")
	out, bad := ts.edit(context.Background(), argsOf(t, EditArgs{FilePath: "a.go", OldString: "func F() int { return 1 }", NewString: "func F()   int { return 1 }", ExpectedVersion: version}))
	if bad {
		t.Fatalf("edit refused: %s", out)
	}
	if ws := resultWarnings(t, out); len(ws) != 1 || !strings.Contains(ws[0], "gofmt -w a.go") {
		t.Fatalf("warnings = %q, want gofmt remedy", ws)
	}
	version = observedVersion(t, ts, "a.go")
	out, bad = ts.edit(context.Background(), argsOf(t, EditArgs{FilePath: "a.go", OldString: "func F()   int", NewString: "func F() int", ExpectedVersion: version}))
	if bad {
		t.Fatalf("repair edit refused: %s", out)
	}
	if ws := resultWarnings(t, out); len(ws) != 0 {
		t.Fatalf("clean edit warnings = %q, want none", ws)
	}
}

func TestMissingExpectedVersionNamesTheReadStep(t *testing.T) {
	for name, r := range map[string]*Refusal{
		"edit":      EditArgs{FilePath: "a.go", OldString: "x"}.Validate(),
		"overwrite": WriteArgs{FilePath: "a.go", Mode: "overwrite"}.Validate(),
	} {
		if r == nil || !strings.Contains(r.Detail, "Read the file first") || !strings.Contains(r.Detail, "missing required field: expected_version") {
			t.Fatalf("%s: refusal = %+v, want read-first guidance", name, r)
		}
	}
}
