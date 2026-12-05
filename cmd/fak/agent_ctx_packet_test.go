package main

import (
	"context"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

func TestCtxPacketParseTarget(t *testing.T) {
	cases := map[string]ctxTarget{
		"a/b.go":          {Path: "a/b.go"},
		"a/b.go:Run":      {Path: "a/b.go", Symbol: "Run"},
		"a/b.go:(*S).Run": {Path: "a/b.go", Symbol: "(*S).Run"},
		`C:\x\b.go`:       {Path: `C:\x\b.go`},
	}
	for in, want := range cases {
		if got := parseCtxTarget(in); got != want {
			t.Fatalf("%q: got %+v want %+v", in, got, want)
		}
	}
}

func TestCtxPacketSliceVersionAndTestGuidance(t *testing.T) {
	dir := t.TempDir()
	src := "package p\n\nfunc Alpha() int { return 1 }\n\nfunc Beta() int { return 2 }\n"
	if err := os.WriteFile(filepath.Join(dir, "p.go"), []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := buildTicketContextPacket(context.Background(), dir, []string{"p.go:Beta", "missing.go:X"}, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !regexp.MustCompile(`p\.go version=fv1:[0-9a-f]{64}`).MatchString(got) {
		t.Fatalf("missing fv1 version: %s", got)
	}
	if !strings.Contains(got, "Beta") || strings.Contains(got, "Alpha") {
		t.Fatalf("slice not symbol-scoped: %s", got)
	}
	if !strings.Contains(got, "p_<topic>_test.go") {
		t.Fatalf("missing test naming guidance: %s", got)
	}
	if !strings.Contains(got, "missing.go: unavailable") {
		t.Fatalf("missing file not reported: %s", got)
	}
}

func TestCtxPacketPrependAndEmpty(t *testing.T) {
	if got := prependTicketContextPacket(context.Background(), t.TempDir(), nil, "task"); got != "task" {
		t.Fatalf("empty specs changed task: %q", got)
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "p.go"), []byte("package p\n\nfunc A() {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	got := prependTicketContextPacket(context.Background(), dir, []string{"p.go:A"}, "fix it")
	if !strings.HasPrefix(got, "[fak ctx packet]") || !strings.HasSuffix(got, "fix it") {
		t.Fatalf("bad prepend: %q", got)
	}
}

func TestCtxTargetListSet(t *testing.T) {
	var l ctxTargetList
	if err := l.Set("a.go:X, b.go"); err != nil || len(l) != 2 {
		t.Fatalf("got %v %v", l, err)
	}
}
