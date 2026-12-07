package witness

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func witnessPinFixture(t *testing.T) (cand, pin string) {
	t.Helper()
	root := t.TempDir()
	pin = filepath.Join(root, "pin")
	dirty := filepath.Join(root, "fak")
	cand = filepath.Join(root, "cand")
	write := func(path, body string) {
		t.Helper()
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for _, dir := range []string{pin, dirty} {
		write(filepath.Join(dir, "go.mod"), "module github.com/anthony-chaudhary/fak\n\ngo 1.22\n")
		write(filepath.Join(dir, "lib", "lib.go"), "package lib\n\nfunc Ok() int { return 1 }\n")
	}
	write(filepath.Join(dirty, "lib", "wip.go"), "package lib\n\nfunc Wip() int { return undefinedSymbol }\n")
	write(filepath.Join(cand, "go.mod"), "module example.com/cand\n\ngo 1.22\n")
	write(filepath.Join(cand, "go.work"), "go 1.22\n\nuse (\n\t.\n\t../fak\n)\n")
	write(filepath.Join(cand, "pkg", "use.go"), "package pkg\n\nimport \"github.com/anthony-chaudhary/fak/lib\"\n\nfunc Use() int { return lib.Ok() }\n")
	return cand, pin
}

// fak-test:runtime medium est=3s lane=default
// fak-test:justify why=regression when=changed:internal/witness/pinned_gowork.go
func TestWitnessGoBuildResolvesPinnedDependencyNotDirtySibling(t *testing.T) {
	cand, pin := witnessPinFixture(t)
	t.Setenv("GOWORK", "")
	t.Setenv(PublicDependencyRootEnv, "")
	if _, code, _ := commandRunner(context.Background(), cand, "go", "build", "./..."); code == 0 {
		t.Fatalf("control: unpinned witness build must resolve the dirty sibling and fail")
	}
	t.Setenv(PublicDependencyRootEnv, pin)
	out, code, err := commandRunner(context.Background(), cand, "go", "list", "-m", "-f", "{{.Dir}}", "github.com/anthony-chaudhary/fak")
	if err != nil || code != 0 {
		t.Fatalf("go list -m: code=%d err=%v out=%s", code, err, out)
	}
	got := filepath.Clean(strings.TrimSpace(out))
	if !strings.EqualFold(got, pin) {
		t.Fatalf("public dependency must resolve to the pinned root %s, got %s", pin, got)
	}
	if out, code, _ := commandRunner(context.Background(), cand, "go", "build", "./..."); code != 0 {
		t.Fatalf("pinned witness build must pass, code=%d out=%s", code, out)
	}
}
