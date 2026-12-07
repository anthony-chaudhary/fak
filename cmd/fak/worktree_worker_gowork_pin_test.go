package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func pinWriteFile(t *testing.T, path, body string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
}

func pinFixture(t *testing.T) (cand, pin string) {
	t.Helper()
	root := t.TempDir()
	pin = filepath.Join(root, "pin")
	dirty := filepath.Join(root, "fak")
	cand = filepath.Join(root, "cand")
	for _, dir := range []string{pin, dirty} {
		pinWriteFile(t, filepath.Join(dir, "go.mod"), "module github.com/anthony-chaudhary/fak\n\ngo 1.22\n")
		pinWriteFile(t, filepath.Join(dir, "lib", "lib.go"), "package lib\n\nfunc Ok() int { return 1 }\n")
	}
	pinWriteFile(t, filepath.Join(dirty, "lib", "wip.go"), "package lib\n\nfunc Wip() int { return undefinedSymbol }\n")
	pinWriteFile(t, filepath.Join(cand, "go.mod"), "module example.com/cand\n\ngo 1.22\n")
	pinWriteFile(t, filepath.Join(cand, "go.work"), "go 1.22\n\nuse (\n\t.\n\t../fak\n)\n")
	pinWriteFile(t, filepath.Join(cand, "pkg", "use.go"), "package pkg\n\nimport \"github.com/anthony-chaudhary/fak/lib\"\n\nfunc Use() int { return lib.Ok() }\n")
	return cand, pin
}

func pinBuild(t *testing.T, cand, goWork string) error {
	t.Helper()
	cmd := exec.Command("go", "build", "./...")
	cmd.Dir = cand
	cmd.Env = os.Environ()
	if goWork != "" {
		cmd.Env = append(cmd.Env, "GOWORK="+goWork)
	}
	out, err := cmd.CombinedOutput()
	if err != nil && !strings.Contains(string(out), "undefinedSymbol") && goWork == "" {
		t.Fatalf("unexpected unpinned failure: %v\n%s", err, out)
	}
	return err
}

// fak-test:runtime medium est=3s lane=default
// fak-test:justify why=regression when=changed:cmd/fak/worktree_worker_gowork_pin.go
func TestWorktreeWorkerPinnedGoWorkBuildsCleanPinNotDirtySibling(t *testing.T) {
	cand, pin := pinFixture(t)
	if err := pinBuild(t, cand, ""); err == nil {
		t.Fatalf("control: dirty sibling must fail the unpinned build")
	}
	work, cleanup := worktreeWorkerPinnedGoWork(cand, []string{worktreeWorkerPublicDependencyRootEnv + "=" + pin})
	defer cleanup()
	if work == "" {
		t.Fatalf("pin env with a public go.work must yield a temp go.work")
	}
	if strings.HasPrefix(work, cand) {
		t.Fatalf("temp go.work %s must live outside the candidate", work)
	}
	if err := pinBuild(t, cand, work); err != nil {
		t.Fatalf("pinned build must pass: %v", err)
	}
}

// fak-test:runtime fast est=50ms
// fak-test:justify why=contract when=changed:cmd/fak/worktree_worker_gowork_pin.go
func TestWorktreeWorkerPinnedGoWorkIsInertWithoutValidPin(t *testing.T) {
	cand, pin := pinFixture(t)
	cases := map[string][]string{
		"unset":     nil,
		"relative":  {worktreeWorkerPublicDependencyRootEnv + "=../pin"},
		"not-fak":   {worktreeWorkerPublicDependencyRootEnv + "=" + cand},
		"gowork-on": {worktreeWorkerPublicDependencyRootEnv + "=" + pin, "GOWORK=" + filepath.Join(cand, "go.work")},
	}
	for name, env := range cases {
		work, cleanup := worktreeWorkerPinnedGoWork(cand, env)
		cleanup()
		if work != "" {
			t.Fatalf("%s: want no override, got %s", name, work)
		}
	}
}
