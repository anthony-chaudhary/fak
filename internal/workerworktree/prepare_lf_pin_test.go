package workerworktree

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func lfPinFixtureGit(t *testing.T, dir string, args ...string) string {
	t.Helper()
	cmd := exec.Command("git", append([]string{"-C", dir}, args...)...)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("git %v in %s: %v (%s)", args, dir, err, out)
	}
	return strings.TrimSpace(string(out))
}

// fak-test:justify why=regression when=changed:internal/workerworktree/**
// fak-test:runtime medium est=5s lane=default
func TestPrepareWorkerWorktreePinsLFCheckoutNoCRLFTrackedText(t *testing.T) {
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git not on PATH")
	}
	t.Setenv(PoolCapEnv, "0")
	repo, _ := initStandaloneGitRepo(t)
	lfPinFiles := map[string]string{
		".gitattributes": "* text=auto\n",
		"pkg/lfpin.go":   "package pkg\n\nfunc LFPin() {}\n",
		"notes/lfpin.md": "one\ntwo\n",
	}
	for rel, body := range lfPinFiles {
		abs := filepath.Join(repo, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(abs), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(abs, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	lfPinFixtureGit(t, repo, "add", "-A")
	lfPinFixtureGit(t, repo, "commit", "-m", "lf fixtures")
	base := lfPinFixtureGit(t, repo, "rev-parse", "HEAD")
	lfPinFixtureGit(t, repo, "config", "core.autocrlf", "true")
	lfPinFixtureGit(t, repo, "config", "core.eol", "crlf")

	cases := []struct {
		name  string
		opts  PrepareOptions
		files []string
	}{
		{name: "full", opts: PrepareOptions{NoSparse: true}, files: []string{".gitattributes", "pkg/lfpin.go", "notes/lfpin.md"}},
		{name: "sparse-cone", opts: PrepareOptions{SparseCone: []string{"pkg"}}, files: []string{".gitattributes", "pkg/lfpin.go"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res := PrepareWithOptions(repo, "lfpin", tc.name, base, t.TempDir(), nil, tc.opts)
			if !res.OK {
				t.Fatalf("prepare failed: %+v", res)
			}
			t.Cleanup(func() { ForceReap(repo, res.Path, nil) })
			if got := lfPinFixtureGit(t, res.Path, "config", "--worktree", "--get", "core.eol"); got != "lf" {
				t.Fatalf("worktree core.eol = %q, want lf", got)
			}
			if got := lfPinFixtureGit(t, res.Path, "config", "--worktree", "--get", "core.autocrlf"); got != "false" {
				t.Fatalf("worktree core.autocrlf = %q, want false", got)
			}
			eol := lfPinFixtureGit(t, res.Path, "ls-files", "--eol")
			for _, line := range strings.Split(eol, "\n") {
				fields := strings.Fields(line)
				if len(fields) >= 2 && (fields[1] == "w/crlf" || fields[1] == "w/mixed") {
					t.Errorf("tracked text file materialized with CR bytes: %s", line)
				}
			}
			for _, rel := range tc.files {
				got, err := os.ReadFile(filepath.Join(res.Path, filepath.FromSlash(rel)))
				if err != nil {
					t.Fatalf("read %s: %v", rel, err)
				}
				if string(got) != lfPinFiles[rel] {
					t.Errorf("%s bytes = %q, want blob bytes %q", rel, got, lfPinFiles[rel])
				}
			}
		})
	}
}
