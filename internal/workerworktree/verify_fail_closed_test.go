package workerworktree

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// verifyFakeGit answers the fixed git plumbing verifyPreparedWorktree issues.
// Any command not in answers fails loudly so a test cannot pass by accident.
func verifyFakeGit(t *testing.T, base string, answers map[string]string) GitRunner {
	t.Helper()
	fixed := map[string]string{
		"rev-parse HEAD":            base + "\n",
		"status --porcelain":        "",
		"rev-parse --git-dir":       "", // filled per test below
		"ls-files -t":               "",
		"ls-tree -r --name-only HEAD": "",
	}
	for k, v := range answers {
		fixed[k] = v
	}
	return func(_ string, args []string) (int, string) {
		key := strings.Join(args, " ")
		out, ok := fixed[key]
		if !ok {
			return 1, "unexpected git call: " + key
		}
		return 0, out
	}
}

// newVerifyWorktree builds a worktree directory with a git dir, so the
// existing HEAD/status/lock checks pass and only the completeness checks decide.
func newVerifyWorktree(t *testing.T) (wt, gitDir string) {
	t.Helper()
	wt = filepath.Join(t.TempDir(), "fak-worker-wt-verify-fc")
	gitDir = filepath.Join(wt, ".gitdir")
	if err := os.MkdirAll(gitDir, 0o755); err != nil {
		t.Fatal(err)
	}
	return wt, gitDir
}

func withGitDir(gitDir string) map[string]string {
	return map[string]string{"rev-parse --git-dir": gitDir}
}

func writeVerifyFile(t *testing.T, path string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
}

// Fail-open regression: today a worktree whose index tracks zero entries passes
// verification (empty `status --porcelain` looks clean). It must fail closed.

// Fail-open regression: a partial index (fewer entries than HEAD) is incomplete.
func TestVerifyPreparedWorktreeFailsClosedOnPartialIndex(t *testing.T) {
	base := strings.Repeat("e", 40)
	wt, gitDir := newVerifyWorktree(t)
	writeVerifyFile(t, filepath.Join(wt, "main.go"))
	answers := withGitDir(gitDir)
	answers["ls-files -t"] = "H main.go\n"
	answers["ls-tree -r --name-only HEAD"] = "main.go\nother.go\n"

	res := verifyPreparedWorktree(Result{OK: true, Path: wt, BaseSHA: base}, verifyFakeGit(t, base, answers))
	if res.OK || res.Code != PrepareCodeIncomplete {
		t.Fatalf("partial index must fail closed, got %+v", res)
	}
}

// Fail-open regression: go.mod tracked at HEAD but absent on disk (a sparse
// checkout that skipped the root module file) must not be reported ready.
func TestVerifyPreparedWorktreeFailsClosedWhenGoModMissing(t *testing.T) {
	base := strings.Repeat("f", 40)
	wt, gitDir := newVerifyWorktree(t)
	writeVerifyFile(t, filepath.Join(wt, "main.go"))
	answers := withGitDir(gitDir)
	answers["ls-files -t"] = "H main.go\nS go.mod\n"
	answers["ls-tree -r --name-only HEAD"] = "main.go\ngo.mod\n"

	res := verifyPreparedWorktree(Result{OK: true, Path: wt, BaseSHA: base}, verifyFakeGit(t, base, answers))
	if res.OK || res.Code != PrepareCodeIncomplete || !strings.Contains(res.Reason, "go.mod") {
		t.Fatalf("missing go.mod must fail closed, got %+v", res)
	}
}

// Fail-open regression: a sparse-cone directory that HEAD tracks must be
// materialized (non-skip-worktree entries present on disk), or prepare fails.
func TestVerifyPreparedWorktreeFailsClosedWhenSparseConeNotMaterialized(t *testing.T) {
	base := strings.Repeat("a", 40)
	wt, gitDir := newVerifyWorktree(t)
	writeVerifyFile(t, filepath.Join(wt, "main.go"))
	answers := withGitDir(gitDir)
	answers["ls-files -t"] = "H main.go\nS cmd/fak/main.go\n"
	answers["ls-tree -r --name-only HEAD"] = "main.go\ncmd/fak/main.go\n"

	res := verifyPreparedWorktreeWithOptions(Result{OK: true, Path: wt, BaseSHA: base}, verifyFakeGit(t, base, answers),
		PrepareOptions{SparseCone: []string{"cmd/fak"}})
	if res.OK || res.Code != PrepareCodeIncomplete || !strings.Contains(res.Reason, "cmd/fak") {
		t.Fatalf("unmaterialized sparse cone must fail closed, got %+v", res)
	}
}

// Fail-open regression: `exit 0 with no worktree dir` must never be ready.
func TestVerifyPreparedWorktreeFailsClosedWhenDirMissing(t *testing.T) {
	base := strings.Repeat("c", 40)
	wt := filepath.Join(t.TempDir(), "fak-worker-wt-gone")
	answers := withGitDir(filepath.Join(wt, ".gitdir"))
	answers["ls-files -t"] = "H main.go\n"
	answers["ls-tree -r --name-only HEAD"] = "main.go\n"

	res := verifyPreparedWorktree(Result{OK: true, Path: wt, BaseSHA: base}, verifyFakeGit(t, base, answers))
	if res.OK {
		t.Fatalf("missing worktree directory must not verify ready, got %+v", res)
	}
}

// Negative control: a complete, materialized tree still verifies, so the
// stricter checks do not refuse healthy prepares.
func TestVerifyPreparedWorktreeAcceptsCompleteTree(t *testing.T) {
	base := strings.Repeat("9", 40)
	wt, gitDir := newVerifyWorktree(t)
	writeVerifyFile(t, filepath.Join(wt, "main.go"))
	writeVerifyFile(t, filepath.Join(wt, "go.mod"))
	writeVerifyFile(t, filepath.Join(wt, "cmd", "fak", "main.go"))
	answers := withGitDir(gitDir)
	answers["ls-files -t"] = "H main.go\nH go.mod\nH cmd/fak/main.go\n"
	answers["ls-tree -r --name-only HEAD"] = "main.go\ngo.mod\ncmd/fak/main.go\n"

	res := verifyPreparedWorktreeWithOptions(Result{OK: true, Path: wt, BaseSHA: base}, verifyFakeGit(t, base, answers),
		PrepareOptions{SparseCone: []string{"cmd/fak"}})
	if !res.OK {
		t.Fatalf("complete materialized tree must verify, got %+v", res)
	}
}

// Budget regression: when the sparse checkout itself fails, prepare must fail
// typed and must NOT silently run a full-tree `checkout --force` / `reset --hard`
// under the same shared budget (the path that stalled prepares for 11+ minutes
// and could leave a half-written tree).
func TestPrepareSparseCheckoutFailureFailsTypedWithoutFullCheckout(t *testing.T) {
	t.Setenv(PoolCapEnv, "0")
	root := t.TempDir()
	wtRoot := t.TempDir()
	var calls []string
	git := func(_ string, args []string) (int, string) {
		joined := strings.Join(args, " ")
		calls = append(calls, joined)
		switch {
		case args[0] == "rev-parse":
			return 0, "abc123def456"
		case strings.HasSuffix(joined, "checkout --force abc123def456") || strings.Contains(joined, "checkout --force"):
			return 1, "error: unable to write index"
		}
		return 0, ""
	}
	res := PrepareWithOptions(root, "cmd", "sparsefail1", "abc123def456", wtRoot, git, PrepareOptions{
		SparseCone: []string{"internal/workerworktree"},
	})
	if res.OK || res.Code != PrepareCodeSparseFailed {
		t.Fatalf("sparse checkout failure must fail typed with %s, got %+v", PrepareCodeSparseFailed, res)
	}
	for _, c := range calls {
		if strings.Contains(c, "reset --hard") {
			t.Fatalf("sparse failure must not fall back to reset --hard; calls: %v", calls)
		}
	}
}
