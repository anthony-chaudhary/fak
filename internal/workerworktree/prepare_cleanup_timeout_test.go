package workerworktree

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func initStandaloneGitRepo(t *testing.T) (string, string) {
	t.Helper()
	repo := t.TempDir()
	runGit := func(args ...string) string {
		cmd := exec.Command("git", append([]string{"-C", repo}, args...)...)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("git %v: %v (%s)", args, err, string(out))
		}
		return strings.TrimSpace(string(out))
	}
	runGit("init")
	runGit("config", "user.email", "test@example.com")
	runGit("config", "user.name", "Test User")
	if err := os.WriteFile(filepath.Join(repo, "README.md"), []byte("hello\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	runGit("add", "README.md")
	runGit("commit", "-m", "init")
	return repo, runGit("rev-parse", "HEAD")
}

func TestPrepareOwnedBoundedCleanupTimeout(t *testing.T) {
	repo, headSHA := initStandaloneGitRepo(t)
	wtRoot := t.TempDir()

	prev := prepareCleanupHook
	prepareCleanupHook = func(ctx context.Context, _, _ string, _ GitRunner) {
		if ctx != nil {
			<-ctx.Done()
		}
	}
	t.Cleanup(func() { prepareCleanupHook = prev })

	start := time.Now()
	res := PrepareOwnedBoundedWithOptions(repo, "lane-timeout", "k1", headSHA, wtRoot, OwnerStamp{}, 40*time.Millisecond, PrepareOptions{})
	elapsed := time.Since(start)

	if res.OK {
		t.Fatalf("expected timeout failure, got OK result: %+v", res)
	}
	if res.Code != "PREPARE_TIMEOUT" {
		t.Fatalf("code = %q, want PREPARE_TIMEOUT (reason=%q)", res.Code, res.Reason)
	}
	if !strings.Contains(res.Reason, "cleanup") {
		t.Fatalf("reason = %q, want stage-specific cleanup mention", res.Reason)
	}
	if elapsed > 2*time.Second {
		t.Fatalf("prepare exceeded declared budget badly: elapsed=%s", elapsed)
	}
	target := Path("lane-timeout", "k1", wtRoot)
	if _, err := os.Stat(target); !os.IsNotExist(err) {
		t.Fatalf("target worktree %s must not exist on cleanup timeout (err=%v)", target, err)
	}
	if _, err := os.Stat(OwnerStampPath(target)); !os.IsNotExist(err) {
		t.Fatalf("owner stamp must not exist on cleanup timeout (err=%v)", err)
	}
}

func TestPrepareOwnedBoundedRealStandaloneReceipt(t *testing.T) {
	repo, headSHA := initStandaloneGitRepo(t)
	wtRoot := t.TempDir()

	start := time.Now()
	res := PrepareOwnedBoundedWithOptions(repo, "lane-ok", "k2", headSHA, wtRoot, OwnerStamp{PID: os.Getpid()}, 15*time.Second, PrepareOptions{})
	elapsed := time.Since(start)

	if !res.OK {
		t.Fatalf("standalone prepare failed after %s: %+v", elapsed, res)
	}
	if res.BaseSHA != headSHA {
		t.Fatalf("BaseSHA = %q, want %q", res.BaseSHA, headSHA)
	}
	if _, err := os.Stat(filepath.Join(res.Path, "README.md")); err != nil {
		t.Fatalf("prepared worktree missing README.md: %v", err)
	}
}
