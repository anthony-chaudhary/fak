package workerworktree

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestLandCaptureIgnoresWorkerDiffConfig(t *testing.T) {
	root := t.TempDir()
	runGitOrFail := func(dir string, args ...string) string {
		t.Helper()
		rc, out := defaultGit(dir, args)
		if rc != 0 {
			t.Fatalf("git %v in %s failed (rc=%d): %s", args, dir, rc, out)
		}
		return strings.TrimSpace(out)
	}

	runGitOrFail(root, "init", "-b", "main")
	runGitOrFail(root, "config", "user.name", "Test User")
	runGitOrFail(root, "config", "user.email", "test@example.com")
	runGitOrFail(root, "config", "commit.gpgsign", "false")
	runGitOrFail(root, "config", "extensions.worktreeConfig", "true")

	tracked := filepath.Join(root, "hello.txt")
	if err := os.WriteFile(tracked, []byte("initial\n"), 0o644); err != nil {
		t.Fatalf("write tracked file: %v", err)
	}
	runGitOrFail(root, "add", "hello.txt")
	runGitOrFail(root, "commit", "-m", "init")
	baseSHA := runGitOrFail(root, "rev-parse", "HEAD")

	wtParent := t.TempDir()
	wtPath := filepath.Join(wtParent, WorktreeMarker+"-neutral-test")
	runGitOrFail(root, "worktree", "add", "--detach", wtPath, baseSHA)

	poisonDir := t.TempDir()
	poisonMarker := filepath.Join(poisonDir, "triggered.txt")
	poisonCmd := "sh -c 'echo poisoned > " + filepath.ToSlash(poisonMarker) + "; exit 1'"
	if runtime.GOOS == "windows" {
		poisonCmd = "cmd /c echo poisoned > \"" + poisonMarker + "\" && exit /b 1"
	}

	runGitOrFail(wtPath, "config", "--worktree", "diff.external", poisonCmd)
	runGitOrFail(wtPath, "config", "--worktree", "core.hooksPath", poisonDir)
	runGitOrFail(wtPath, "config", "--worktree", "core.fsmonitor", poisonCmd)
	runGitOrFail(wtPath, "config", "--worktree", "diff.poison.textconv", poisonCmd)
	if err := os.WriteFile(filepath.Join(wtPath, ".gitattributes"), []byte("hello.txt diff=poison\n"), 0o644); err != nil {
		t.Fatalf("write .gitattributes: %v", err)
	}
	if err := os.WriteFile(filepath.Join(wtPath, "hello.txt"), []byte("updated from worker\n"), 0o644); err != nil {
		t.Fatalf("write worker edit: %v", err)
	}
	if err := os.WriteFile(filepath.Join(wtPath, "new.txt"), []byte("brand new file\n"), 0o644); err != nil {
		t.Fatalf("write untracked file: %v", err)
	}

	msgFile := filepath.Join(t.TempDir(), "msg.txt")
	if err := os.WriteFile(msgFile, []byte("feat: neutral capture test\n"), 0o644); err != nil {
		t.Fatalf("write commit msg: %v", err)
	}

	var recordedWtCalls [][]string
	recordingGit := func(dir string, args []string) (int, string) {
		if samePath(dir, wtPath) {
			cp := append([]string(nil), args...)
			recordedWtCalls = append(recordedWtCalls, cp)
		}
		return defaultGit(dir, args)
	}

	res := Land(root, wtPath, baseSHA, msgFile, []string{"hello.txt", "new.txt"}, nil, recordingGit)
	if !res.OK || !res.Committed {
		t.Fatalf("Land failed with poisoned worker config: %+v", res)
	}
	if _, err := os.Stat(poisonMarker); err == nil {
		t.Fatalf("poisoned external diff/fsmonitor/textconv command was executed")
	}

	gotHello, err := os.ReadFile(filepath.Join(root, "hello.txt"))
	if err != nil {
		t.Fatalf("read landed hello.txt: %v", err)
	}
	if string(gotHello) != "updated from worker\n" {
		t.Fatalf("landed hello.txt = %q, want %q", string(gotHello), "updated from worker\n")
	}
	gotNew, err := os.ReadFile(filepath.Join(root, "new.txt"))
	if err != nil {
		t.Fatalf("read landed new.txt: %v", err)
	}
	if string(gotNew) != "brand new file\n" {
		t.Fatalf("landed new.txt = %q, want %q", string(gotNew), "brand new file\n")
	}

	wantPrefix := neutralCaptureArgs()
	if len(recordedWtCalls) == 0 {
		t.Fatalf("expected recorded worker-tree git calls")
	}
	for _, call := range recordedWtCalls {
		if len(call) < len(wantPrefix) {
			t.Fatalf("worker-tree git call missing neutral prefix: %v", call)
		}
		for i, want := range wantPrefix {
			if call[i] != want {
				t.Fatalf("worker-tree git call %v arg[%d] = %q, want %q", call, i, call[i], want)
			}
		}
		subcmd := call[len(wantPrefix)]
		if subcmd == "diff" {
			joined := strings.Join(call, " ")
			if !strings.Contains(joined, "--no-ext-diff") || !strings.Contains(joined, "--no-textconv") {
				t.Fatalf("worker-tree diff call missing --no-ext-diff/--no-textconv: %v", call)
			}
		}
	}
}

func TestDefaultGitScrubsGitEnv(t *testing.T) {
	t.Run("scrubbedGitEnv_strips_all_poisoned_keys_case_insensitively", func(t *testing.T) {
		input := []string{
			"PATH=/usr/bin",
			"GIT_DIR=/bogus/dir",
			"git_work_tree=/bogus/wt",
			"GIT_INDEX_FILE=/bogus/index",
			"Git_Common_Dir=/bogus/common",
			"GIT_OBJECT_DIRECTORY=/bogus/obj",
			"GIT_ALTERNATE_OBJECT_DIRECTORIES=/bogus/alt",
			"GIT_PREFIX=sub/",
			"GIT_CONFIG_PARAMETERS='diff.external=false'",
			"GIT_CONFIG_COUNT=2",
			"GIT_CONFIG_KEY_0=diff.external",
			"GIT_CONFIG_VALUE_0=false",
			"git_config_key_1=core.fsmonitor",
			"git_config_value_1=false",
			"GIT_EXTERNAL_DIFF=false",
			"git_pager=false",
			"KEEP_ME=ok",
		}
		got := scrubbedGitEnv(input, map[string]string{"GIT_INDEX_FILE": "/explicit/index"})
		seen := make(map[string]string, len(got))
		for _, kv := range got {
			k, v, ok := strings.Cut(kv, "=")
			if !ok {
				t.Fatalf("malformed env entry %q", kv)
			}
			seen[strings.ToUpper(k)] = v
		}
		if seen["PATH"] != "/usr/bin" || seen["KEEP_ME"] != "ok" {
			t.Fatalf("non-git env vars were not preserved: %v", seen)
		}
		if seen["GIT_INDEX_FILE"] != "/explicit/index" {
			t.Fatalf("explicit overlay GIT_INDEX_FILE = %q, want /explicit/index", seen["GIT_INDEX_FILE"])
		}
		forbidden := []string{
			"GIT_DIR",
			"GIT_WORK_TREE",
			"GIT_COMMON_DIR",
			"GIT_OBJECT_DIRECTORY",
			"GIT_ALTERNATE_OBJECT_DIRECTORIES",
			"GIT_PREFIX",
			"GIT_CONFIG_PARAMETERS",
			"GIT_CONFIG_COUNT",
			"GIT_CONFIG_KEY_0",
			"GIT_CONFIG_VALUE_0",
			"GIT_CONFIG_KEY_1",
			"GIT_CONFIG_VALUE_1",
			"GIT_EXTERNAL_DIFF",
			"GIT_PAGER",
		}
		for _, k := range forbidden {
			if v, ok := seen[k]; ok {
				t.Fatalf("expected %s to be scrubbed, found %q", k, v)
			}
		}
	})

	t.Run("defaultGit_ignores_poisoned_process_git_env", func(t *testing.T) {
		repo := t.TempDir()
		rc, out := defaultGit(repo, []string{"init", "-b", "main"})
		if rc != 0 {
			t.Fatalf("git init failed: %s", out)
		}
		if rc, out := defaultGit(repo, []string{"config", "user.name", "Test User"}); rc != 0 {
			t.Fatalf("git config user.name failed: %s", out)
		}
		if rc, out := defaultGit(repo, []string{"config", "user.email", "test@example.com"}); rc != 0 {
			t.Fatalf("git config user.email failed: %s", out)
		}
		if rc, out := defaultGit(repo, []string{"config", "commit.gpgsign", "false"}); rc != 0 {
			t.Fatalf("git config gpgsign failed: %s", out)
		}
		if err := os.WriteFile(filepath.Join(repo, "a.txt"), []byte("one\n"), 0o644); err != nil {
			t.Fatalf("write a.txt: %v", err)
		}
		if rc, out := defaultGit(repo, []string{"add", "a.txt"}); rc != 0 {
			t.Fatalf("git add failed: %s", out)
		}
		if rc, out := defaultGit(repo, []string{"commit", "-m", "init"}); rc != 0 {
			t.Fatalf("git commit failed: %s", out)
		}
		wantHead := ""
		if rc, out := defaultGit(repo, []string{"rev-parse", "HEAD"}); rc != 0 {
			t.Fatalf("git rev-parse HEAD failed: %s", out)
		} else {
			wantHead = strings.TrimSpace(out)
		}

		bogus := filepath.Join(t.TempDir(), "nonexistent-git")
		t.Setenv("GIT_DIR", bogus)
		t.Setenv("GIT_WORK_TREE", bogus)
		t.Setenv("GIT_INDEX_FILE", filepath.Join(bogus, "index"))
		t.Setenv("GIT_COMMON_DIR", bogus)
		t.Setenv("GIT_OBJECT_DIRECTORY", bogus)
		t.Setenv("GIT_ALTERNATE_OBJECT_DIRECTORIES", bogus)
		t.Setenv("GIT_PREFIX", "bogus/")
		t.Setenv("GIT_CONFIG_PARAMETERS", "'diff.external=nonexistent_ext_diff'")
		t.Setenv("GIT_CONFIG_COUNT", "1")
		t.Setenv("GIT_CONFIG_KEY_0", "diff.external")
		t.Setenv("GIT_CONFIG_VALUE_0", "nonexistent_ext_diff")
		t.Setenv("GIT_EXTERNAL_DIFF", "nonexistent_ext_diff")
		t.Setenv("GIT_PAGER", "nonexistent_pager")

		rc, gotHead := defaultGit(repo, []string{"rev-parse", "HEAD"})
		if rc != 0 {
			t.Fatalf("defaultGit rev-parse HEAD failed under poisoned env (rc=%d): %s", rc, gotHead)
		}
		if strings.TrimSpace(gotHead) != wantHead {
			t.Fatalf("defaultGit rev-parse HEAD = %q, want %q", strings.TrimSpace(gotHead), wantHead)
		}
		if err := os.WriteFile(filepath.Join(repo, "a.txt"), []byte("two\n"), 0o644); err != nil {
			t.Fatalf("modify a.txt: %v", err)
		}
		rc, diffOut := defaultGit(repo, neutralCaptureArgs("diff", "--no-ext-diff", "--no-textconv", "HEAD"))
		if rc != 0 || !strings.Contains(diffOut, "+two") {
			t.Fatalf("defaultGit diff failed under poisoned env (rc=%d): %s", rc, diffOut)
		}
	})
}
