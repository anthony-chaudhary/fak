package worktreewitness

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/worktreeprune"
)

// fakeGit records git invocations and provides scripted responses for tests.
type fakeGit struct {
	sha         string
	top         string
	statusOut   string
	removeFails bool
	onAdd       func(wt string)
	calls       []string
}

func (g *fakeGit) run(dir, name string, args ...string) (string, int, error) {
	g.calls = append(g.calls, strings.Join(args, " "))
	sub := args[2:]
	switch {
	case len(sub) >= 2 && sub[0] == "rev-parse" && sub[1] == "--show-toplevel":
		return g.top + "\n", 0, nil
	case len(sub) >= 1 && sub[0] == "rev-parse":
		return g.sha + "\n", 0, nil
	case len(sub) >= 2 && sub[0] == "worktree" && sub[1] == "add":
		if g.onAdd != nil {
			g.onAdd(sub[3])
		}
		return "", 0, nil
	case len(sub) >= 2 && sub[0] == "worktree" && sub[1] == "remove":
		if g.removeFails {
			return "locked", 1, nil
		}
		return "", 0, nil
	case len(sub) >= 2 && sub[0] == "worktree" && sub[1] == "prune":
		return "", 0, nil
	case len(sub) >= 1 && sub[0] == "status":
		return g.statusOut, 0, nil
	case len(sub) >= 1 && sub[0] == "diff":
		return "the-diff", 0, nil
	case len(sub) >= 1 && sub[0] == "fetch":
		return "", 0, nil
	}
	return "", 0, nil
}

// fakeCmd records command execution arguments and provides scripted outputs.
type fakeCmd struct {
	code     int
	out      string
	startErr error
	ranInDir string
}

func (c *fakeCmd) run(dir, name string, args ...string) (string, int, error) {
	c.ranInDir = dir
	if c.startErr != nil {
		return "", 0, c.startErr
	}
	return c.out, c.code, nil
}

// repoAbs resolves the absolute path of the mock repo across platforms.
func repoAbs(t *testing.T) string {
	t.Helper()
	abs, err := filepath.Abs("/repo")
	if err != nil {
		t.Fatalf("abs: %v", err)
	}
	return abs
}

func baseCfg() Config {
	return Config{Repo: "/repo", Command: []string{"go", "test", "./cmd/fak"}}
}

func TestClassifyGreen(t *testing.T) {
	cases := []struct {
		code  int
		ranOK bool
		want  bool
	}{
		{0, true, true},
		{1, true, false},
		{0, false, false},
		{2, true, false},
	}
	for _, tc := range cases {
		if got := classifyGreen(tc.code, tc.ranOK); got != tc.want {
			t.Errorf("classifyGreen(%d,%v)=%v want %v", tc.code, tc.ranOK, got, tc.want)
		}
	}
}

func TestRun_GreenCleanTree(t *testing.T) {
	git := &fakeGit{sha: "abcdef0123456789", top: repoAbs(t)}
	cmd := &fakeCmd{code: 0, out: "ok"}
	res, err := Run(baseCfg(), git.run, cmd.run)
	if err != nil {
		t.Fatalf("Run err: %v", err)
	}
	if !res.Green {
		t.Errorf("want green")
	}
	if res.ExitCode != 0 {
		t.Errorf("ExitCode=%d want 0", res.ExitCode)
	}
	if res.SHA != "abcdef0123456789" || res.ShortSHA != "abcdef012345" {
		t.Errorf("SHA=%q ShortSHA=%q", res.SHA, res.ShortSHA)
	}
	if res.Ref != DefaultRef {
		t.Errorf("Ref=%q want %q", res.Ref, DefaultRef)
	}
	if res.Archived != "" {
		t.Errorf("clean tree archived %q", res.Archived)
	}
	if !containsCall(git.calls, "worktree remove --force") {
		t.Errorf("worktree not reaped; calls=%v", git.calls)
	}
}

func TestRun_RedCommandStillReaps(t *testing.T) {
	git := &fakeGit{sha: "deadbeefcafe0000", top: repoAbs(t)}
	cmd := &fakeCmd{code: 1, out: "FAIL"}
	res, err := Run(baseCfg(), git.run, cmd.run)
	if err != nil {
		t.Fatalf("a red command is not a Run error: %v", err)
	}
	if res.Green {
		t.Errorf("want red")
	}
	if res.ExitCode != 1 {
		t.Errorf("ExitCode=%d want 1", res.ExitCode)
	}
	if !containsCall(git.calls, "worktree remove --force") {
		t.Errorf("red command must still reap; calls=%v", git.calls)
	}
}

func TestRun_DirtyWorktreeArchivesBeforeReap(t *testing.T) {
	archiveDir := t.TempDir()
	git := &fakeGit{sha: "0011223344556677", top: repoAbs(t), statusOut: " M some/file.go\n?? scratch.tmp\n"}
	cmd := &fakeCmd{code: 0, out: "ok"}
	cfg := baseCfg()
	cfg.ArchiveDir = archiveDir
	res, err := Run(cfg, git.run, cmd.run)
	if err != nil {
		t.Fatalf("Run err: %v", err)
	}
	if res.Archived == "" {
		t.Fatalf("dirty tree should have archived")
	}
	patch, rerr := os.ReadFile(filepath.Join(res.Archived, "diff.patch"))
	if rerr != nil {
		t.Fatalf("read archived patch: %v", rerr)
	}
	if string(patch) != "the-diff" {
		t.Errorf("archived patch=%q want the-diff", patch)
	}
	ai, ri := callIndex(git.calls, "diff HEAD"), callIndex(git.calls, "worktree remove --force")
	if ai < 0 || ri < 0 || ai > ri {
		t.Errorf("archive(diff) must precede reap(remove); calls=%v", git.calls)
	}
}

// TestRun_RemoveFailureRemovesOnlyOwnRegistration pins the 2026-10-22 lane-loss
// fix: a failed `worktree remove` drops only this run's admin entry and never
// issues a repository-wide prune, so a foreign-OS lane registration survives.
func TestRun_RemoveFailureRemovesOnlyOwnRegistration(t *testing.T) {
	top := t.TempDir()
	common := filepath.Join(top, ".git")
	foreignGitdir := "C:/work/fak/.worktrees/ticket-peer/.git"
	if runtime.GOOS == "windows" {
		foreignGitdir = "/mnt/c/work/fak/.worktrees/ticket-peer/.git"
	}
	peerAdmin := filepath.Join(common, "worktrees", "ticket-peer")
	writeFile(t, filepath.Join(peerAdmin, "gitdir"), foreignGitdir+"\n")
	ownAdmin := filepath.Join(common, "worktrees", "wt")
	git := &fakeGit{sha: "aaaabbbbccccdddd", top: top, removeFails: true, onAdd: func(wt string) {
		writeFile(t, filepath.Join(ownAdmin, "gitdir"), filepath.ToSlash(filepath.Join(wt, ".git"))+"\n")
		writeFile(t, filepath.Join(wt, ".git"), "gitdir: "+filepath.ToSlash(ownAdmin)+"\n")
	}}
	cfg := baseCfg()
	cfg.Repo = top
	res, err := Run(cfg, git.run, (&fakeCmd{code: 0, out: "ok"}).run)
	if err != nil {
		t.Fatalf("Run err: %v", err)
	}
	if containsCall(git.calls, "worktree prune") {
		t.Fatalf("remove failure must never broad-prune; calls=%v", git.calls)
	}
	if res.ReapOutcome != string(worktreeprune.OutcomeRemoved) {
		t.Fatalf("ReapOutcome=%q want %q (note %q)", res.ReapOutcome, worktreeprune.OutcomeRemoved, res.ReapNote)
	}
	if _, err := os.Stat(ownAdmin); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("own registration must be removed, stat err=%v", err)
	}
	if got, err := os.ReadFile(filepath.Join(peerAdmin, "gitdir")); err != nil || string(got) != foreignGitdir+"\n" {
		t.Fatalf("foreign peer registration must survive untouched: %q err=%v", got, err)
	}
}

func TestRun_RemoveFailureWithoutRegistryKeepsAndReports(t *testing.T) {
	top := t.TempDir()
	git := &fakeGit{sha: "aaaabbbbccccdddd", top: top, removeFails: true}
	cfg := baseCfg()
	cfg.Repo = top
	res, err := Run(cfg, git.run, (&fakeCmd{code: 0, out: "ok"}).run)
	if err != nil {
		t.Fatalf("Run err: %v", err)
	}
	if containsCall(git.calls, "worktree prune") {
		t.Fatalf("remove failure must never broad-prune; calls=%v", git.calls)
	}
	if res.ReapOutcome != string(worktreeprune.OutcomeKept) || res.ReapNote == "" {
		t.Fatalf("ReapOutcome=%q note=%q, want %q with a note", res.ReapOutcome, res.ReapNote, worktreeprune.OutcomeKept)
	}
}

func TestRun_CleanRemoveLeavesNoReapOutcome(t *testing.T) {
	git := &fakeGit{sha: "aaaabbbbccccdddd", top: repoAbs(t)}
	res, err := Run(baseCfg(), git.run, (&fakeCmd{code: 0, out: "ok"}).run)
	if err != nil {
		t.Fatalf("Run err: %v", err)
	}
	if res.ReapOutcome != "" {
		t.Fatalf("ReapOutcome=%q want empty when remove succeeds", res.ReapOutcome)
	}
}

func writeFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestRun_NoCommandIsError(t *testing.T) {
	git := &fakeGit{sha: "x", top: repoAbs(t)}
	cmd := &fakeCmd{}
	cfg := baseCfg()
	cfg.Command = nil
	if _, err := Run(cfg, git.run, cmd.run); err == nil {
		t.Errorf("empty command must error")
	}
}

func TestRun_CommandStartFailureIsError(t *testing.T) {
	git := &fakeGit{sha: "1122334455667788", top: repoAbs(t)}
	cmd := &fakeCmd{startErr: fmt.Errorf("exec: \"nope\": not found")}
	res, err := Run(baseCfg(), git.run, cmd.run)
	if err == nil {
		t.Errorf("a command that cannot start must be a Run error, not a silent red")
	}
	if res.Green {
		t.Errorf("a non-started command is not green")
	}
	if !containsCall(git.calls, "worktree remove --force") {
		t.Errorf("start failure must still reap; calls=%v", git.calls)
	}
}

func TestRun_RunsCommandInModuleDir(t *testing.T) {
	git := &fakeGit{sha: "1234123412341234", top: repoAbs(t)}
	cmd := &fakeCmd{code: 0}
	if _, err := Run(baseCfg(), git.run, cmd.run); err != nil {
		t.Fatalf("Run err: %v", err)
	}
	if !strings.Contains(cmd.ranInDir, "fak-witness-") {
		t.Errorf("command ran in %q, want a fak-witness- worktree", cmd.ranInDir)
	}
	if strings.Contains(cmd.ranInDir, "repo") && !strings.Contains(cmd.ranInDir, "fak-witness-") {
		t.Errorf("command must not run in the caller's repo: %q", cmd.ranInDir)
	}
}

func TestSplitRef(t *testing.T) {
	cases := map[string][2]string{
		"origin/main":     {"origin", "main"},
		"upstream/master": {"upstream", "master"},
		"main":            {"origin", "main"},
	}
	for ref, want := range cases {
		r, s := splitRef(ref)
		if r != want[0] || s != want[1] {
			t.Errorf("splitRef(%q)=(%q,%q) want (%q,%q)", ref, r, s, want[0], want[1])
		}
	}
}

func TestShortSHA(t *testing.T) {
	if ShortSHA("abcdef0123456789") != "abcdef012345" {
		t.Errorf("long SHA not truncated to 12")
	}
	if ShortSHA("short") != "short" {
		t.Errorf("short SHA changed")
	}
}

func TestRun_SparseIncludeAndCone(t *testing.T) {
	t.Run("uses sparse-checkout when .worktreeinclude exists", func(t *testing.T) {
		top := t.TempDir()
		writeFile(t, filepath.Join(top, ".worktreeinclude"), "*.go\n/go.mod\n")
		git := &fakeGit{sha: "abcdef0123456789", top: top}
		cmd := &fakeCmd{code: 0, out: "ok"}
		cfg := baseCfg()
		cfg.Repo = top
		res, err := Run(cfg, git.run, cmd.run)
		if err != nil || !res.Green {
			t.Fatalf("Run err=%v res=%+v", err, res)
		}
		if !containsCall(git.calls, "--no-checkout") || !containsCall(git.calls, "sparse-checkout init --no-cone") {
			t.Fatalf("expected sparse checkout calls, got %v", git.calls)
		}
	})

	t.Run("NoSparse bypasses .worktreeinclude", func(t *testing.T) {
		top := t.TempDir()
		writeFile(t, filepath.Join(top, ".worktreeinclude"), "*.go\n")
		git := &fakeGit{sha: "abcdef0123456789", top: top}
		cmd := &fakeCmd{code: 0, out: "ok"}
		cfg := baseCfg()
		cfg.Repo = top
		cfg.NoSparse = true
		res, err := Run(cfg, git.run, cmd.run)
		if err != nil || !res.Green {
			t.Fatalf("Run err=%v res=%+v", err, res)
		}
		if containsCall(git.calls, "sparse-checkout") {
			t.Fatalf("expected no sparse-checkout calls when NoSparse=true, got %v", git.calls)
		}
	})

	t.Run("SparseCone enables cone and sparse-index", func(t *testing.T) {
		top := t.TempDir()
		git := &fakeGit{sha: "abcdef0123456789", top: top}
		cmd := &fakeCmd{code: 0, out: "ok"}
		cfg := baseCfg()
		cfg.Repo = top
		cfg.SparseCone = []string{"cmd/fak"}
		res, err := Run(cfg, git.run, cmd.run)
		if err != nil || !res.Green {
			t.Fatalf("Run err=%v res=%+v", err, res)
		}
		if !containsCall(git.calls, "sparse-checkout init --cone --sparse-index") || !containsCall(git.calls, "sparse-checkout set --cone cmd/fak") {
			t.Fatalf("expected cone sparse-index calls, got %v", git.calls)
		}
	})
}

func containsCall(calls []string, want string) bool { return callIndex(calls, want) >= 0 }

func callIndex(calls []string, want string) int {
	for i, c := range calls {
		if strings.Contains(c, want) {
			return i
		}
	}
	return -1
}
