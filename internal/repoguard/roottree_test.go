package repoguard

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type rootTreeLayout struct {
	root, lane, worker, other string
}

func makeRootTreeLayout(t *testing.T) rootTreeLayout {
	t.Helper()
	base := t.TempDir()
	l := rootTreeLayout{
		root:   filepath.Join(base, "fak"),
		lane:   filepath.Join(base, "fak", ".worktrees", "ticket-x"),
		worker: filepath.Join(base, "fak-worktrees", "ticket-y"),
		other:  filepath.Join(base, "other"),
	}
	for _, d := range []string{
		filepath.Join(l.root, ".git"),
		filepath.Join(l.root, "docs"),
		filepath.Join(l.root, "tools", ".bin"),
		filepath.Join(l.root, ".fak"),
		filepath.Join(l.root, "_scratch"),
		filepath.Join(l.root, ".tmp"),
		filepath.Join(l.lane, "cmd"),
		l.worker,
		filepath.Join(l.other, ".git"),
	} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	for _, f := range []string{filepath.Join(l.lane, ".git"), filepath.Join(l.worker, ".git")} {
		if err := os.WriteFile(f, []byte("gitdir: elsewhere\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return l
}

func countReason(vs []Violation, reason string) int {
	n := 0
	for _, v := range vs {
		if v.Reason == reason {
			n++
		}
	}
	return n
}

func writeRootTree(t *testing.T, path string, hints Hints) []Violation {
	t.Helper()
	return EvaluateWithHints("Write", map[string]any{"file_path": path}, hints.Cwd, nil, hints)
}

func TestRootTreeWriteDeniesTrackedRootEdit(t *testing.T) {
	l := makeRootTreeLayout(t)
	vs := writeRootTree(t, filepath.Join(l.root, "docs", "index.md"), Hints{Cwd: l.root})
	if got := countReason(vs, ReasonRootTreeWrite); got != 1 {
		t.Fatalf("edit of a tracked root file: want 1 %s, got %d (%v)", ReasonRootTreeWrite, got, vs)
	}
}

func TestRootTreeWriteDeniesNewRootFile(t *testing.T) {
	l := makeRootTreeLayout(t)
	vs := writeRootTree(t, filepath.Join(l.root, "new-file.txt"), Hints{Cwd: l.root})
	if got := countReason(vs, ReasonRootTreeWrite); got != 1 {
		t.Fatalf("new file in the root: want 1 %s, got %d (%v)", ReasonRootTreeWrite, got, vs)
	}
}

func TestRootTreeWriteAllowsGitIgnoredPath(t *testing.T) {
	l := makeRootTreeLayout(t)
	ignored := func(abs string) bool { return strings.HasSuffix(abs, "/tools/.bin/repoguard.exe") }
	vs := writeRootTree(t, filepath.Join(l.root, "tools", ".bin", "repoguard.exe"), Hints{Cwd: l.root, RootTreeIgnored: ignored})
	if got := countReason(vs, ReasonRootTreeWrite); got != 0 {
		t.Fatalf("git-ignored root path must pass: got %d %s", got, ReasonRootTreeWrite)
	}
}

func TestRootTreeWriteStillDeniesWhenIgnoreStatusUnknown(t *testing.T) {
	l := makeRootTreeLayout(t)
	vs := writeRootTree(t, filepath.Join(l.root, "tools", ".bin", "repoguard.exe"), Hints{Cwd: l.root})
	if got := countReason(vs, ReasonRootTreeWrite); got != 1 {
		t.Fatalf("unknown ignore status must refuse, got %d", got)
	}
}

func TestRootTreeWriteAllowsLanePath(t *testing.T) {
	l := makeRootTreeLayout(t)
	vs := writeRootTree(t, filepath.Join(l.lane, "cmd", "main.go"), Hints{Cwd: l.lane})
	if got := countReason(vs, ReasonRootTreeWrite); got != 0 {
		t.Fatalf("lane path must pass untouched: got %d", got)
	}
}

func TestRootTreeWriteAllowsWorkerWorktreePath(t *testing.T) {
	l := makeRootTreeLayout(t)
	vs := writeRootTree(t, filepath.Join(l.worker, "pkg", "x.go"), Hints{Cwd: l.worker})
	if got := countReason(vs, ReasonRootTreeWrite); got != 0 {
		t.Fatalf("worker worktree path must pass untouched: got %d", got)
	}
}

func TestRootTreeWriteIgnoresNonManagedRepo(t *testing.T) {
	l := makeRootTreeLayout(t)
	vs := writeRootTree(t, filepath.Join(l.other, "notes.txt"), Hints{Cwd: l.other})
	if got := countReason(vs, ReasonRootTreeWrite); got != 0 {
		t.Fatalf("non-managed repo must be untouched: got %d", got)
	}
}

func TestRootTreeWriteExemptStateDirsPass(t *testing.T) {
	l := makeRootTreeLayout(t)
	for _, rel := range []string{
		filepath.Join(".git", "config"),
		filepath.Join(".worktrees", "ticket-z", "a.go"),
		filepath.Join("_scratch", "probe.txt"),
		filepath.Join(".tmp", "x"),
		filepath.Join(".fak", "agent", "agent-report.json"),
		filepath.Join("_wip-preservation", "p.patch"),
	} {
		vs := writeRootTree(t, filepath.Join(l.root, rel), Hints{Cwd: l.root})
		if got := countReason(vs, ReasonRootTreeWrite); got != 0 {
			t.Errorf("exempt path %s must pass: got %d", rel, got)
		}
	}
}

func TestRootTreeWriteRelativePathNeedsKnownCwd(t *testing.T) {
	l := makeRootTreeLayout(t)
	if got := countReason(writeRootTree(t, "docs/a.md", Hints{Cwd: l.root}), ReasonRootTreeWrite); got != 1 {
		t.Fatalf("relative write from the root cwd must be refused, got %d", got)
	}
	if got := countReason(writeRootTree(t, "docs/a.md", Hints{}), ReasonRootTreeWrite); got != 0 {
		t.Fatalf("relative write with unknown cwd must be skipped, got %d", got)
	}
}

func bashRootTree(command string, hints Hints) []Violation {
	return ClassifyRootTreeCommand(command, hints)
}

func TestRootTreeBashRedirectIntoRootFlagged(t *testing.T) {
	l := makeRootTreeLayout(t)
	cases := []struct {
		cmd, op string
	}{
		{"echo hi > docs/new.md", "redirect"},
		{"echo hi >> docs/new.md", "redirect"},
		{"tee -a docs/log.md", "tee"},
		{"cp src.txt notes.md", "cp"},
		{"mv src.txt notes.md", "mv"},
	}
	for _, c := range cases {
		vs := bashRootTree(c.cmd, Hints{Cwd: l.root})
		if len(vs) != 1 || vs[0].Reason != ReasonRootTreeWrite || vs[0].Op != c.op {
			t.Errorf("%q: want one %s violation with op %q, got %v", c.cmd, ReasonRootTreeWrite, c.op, vs)
		}
	}
}

func TestRootTreeBashRedirectAbsoluteIntoRootFlagged(t *testing.T) {
	l := makeRootTreeLayout(t)
	abs := filepath.Join(l.root, "docs", "abs.md")
	vs := bashRootTree("echo hi > "+abs, Hints{Cwd: l.lane})
	if countReason(vs, ReasonRootTreeWrite) != 1 {
		t.Fatalf("absolute redirect into the root must be flagged from any cwd, got %v", vs)
	}
}

func TestRootTreeBashAmbiguousUntouched(t *testing.T) {
	l := makeRootTreeLayout(t)
	cases := []struct {
		name, cmd string
		hints     Hints
	}{
		{"shell variable target", "echo hi > $OUT/x.md", Hints{Cwd: l.root}},
		{"glob target", "echo hi > docs/*.md", Hints{Cwd: l.root}},
		{"quoted variable copy", `cp a.txt "$DEST"`, Hints{Cwd: l.root}},
		{"tilde target", "echo hi > ~/x.md", Hints{Cwd: l.root}},
		{"relative with unknown cwd", "echo hi > docs/x.md", Hints{}},
		{"cd before relative redirect", "cd " + l.lane + " && echo hi > x.md", Hints{Cwd: l.root}},
		{"relative from a lane cwd", "echo hi > x.md", Hints{Cwd: l.lane}},
		{"null device", "echo hi > /dev/null", Hints{Cwd: l.root}},
		{"windows NUL", "echo hi > NUL", Hints{Cwd: l.root}},
		{"fd duplication", "cmd 2>&1", Hints{Cwd: l.root}},
		{"gt inside double quotes", `echo "a > b"`, Hints{Cwd: l.root}},
		{"gt inside single-quoted jq filter", `jq '.n > 3' data.json`, Hints{Cwd: l.root}},
		{"pushd before relative redirect", "pushd .worktrees/ticket-x; go vet > vet.txt", Hints{Cwd: l.root}},
		{"subshell cd before relative redirect", "(cd " + l.lane + " && go vet > out.log)", Hints{Cwd: l.root}},
		{"group cd before relative redirect", "{cd " + l.lane + "; go vet > out.log; }", Hints{Cwd: l.root}},
	}
	for _, c := range cases {
		if vs := bashRootTree(c.cmd, c.hints); countReason(vs, ReasonRootTreeWrite) != 0 {
			t.Errorf("%s: %q must stay untouched, got %v", c.name, c.cmd, vs)
		}
	}
}

func TestRootTreeEscapeEnvAllows(t *testing.T) {
	l := makeRootTreeLayout(t)
	hints := Hints{Cwd: l.root, RootTreeAllowed: true}
	if got := countReason(writeRootTree(t, filepath.Join(l.root, "new.txt"), hints), ReasonRootTreeWrite); got != 0 {
		t.Errorf("RootTreeAllowed must let a Write through, got %d", got)
	}
	if got := countReason(bashRootTree("echo hi > docs/x.md", hints), ReasonRootTreeWrite); got != 0 {
		t.Errorf("RootTreeAllowed must let a Bash redirect through, got %d", got)
	}
}

func TestRootTreeSeverityIsDenyAndWarnModeIsAdvisory(t *testing.T) {
	if got := ResolveSeverity(ReasonRootTreeWrite, nil, ""); got != SeverityDeny {
		t.Errorf("default enforce posture: want deny, got %v", got)
	}
	if got := ResolveSeverity(ReasonRootTreeWrite, nil, "warn"); got != SeverityWarn {
		t.Errorf("FAK_REPO_GUARD=warn must cap to advisory, got %v", got)
	}
	if got := ResolveSeverity(ReasonRootTreeWrite, nil, "off"); got != SeverityOff {
		t.Errorf("FAK_REPO_GUARD=off must skip, got %v", got)
	}
	overrides := ParseSeverityOverrides("ROOT_TREE_WRITE=record")
	if got := ResolveSeverity(ReasonRootTreeWrite, overrides, ""); got != SeverityRecord {
		t.Errorf("per-reason dial must apply, got %v", got)
	}
}

func TestRootTreeRenderNamesToken(t *testing.T) {
	l := makeRootTreeLayout(t)
	vs := writeRootTree(t, filepath.Join(l.root, "new.txt"), Hints{Cwd: l.root})
	msg := RenderReason(vs)
	for _, want := range []string{"ROOT_TREE_WRITE", "fak worktree worker prepare", "--repo-root", RootTreeAllowEnv} {
		if !strings.Contains(msg, want) {
			t.Errorf("denial text must name %q; got: %s", want, msg)
		}
	}
}
