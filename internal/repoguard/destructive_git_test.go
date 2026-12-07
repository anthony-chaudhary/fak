package repoguard

import "testing"

func TestDestructiveGitFlagged(t *testing.T) {
	for _, c := range []string{
		"git reset --hard",
		"git reset --hard HEAD~1",
		"git -C /repo reset --merge",
		"git clean -fd",
		"git clean -fdx internal/",
		"git stash",
		"git stash push -m wip",
		"git stash pop",
		"git stash drop",
		"git checkout -- internal/x.go",
		"git checkout origin/main -- cmd/fak/main.go",
		"git restore internal/x.go",
		"git restore --worktree internal/x.go",
		"git worktree add ../scratch main",
		"git branch -D stale",
		"git push --force origin main",
		"git push -f origin main",
		"git status && git reset --hard",
	} {
		if got := ClassifyDestructiveGit(c); len(got) != 1 || got[0].Reason != ReasonDestructiveGit {
			t.Errorf("ClassifyDestructiveGit(%q) = %+v, want one %s", c, got, ReasonDestructiveGit)
		}
	}
}

func TestDestructiveGitBenignPasses(t *testing.T) {
	for _, c := range []string{
		"git status",
		"git reset --soft HEAD~1",
		"git reset -- internal/x.go",
		"git clean -n",
		"git clean --dry-run -fd",
		"git clean -fdn",
		"git clean -nfd internal/",
		"git stash list",
		"git stash show -p",
		"git checkout -b feature/x",
		"git checkout main",
		"git restore --staged internal/x.go",
		"git worktree list",
		"git branch -d merged",
		"git push origin main",
		"git diff HEAD -- internal/x.go",
		`echo "git reset --hard"`,
		"ls -la",
	} {
		if got := ClassifyDestructiveGit(c); len(got) != 0 {
			t.Errorf("ClassifyDestructiveGit(%q) = %+v, want none", c, got)
		}
	}
}

func TestDestructiveGitDefaultsToWarn(t *testing.T) {
	if got := DefaultSeverity(ReasonDestructiveGit); got != SeverityWarn {
		t.Errorf("DefaultSeverity(%s) = %v, want SeverityWarn (fail-open advisory)", ReasonDestructiveGit, got)
	}
}
