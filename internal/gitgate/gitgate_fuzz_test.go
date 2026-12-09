package gitgate

import "testing"

func FuzzGitGateClassify(f *testing.F) {
	seeds := []string{
		"",
		"git status",
		"git push --force origin main",
		"git push -f",
		"git push origin +HEAD:refs/heads/main",
		"git push origin :feature",
		"git push --mirror origin",
		"git push --prune origin refs/heads/*",
		"git reset --hard HEAD~1",
		"git clean -fd",
		"git checkout -b feat/x",
		"git switch -c feat/x",
		"git worktree add ../wt",
		"git stash",
		"git stash push -- file.go",
		"git add .",
		"git commit -a -m msg",
		"git commit --amend --no-edit",
		"git pull --rebase origin main",
		"git rebase --abort",
		"git -c core.hooksPath=/dev/null commit -m x",
		"git config commit.gpgsign false",
		"bash -c 'echo $(git push -f)'",
		"git for-each-ref | xargs git push origin",
		"cat > doc.md <<'DOC'\ngit push --force\nDOC",
	}
	for _, s := range seeds {
		f.Add(s)
	}
	shared := NewWithProfile(ProfileSharedTrunk)
	universal := NewWithProfile(ProfileUniversal)
	f.Fuzz(func(t *testing.T, cmd string) {
		if len(cmd) > 16*1024 {
			return
		}
		_, _ = shared.Classify(cmd)
		_, _ = universal.Classify(cmd)
	})
}
