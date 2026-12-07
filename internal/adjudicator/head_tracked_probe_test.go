package adjudicator

import (
	"context"
	"os/exec"
	"strings"
	"time"
)

// Tests exercise the untracked-test exemption against real git repositories, so the test
// binary installs the exec-backed HEAD probe that production code gets from cmd/fak.
func init() {
	SetHeadTrackedProbe(gitLsTreeHeadProbe)
}

func gitLsTreeHeadProbe(repoDir, rel string) (bool, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "git", "-C", repoDir, "ls-tree", "--name-only", "HEAD", "--", rel).Output()
	if err != nil {
		return false, err
	}
	return strings.TrimSpace(string(out)) != "", nil
}
