package main

import (
	"context"
	"os/exec"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/adjudicator"
	"github.com/anthony-chaudhary/fak/internal/windowgate"
)

// The adjudicator never launches git (its decision path is os/exec-free). The HEAD-tree
// lookup for its untracked-test exemption is injected here, at the composition root.
func init() {
	adjudicator.SetHeadTrackedProbe(gitHeadTracksPath)
}

func gitHeadTracksPath(repoDir, rel string) (bool, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, "git", "-C", repoDir, "ls-tree", "--name-only", "HEAD", "--", rel)
	windowgate.ConfigureBackgroundCommand(cmd)
	out, err := cmd.Output()
	if err != nil {
		return false, err
	}
	return strings.TrimSpace(string(out)) != "", nil
}
