package main

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

const gitIgnoreProbeTimeout = 3 * time.Second

func rootTreeAllowedFromEnv() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("FAK_REPO_GUARD_ALLOW_ROOT_TREE"))) {
	case "1", "true":
		return true
	}
	return false
}

func gitIgnoredPath(abs string) bool {
	return gitIgnoredPathWithin(abs, gitIgnoreProbeTimeout)
}

// Probe from the nearest existing ancestor; a timed-out probe fails open so the hook meets its deadline.
func gitIgnoredPathWithin(abs string, budget time.Duration) bool {
	target := filepath.Clean(filepath.FromSlash(abs))
	dir := filepath.Dir(target)
	for {
		if st, err := os.Stat(dir); err == nil && st.IsDir() {
			break
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return false
		}
		dir = parent
	}
	rel, err := filepath.Rel(dir, target)
	if err != nil || rel == "." || strings.HasPrefix(rel, "..") {
		return false
	}
	ctx, cancel := context.WithTimeout(context.Background(), budget)
	defer cancel()
	cmd := exec.CommandContext(ctx, "git", "-C", dir, "check-ignore", "-q", "--", filepath.ToSlash(rel))
	runErr := cmd.Run()
	if errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return true
	}
	return runErr == nil
}
