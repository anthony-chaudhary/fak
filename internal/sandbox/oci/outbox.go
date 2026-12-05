package oci

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"github.com/anthony-chaudhary/fak/pkg/sysproc"
)

type OutboxManifest struct {
	Base  string   `json:"base"`
	Head  string   `json:"head"`
	Paths []string `json:"paths"`
}

type GitRunner func(ctx context.Context, dir string, args ...string) ([]byte, error)

func defaultGitRunner(ctx context.Context, dir string, args ...string) ([]byte, error) {
	cmd := exec.CommandContext(ctx, "git", args...)
	sysproc.ConfigureBackground(cmd)
	cmd.Dir = dir
	return cmd.CombinedOutput()
}

func EmitOutbox(ctx context.Context, workspaceDir, outboxDir, baseRef string, gitRun GitRunner) (OutboxManifest, error) {
	if strings.TrimSpace(outboxDir) == "" {
		return OutboxManifest{}, nil
	}
	if gitRun == nil {
		gitRun = defaultGitRunner
	}
	if err := os.MkdirAll(outboxDir, 0o755); err != nil {
		return OutboxManifest{}, fmt.Errorf("create outbox dir: %w", err)
	}

	headOut, err := gitRun(ctx, workspaceDir, "rev-parse", "HEAD")
	if err != nil {
		return OutboxManifest{}, fmt.Errorf("resolve HEAD: %w (%s)", err, strings.TrimSpace(string(headOut)))
	}
	head := strings.TrimSpace(string(headOut))

	var base string
	if trimmed := strings.TrimSpace(baseRef); trimmed != "" {
		baseOut, err := gitRun(ctx, workspaceDir, "rev-parse", trimmed)
		if err != nil {
			return OutboxManifest{}, fmt.Errorf("resolve base ref %q: %w (%s)", trimmed, err, strings.TrimSpace(string(baseOut)))
		}
		base = strings.TrimSpace(string(baseOut))
	} else {
		if baseOut, err := gitRun(ctx, workspaceDir, "rev-parse", "HEAD~1"); err == nil {
			base = strings.TrimSpace(string(baseOut))
		} else {
			base = head
		}
	}

	revRange := base + ".." + head
	diffOut, err := gitRun(ctx, workspaceDir, "diff", "--name-only", revRange)
	if err != nil {
		return OutboxManifest{}, fmt.Errorf("diff %s: %w (%s)", revRange, err, strings.TrimSpace(string(diffOut)))
	}

	paths := []string{}
	for _, line := range strings.Split(string(diffOut), "\n") {
		p := strings.TrimSpace(strings.TrimSuffix(line, "\r"))
		if p != "" {
			paths = append(paths, p)
		}
	}

	bundlePath := filepath.Join(outboxDir, "workspace.bundle")
	if out, err := gitRun(ctx, workspaceDir, "bundle", "create", bundlePath, revRange); err != nil {
		return OutboxManifest{}, fmt.Errorf("git bundle create %s: %w (%s)", revRange, err, strings.TrimSpace(string(out)))
	}

	manifest := OutboxManifest{
		Base:  base,
		Head:  head,
		Paths: paths,
	}
	raw, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		return OutboxManifest{}, fmt.Errorf("marshal outbox manifest: %w", err)
	}
	if err := os.WriteFile(filepath.Join(outboxDir, "outbox.json"), raw, 0o644); err != nil {
		return OutboxManifest{}, fmt.Errorf("write outbox.json: %w", err)
	}
	return manifest, nil
}
