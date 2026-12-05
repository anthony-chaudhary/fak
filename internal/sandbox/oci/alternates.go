package oci

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/sandbox"
)

func ResolveAlternatesMounts(workspaceDir string) ([]Mount, error) {
	if strings.TrimSpace(workspaceDir) == "" {
		return nil, nil
	}
	gitDir := filepath.Join(workspaceDir, ".git")
	fi, err := os.Stat(gitDir)
	if err != nil || !fi.IsDir() {
		return nil, nil
	}

	altFile := filepath.Join(gitDir, "objects", "info", "alternates")
	raw, err := os.ReadFile(altFile)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, sandbox.WrapSandboxError(sandbox.ErrSandboxUnavailable, "read git alternates", err)
	}

	seen := make(map[string]struct{})
	var mounts []Mount
	for _, rawLine := range strings.Split(string(raw), "\n") {
		line := strings.TrimSpace(strings.TrimSuffix(rawLine, "\r"))
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		if len(line) >= 2 && line[0] == '"' && line[len(line)-1] == '"' {
			line = line[1 : len(line)-1]
		}
		if !filepath.IsAbs(line) {
			return nil, sandbox.NewSandboxError(
				sandbox.ErrSandboxUnavailable,
				fmt.Sprintf("git alternate object dir %q must be an absolute path", line),
			)
		}
		clean := filepath.Clean(line)
		altInfo, statErr := os.Stat(clean)
		if statErr != nil || !altInfo.IsDir() {
			return nil, sandbox.NewSandboxError(
				sandbox.ErrSandboxUnavailable,
				fmt.Sprintf("git alternate object dir %q is missing or not a directory", clean),
			)
		}
		if _, dup := seen[clean]; dup {
			continue
		}
		seen[clean] = struct{}{}
		mounts = append(mounts, Mount{
			Destination: clean,
			Type:        "bind",
			Source:      clean,
			Options:     []string{"rbind", "ro"},
		})
	}
	return mounts, nil
}
