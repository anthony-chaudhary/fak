package main

import (
	"os"
	"path/filepath"
	"strings"
)

const (
	worktreeWorkerPublicDependencyRootEnv = "FAK_LAND_PUBLIC_DEPENDENCY_ROOT"
	worktreeWorkerPublicModule            = "github.com/anthony-chaudhary/fak"
)

func worktreeWorkerPinnedGoWork(wtPath string, environ []string) (string, func()) {
	noop := func() {}
	pin, ok := goBuildVerifyEnvValue(environ, worktreeWorkerPublicDependencyRootEnv)
	if !ok {
		return "", noop
	}
	if work, set := goBuildVerifyEnvValue(environ, "GOWORK"); set && strings.TrimSpace(work) != "" {
		return "", noop
	}
	pin = filepath.Clean(strings.TrimSpace(pin))
	if !filepath.IsAbs(pin) || !worktreeWorkerIsPublicModuleRoot(pin) {
		return "", noop
	}
	raw, err := os.ReadFile(filepath.Join(wtPath, "go.work"))
	if err != nil {
		return "", noop
	}
	tmp, err := os.MkdirTemp("", "fak-worker-pinned-gowork-")
	if err != nil {
		return "", noop
	}
	cleanup := func() { _ = os.RemoveAll(tmp) }
	text, replaced := worktreeWorkerRewriteGoWorkUses(string(raw), wtPath, tmp, pin)
	if !replaced {
		cleanup()
		return "", noop
	}
	if sum, err := os.ReadFile(filepath.Join(wtPath, "go.work.sum")); err == nil {
		_ = os.WriteFile(filepath.Join(tmp, "go.work.sum"), sum, 0o644)
	}
	out := filepath.Join(tmp, "go.work")
	if err := os.WriteFile(out, []byte(text), 0o644); err != nil {
		cleanup()
		return "", noop
	}
	return out, cleanup
}

func worktreeWorkerRewriteGoWorkUses(body, wtPath, tmp, pin string) (string, bool) {
	lines := strings.Split(body, "\n")
	inBlock, replaced := false, false
	operand := func(raw string) string {
		dir := filepath.FromSlash(strings.Trim(raw, `"'`))
		if !filepath.IsAbs(dir) {
			dir = filepath.Join(wtPath, dir)
		}
		dir = filepath.Clean(dir)
		if !strings.EqualFold(dir, pin) && worktreeWorkerIsPublicModuleRoot(dir) {
			dir, replaced = pin, true
		}
		if rel, err := filepath.Rel(tmp, dir); err == nil {
			dir = rel
		}
		return filepath.ToSlash(dir)
	}
	for i, line := range lines {
		trimmed := strings.TrimSpace(strings.TrimRight(line, "\r"))
		if cut, _, found := strings.Cut(trimmed, "//"); found {
			trimmed = strings.TrimSpace(cut)
		}
		switch {
		case inBlock && trimmed == ")":
			inBlock = false
		case inBlock && trimmed != "":
			lines[i] = "\t" + operand(trimmed)
		case trimmed == "use (" || trimmed == "use(":
			inBlock = true
		case strings.HasPrefix(trimmed, "use ") && !strings.HasPrefix(trimmed, "use ("):
			lines[i] = "use " + operand(strings.TrimSpace(strings.TrimPrefix(trimmed, "use ")))
		}
	}
	return strings.Join(lines, "\n"), replaced
}

func worktreeWorkerIsPublicModuleRoot(dir string) bool {
	data, err := os.ReadFile(filepath.Join(dir, "go.mod"))
	if err != nil {
		return false
	}
	for _, line := range strings.Split(string(data), "\n") {
		if f := strings.Fields(strings.TrimRight(line, "\r")); len(f) == 2 && f[0] == "module" {
			return strings.Trim(f[1], `"`) == worktreeWorkerPublicModule
		}
	}
	return false
}
