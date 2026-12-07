package workerworktree

import (
	"os"
	"path/filepath"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/wipfence"
)

// stripWorktreeWIPFences removes ephemeral //go:build wip_<slug> build constraints from
// files in wtPath prior to capturing the landing diff.
func stripWorktreeWIPFences(wtPath string, paths []string) {
	if len(paths) > 0 {
		for _, p := range paths {
			target := filepath.Join(wtPath, filepath.FromSlash(p))
			if fi, err := os.Stat(target); err == nil {
				if fi.IsDir() {
					_ = filepath.Walk(target, func(sub string, info os.FileInfo, werr error) error {
						if werr == nil && !info.IsDir() && strings.HasSuffix(sub, ".go") {
							_ = wipfence.Strip(sub)
						}
						return nil
					})
				} else if strings.HasSuffix(target, ".go") {
					_ = wipfence.Strip(target)
				}
			}
		}
		return
	}
	_ = filepath.Walk(wtPath, func(sub string, info os.FileInfo, werr error) error {
		if werr != nil {
			return nil
		}
		if info.IsDir() && (info.Name() == ".git" || info.Name() == "vendor") {
			return filepath.SkipDir
		}
		if !info.IsDir() && strings.HasSuffix(sub, ".go") {
			_ = wipfence.Strip(sub)
		}
		return nil
	})
}

// prospectiveVerdictStillApplies reports whether a GREEN prospective verdict taken
// against verifiedBase still describes a candidate re-seeded onto newBase. It is true
// only when a closure is declared AND the trunk delta between the two bases is readable
// AND touches no path inside that closure; every other case re-verifies.
func prospectiveVerdictStillApplies(git GitRunner, root, verifiedBase, newBase string, closure []string) bool {
	verifiedBase, newBase = strings.TrimSpace(verifiedBase), strings.TrimSpace(newBase)
	if len(closure) == 0 || verifiedBase == "" || newBase == "" {
		return false
	}
	if verifiedBase == newBase {
		return true
	}
	rc, out := run(git, root, []string{"diff-tree", "-r", "--name-only", "--no-commit-id", verifiedBase, newBase})
	if rc != 0 {
		return false
	}
	for _, line := range strings.Split(out, "\n") {
		changed := normalizeFenceGlob(line)
		if changed == "" {
			continue
		}
		for _, glob := range closure {
			if matchFenceGlob(normalizeFenceGlob(glob), changed) {
				return false
			}
		}
	}
	return true
}

func PathsTouchGoBuild(paths []string) bool {
	if len(paths) == 0 {
		return true
	}
	for _, p := range paths {
		if pathTouchesGoBuild(p) {
			return true
		}
	}
	return false
}

func pathTouchesGoBuild(p string) bool {
	raw := strings.TrimSpace(p)
	if raw == "" || strings.HasSuffix(raw, "/") || strings.HasSuffix(raw, "\\") {
		return true
	}
	norm := filepath.ToSlash(filepath.Clean(raw))
	norm = strings.TrimPrefix(norm, "./")
	if norm == "" || norm == "." || norm == ".." || strings.HasPrefix(norm, "../") {
		return true
	}
	lower := strings.ToLower(norm)
	parts := strings.Split(lower, "/")
	for _, seg := range parts[:len(parts)-1] {
		switch seg {
		case "testdata", "embed", "assets", "templates", "static", "fixtures":
			return true
		}
	}
	base := parts[len(parts)-1]
	switch base {
	case "go.mod", "go.sum", "go.work", "go.work.sum", "makefile", "gnumakefile", "cmakelists.txt":
		return true
	}
	ext := filepath.Ext(base)
	switch ext {
	case ".go", ".c", ".h", ".cc", ".cpp", ".cxx", ".hh", ".hpp", ".cu", ".cuh", ".m", ".mm", ".metal", ".s", ".syso", ".swig", ".swigcxx", ".asm":
		return true
	case ".md", ".markdown", ".rst", ".adoc":
		return false
	}
	if len(parts) == 1 {
		switch base {
		case "license", "notice", "authors", "codeowners", ".gitignore", ".gitattributes":
			return false
		}
		if ext == ".txt" {
			return false
		}
	}
	switch parts[0] {
	case "docs", ".github", ".claude", ".agents":
		switch ext {
		case ".txt", ".json", ".yaml", ".yml", ".toml", ".png", ".jpg", ".jpeg", ".svg", ".gif", ".pdf":
			return false
		}
	}
	return true
}

func postMergeVerdictStillApplies(git GitRunner, root, verifiedBase, newBase string, closure []string) bool {
	verifiedBase, newBase = strings.TrimSpace(verifiedBase), strings.TrimSpace(newBase)
	if verifiedBase == "" || newBase == "" {
		return false
	}
	if verifiedBase == newBase {
		return true
	}
	rc, out := run(git, root, []string{"diff-tree", "-r", "--name-only", "--no-commit-id", verifiedBase, newBase})
	if rc != 0 {
		return false
	}
	var changed []string
	for _, line := range strings.Split(out, "\n") {
		if c := normalizeFenceGlob(line); c != "" {
			changed = append(changed, c)
		}
	}
	if len(changed) == 0 || !PathsTouchGoBuild(changed) {
		return true
	}
	if len(closure) == 0 {
		return false
	}
	for _, c := range changed {
		for _, glob := range closure {
			if matchFenceGlob(normalizeFenceGlob(glob), c) {
				return false
			}
		}
	}
	return true
}
