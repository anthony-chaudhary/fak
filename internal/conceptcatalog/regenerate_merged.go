package conceptcatalog

import (
	"fmt"
	"os"
	"path"
	"path/filepath"
	"strings"
)

// RegenerateFromMerged is the canonical generator entrypoint for the concept-union
// planner. It materializes treeish into a clean-room export, overlays the merged
// repo-relative bytes on top of it, and runs the same generator the freshness gate
// uses. It returns the rendered artifacts keyed by tracked path. Nothing is written
// to the source repository.
func RegenerateFromMerged(root, treeish string, merged map[string][]byte) (map[string][]byte, error) {
	for rel := range merged {
		clean := path.Clean(rel)
		// Backslash is a separator on Windows but an ordinary byte to path.Clean, so
		// reject it outright and then require the OS-local form to stay inside the tree.
		if strings.Contains(rel, `\`) || clean != rel || path.IsAbs(clean) || clean == "." || strings.HasPrefix(clean, "../") || clean == ".." || !filepath.IsLocal(filepath.FromSlash(rel)) {
			return nil, fmt.Errorf("merged path %q escapes the clean-room tree", rel)
		}
	}
	tree, cleanup, err := materializeGitTree(root, treeish)
	if err != nil {
		return nil, err
	}
	defer cleanup()
	for rel, b := range merged {
		dst := filepath.Join(tree.root, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(dst), 0755); err != nil {
			return nil, err
		}
		if err := os.WriteFile(dst, b, 0600); err != nil {
			return nil, err
		}
	}
	out, err := os.MkdirTemp("", "fak-concept-merged-*")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(out)
	if err := generateProfile(tree.root, out, tree.profile); err != nil {
		return nil, err
	}
	rendered := make(map[string][]byte, len(generatedArtifacts))
	for _, art := range generatedArtifacts {
		b, readErr := os.ReadFile(filepath.Join(out, art.Name))
		if readErr != nil {
			return nil, fmt.Errorf("read generated %s: %w", art.Name, readErr)
		}
		rendered[art.Tracked] = b
	}
	return rendered, nil
}
