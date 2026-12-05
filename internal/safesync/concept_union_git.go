package safesync

import (
	"bytes"
	"context"
	"fmt"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/sysproc"
)

// conceptGitTimeout bounds every read-only git call so a wedged repository or a
// blocked credential prompt cannot hang the union planner.
const conceptGitTimeout = 60 * time.Second

// gitConceptReader reads concept-union inputs with read-only Git plumbing. It
// changes no ref, index or worktree file. IndexTree uses write-tree, which only
// stores the index's tree objects content-addressed, and refuses unmerged entries.
type gitConceptReader struct {
	dir string
}

func (g gitConceptReader) run(args ...string) ([]byte, error) {
	ctx, cancel := context.WithTimeout(context.Background(), conceptGitTimeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, "git", append([]string{"-C", g.dir}, args...)...)
	sysproc.ConfigureBackground(cmd)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		if ctx.Err() == context.DeadlineExceeded {
			return nil, fmt.Errorf("git %s: timed out after %s", args[0], conceptGitTimeout)
		}
		return nil, fmt.Errorf("git %s: %w: %s", args[0], err, strings.TrimSpace(stderr.String()))
	}
	return stdout.Bytes(), nil
}

// RevTree resolves a ref to the tree of the commit it names.
func (g gitConceptReader) RevTree(rev string) (string, error) {
	// A leading dash would parse as a git option, so such refs are refused outright.
	if strings.HasPrefix(rev, "-") {
		return "", fmt.Errorf("refusing revision %q: leading dash would parse as a git option", rev)
	}
	out, err := g.run("rev-parse", "--verify", "--quiet", rev+"^{tree}")
	if err != nil {
		return "", err
	}
	return strings.TrimSpace(string(out)), nil
}

// IndexTree returns the tree id of the current index.
func (g gitConceptReader) IndexTree() (string, error) {
	out, err := g.run("write-tree")
	if err != nil {
		return "", err
	}
	return strings.TrimSpace(string(out)), nil
}

// GitDir returns the absolute git directory of the repository. In a linked worktree
// .git is a file, not a directory, so the directory must come from Git itself.
func (g gitConceptReader) GitDir() (string, error) {
	out, err := g.run("rev-parse", "--git-dir")
	if err != nil {
		return "", err
	}
	dir := strings.TrimSpace(string(out))
	if dir == "" {
		return "", fmt.Errorf("git rev-parse --git-dir: empty output")
	}
	if !filepath.IsAbs(dir) {
		dir = filepath.Join(g.dir, dir)
	}
	return filepath.Clean(dir), nil
}

// Blob reads path from tree. A directory at path is a file/directory collision.
func (g gitConceptReader) Blob(tree, p string) (ConceptBlob, error) {
	listing, err := g.run("ls-tree", "-z", tree, "--", p)
	if err != nil {
		return ConceptBlob{}, err
	}
	entry := strings.TrimRight(string(listing), "\x00")
	if entry == "" {
		return ConceptBlob{}, nil
	}
	meta, _, found := strings.Cut(entry, "\t")
	fields := strings.Fields(meta)
	if !found || len(fields) != 3 {
		return ConceptBlob{}, fmt.Errorf("unparsed ls-tree entry for %s", p)
	}
	mode, kind, sha := fields[0], fields[1], fields[2]
	if kind == "tree" {
		return ConceptBlob{}, &ConceptRefusal{Code: RefuseFileDirCollision, Path: p, Detail: "path is a directory in tree " + tree}
	}
	data, err := g.run("cat-file", "blob", sha)
	if err != nil {
		return ConceptBlob{}, err
	}
	return ConceptBlob{Exists: true, Symlink: mode == "120000", Data: data}, nil
}
